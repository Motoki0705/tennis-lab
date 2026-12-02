"""Collect main CI evidence, poll for failures, or read local records."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

from runtime.context import repo_root

from .collect import collect
from .github import GitHub, sha
from .store import Store
from .watch_store import WatchStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
        / "tennis-lab-agents/ci-watch",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    collection = commands.add_parser("collect")
    collection.add_argument("--repo", required=True)
    collection.add_argument("--start-sha")
    collection.add_argument(
        "--workflow", action="append", help="filename, repeatable; default ci.yml"
    )
    watcher = commands.add_parser(
        "watch", help="poll main push CI and notify parents once"
    )
    watcher.add_argument("--repo", required=True)
    watcher.add_argument("--start-sha")
    watcher.add_argument("--detect-only", action="store_true")
    main_status = commands.add_parser(
        "main-status", help="read main push observations and notices"
    )
    main_status.add_argument("--sha")
    main_status.add_argument("--incident")
    main_ack = commands.add_parser(
        "main-ack", help="acknowledge a pending main CI notice as the current parent"
    )
    main_ack.add_argument("--incident", required=True)
    main_ack.add_argument("--parent", type=int)
    records = commands.add_parser("records")
    records.add_argument("--after", type=int, default=0)
    records.add_argument("--limit", type=int, default=100)
    records.add_argument("--sha")
    show = commands.add_parser("show")
    show.add_argument("--sha", required=True)
    evidence = commands.add_parser("evidence")
    evidence.add_argument("--object", required=True)
    evidence.add_argument("--start-line", type=int, default=1)
    evidence.add_argument("--limit", type=int, default=100)
    args = parser.parse_args(argv)
    store: Store | None = None
    try:
        if args.command in {"collect", "watch"}:
            if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repo):
                raise ValueError("--repo must be owner/repository")
            watching = args.command == "watch"
            if watching:
                from .watch import WORKFLOWS

                workflows = list(WORKFLOWS)
                args.state_dir /= "main"
                if (
                    not args.start_sha
                    and not (args.state_dir / "observations.sqlite3").is_file()
                ):
                    raise ValueError("first watch requires --start-sha (inclusive)")
            else:
                workflows = sorted(set(args.workflow or ["ci.yml"]))
            if any(not re.fullmatch(r"[A-Za-z0-9_.-]+\.ya?ml", w) for w in workflows):
                raise ValueError("--workflow must be a workflow filename")
            config = {
                "schema_version": 1,
                "repository": args.repo,
                "branch": "main",
                "workflows": workflows,
                "start_sha": sha(args.start_sha) if args.start_sha else None,
            }
            if watching:
                config["mode"] = "main-watch"
            os.umask(0o077)
            args.state_dir.mkdir(parents=True, exist_ok=True)
            with (args.state_dir / "collect.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise ValueError(
                        "another CI collector holds the state lock"
                    ) from None
                if watching:
                    from .watch import watch
                    from .watch_source import WatchGitHub

                    store = WatchStore(args.state_dir)
                    config = store.configure(config)
                    api = WatchGitHub(args.repo, store, repo_root())
                    try:
                        result = watch(
                            api,
                            config,
                            datetime.now(UTC),
                            os.environ,
                            detect_only=args.detect_only,
                        )
                    finally:
                        api.http.close()
                else:
                    store = Store(args.state_dir)
                    config = store.configure(config)
                    now = datetime.now(UTC).isoformat()
                    result = collect(GitHub(args.repo, store, repo_root()), config, now)
            print(json.dumps(result, ensure_ascii=False))
            return 1 if result["errors"] else 0
        if args.command == "main-status":
            from .watch import status

            store = WatchStore(args.state_dir / "main", readonly=True)
            store.db.execute("BEGIN")
            result = status(store, sha(args.sha) if args.sha else None, args.incident)
            print(json.dumps(result, ensure_ascii=False))
            return 0
        if args.command == "main-ack":
            from .notify import acknowledge

            directory = args.state_dir / "main"
            if not (directory / "observations.sqlite3").is_file():
                raise ValueError("main watch is not initialized")
            store = WatchStore(directory)
            print(
                json.dumps(
                    acknowledge(os.environ, store, args.incident, parent=args.parent),
                    ensure_ascii=False,
                )
            )
            return 0
        store = Store(args.state_dir, readonly=True)
        store.db.execute("BEGIN")
        if args.command == "records":
            if args.after < 0 or not 1 <= args.limit <= 1000:
                raise ValueError("--after must be nonnegative; --limit must be 1..1000")
            result = store.records(
                args.after, args.limit, sha(args.sha) if args.sha else None
            )
        elif args.command == "show":
            commit_sha = sha(args.sha)
            row = store.db.execute(
                "SELECT checked_at FROM commits WHERE sha=?", (commit_sha,)
            ).fetchone()
            if row is None:
                raise ValueError("SHA is outside the recorded main range")
            event = store.db.execute(
                "SELECT sequence, observed_at, payload FROM events WHERE sha=? ORDER BY sequence DESC LIMIT 1",
                (commit_sha,),
            ).fetchone()
            if event is None:
                raise ValueError("SHA observation is missing")
            result = {
                "schema_version": 1,
                "config": store.config(),
                "sequence": event[0],
                "observed_at": event[1],
                "checked_at": row[0],
                "observation": json.loads(event[2]),
            }
        else:
            if args.start_line < 1 or not 1 <= args.limit <= 1000:
                raise ValueError(
                    "--start-line must be positive; --limit must be 1..1000"
                )
            lines = store.object(args.object).splitlines()
            start = args.start_line - 1
            result = {
                "object": args.object,
                "start_line": args.start_line,
                "lines": lines[start : start + args.limit],
                "total_lines": len(lines),
                "has_more": start + args.limit < len(lines),
            }
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(f"ci_watch: {exc}", file=sys.stderr)
        return 1
    finally:
        if store is not None:
            store.close()
