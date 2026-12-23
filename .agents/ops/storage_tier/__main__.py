"""Local storage tier CLI. Invoke through tl storage-tier."""

from __future__ import annotations

if __spec__ is None:  # Run by file path, not by tl (-m): refuse before any import.
    import sys

    sys.stderr.write(
        '{"error": "runtime_launch_refused", "code": "runtime_launcher_required", '
        '"detail": "started by file path; start with tl <entry>"}\n'
    )
    raise SystemExit(78)

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    from runtime.entry import require

    require()

from lib.git_environment import common_directory  # noqa: E402
from runtime.context import repo_root  # noqa: E402

from .engine import Engine
from .filesystem import StorageError, real_directory, write_json
from .layout import Config, main_checkout, prepare_worktree
from .references import ReferenceError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=repo_root())
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.toml")
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("scan", help="read-only boundary and placement inventory")
    for name in ("mirror", "verify", "index", "hydrate", "evict", "cycle"):
        sub = commands.add_parser(name)
        sub.add_argument(
            "units",
            nargs="+" if name in {"index", "hydrate"} else "*",
            help="repo-relative unit or a path inside it",
        )
        sub.add_argument("--dry-run", action="store_true")
    commands.add_parser(
        "recover",
        help="restore quarantines and verify interrupted publications; never resume deletion",
    )
    activate = commands.add_parser(
        "activate", help="enable missing-input diagnostics after migration"
    )
    activate.add_argument("--dry-run", action="store_true")
    worktree = commands.add_parser(
        "prepare-worktree", help="create D: outputs and shared input/venv links"
    )
    worktree.add_argument("worktree", type=Path)
    worktree.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    engine: Engine | None = None
    try:
        repo = main_checkout(args.repo)
        if common_directory(repo) != common_directory(repo_root()):
            raise StorageError("--repo must share the launcher's Git directory")
        config = Config.load(repo, args.config)
        dry_run = getattr(args, "dry_run", False)
        engine = Engine(config)
        if args.command == "prepare-worktree":
            report = prepare_worktree(config, args.worktree, dry_run=dry_run)
            code = 0
        elif args.command == "activate":
            with engine.locked(dry_run=dry_run):
                for name in ("data", "outputs", "ckpt"):
                    real_directory(repo / name, repo)
                marker = {
                    "schema_version": 1,
                    "repository": str(repo),
                    "mirror_mount": str(config.mount),
                }
                if not dry_run:
                    write_json(config.state / "active.json", marker)
                report = {
                    "action": "would_activate" if dry_run else "activated",
                    "dry_run": dry_run,
                    "unmanaged_links_D": engine.external_links,
                }
                code = 0
        else:
            code, report = engine.run(
                args.command, getattr(args, "units", []), dry_run=dry_run
            )
        print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)
        # Repeat failures last: the journal of the daily service ends with the reasons.
        if "error" in report:
            for error in (*report.get("layout_errors", []), report["error"]):
                print(f"storage-tier: {error}", file=sys.stderr)
        for result in report.get("results", []):
            if result.get("action") == "failed":
                print(
                    f"storage-tier: failed {result['unit']}: {result['error']}",
                    file=sys.stderr,
                )
        return code
    except (OSError, ValueError, KeyError, TypeError, StorageError) as exc:
        references = (
            exc.observations
            if isinstance(exc, ReferenceError)
            else engine.external_links
            if engine is not None
            else []
        )
        print(
            json.dumps(
                {
                    "outcome": "failure",
                    "error": str(exc),
                    **({"unmanaged_links_D": references} if references else {}),
                },
                ensure_ascii=True,
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
