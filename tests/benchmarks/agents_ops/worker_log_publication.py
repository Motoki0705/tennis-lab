"""Measure the review-request publication sweep with five ready delegations.

Run from the source revision to measure, with its .native/bin/tl-registry.
The working repo and bare remote are created in --output. GitHub operations
use the existing test substitute, with merges performed in the bare remote.
"""

from __future__ import annotations

import argparse
import importlib
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pytest import MonkeyPatch

profile = importlib.import_module("parent_profile")
ROOT = profile.ROOT
repository_module = profile.repository_module


def merge_in_bare_repo(logs: Any, number: int, head: str) -> None:
    git = repository_module("tests.support.agents_ops.worker_logs").git
    api = logs.github
    pr = api.rows[number]
    assert pr["head"]["sha"] == head and pr["state"] == "open"
    base = api.main()
    tree = git(logs.upstream, "merge-tree", "--write-tree", base, head)
    merge = git(
        logs.upstream,
        "-c", "user.name=publication fixture",
        "-c", "user.email=publication@example.invalid",
        "commit-tree", tree, "-p", base, "-p", head, "-m", "merge worker log",
    )  # fmt: skip
    git(logs.upstream, "update-ref", "refs/heads/main", merge, base)
    pr.update(state="closed", merged=True, merge_commit_sha=merge)
    api.calls.append("merge")


def measure(output: Path, tracked_files: int) -> None:
    output.mkdir(parents=True, exist_ok=False)
    runtime = repository_module("tests.support.agents_ops.runtime_dev")
    home = runtime.create_home(output / "runtime", output / "repo")
    with MonkeyPatch.context() as patch:
        runtime_keys = (
            "TL_RUNTIME_GENERATION",
            "TL_RUNTIME_SOURCE_SHA",
            "TL_RUNTIME_GENERATION_FD",
            "TL_RUNTIME_LAUNCH_PID",
        )
        for key in runtime_keys:
            patch.delenv(key, raising=False)
        for key, value in runtime.dev_environment(home, output / "repo", ROOT).items():
            patch.setenv(key, value)
        patch.setenv("XDG_STATE_HOME", str(output / "xdg"))
        fixtures = repository_module("tests.support.agents_ops.worker_logs")
        logs = fixtures.LogEnv(output, patch)
        paths = [logs.ready(child=n) for n in range(10, 15)]
        payload = logs.root / "fixture"
        payload.mkdir()
        for n in range(tracked_files):
            (payload / f"{n:05d}.txt").write_text(f"tracked file {n}\n")
        fixtures.git(logs.root, "add", "--", "fixture")
        fixtures.git(logs.root, "commit", "-qm", "tracked files for checkout")
        fixtures.git(logs.root, "push", "origin", "main")

        owner = "codex:profile-parent"
        fixtures.journal.atomic(
            logs.state / "registry.json",
            {
                "version": 1,
                "parents": {
                    "o/r#1": {
                        "session": owner,
                        "status": "active",
                        "generation": 1,
                        "tasks": {},
                        "reviews": [],
                    }
                },
            },
        )
        service = importlib.import_module("worker_logs.service")
        patch.setattr(
            service, "Publisher", partial(fixtures.Publisher, github=logs.github)
        )
        patch.setattr(logs.github, "merge", partial(merge_in_bare_repo, logs))
        state = importlib.import_module("parent.state")
        publication = importlib.import_module("parent.log_publication")
        metrics = importlib.import_module("parent.metrics")
        args = SimpleNamespace(command="review-request", dry_run=False)
        with metrics.command(args.command, output / "metrics.jsonl") as row:
            continuation = publication.Continuation(
                args, state.Store(logs.state), "o/r", 1, owner
            )
            continuation.sweep()
            row["exit_code"] = 0 if continuation.error is None else 2
        assert continuation.error is None, continuation.error
        assert logs.github.calls == ["create", "merge"] * len(paths)
        assert all(
            fixtures.journal.view(fixtures.journal.read(p))["saved_to_main"]
            for p in paths
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tracked-files", type=int, default=6000)
    args = parser.parse_args()
    if args.tracked_files < 1:
        parser.error("--tracked-files must be positive")
    measure(args.output.resolve(), args.tracked_files)


if __name__ == "__main__":
    main()
