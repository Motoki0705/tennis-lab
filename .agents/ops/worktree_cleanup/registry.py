"""Read assignment locations for expiry. Never initialize or repair either registry."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

from .storage import CleanupError, read_json, state_root


def assigned_roots() -> set[Path]:
    # Common workers can only run in their lead's checkout. Historical worker
    # logs survive handoff and must not pin a reused worktree indefinitely.
    path = state_root().parent / "agent-workflows/leads.sqlite3"
    try:
        path.lstat()
    except FileNotFoundError:
        return set()
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            paths = set()
            for (cwd,) in db.execute("SELECT cwd FROM leads"):
                if not isinstance(cwd, str) or not Path(cwd).is_absolute():
                    raise CleanupError("invalid agent-workflows checkout")
                paths.add(Path(cwd).resolve())
            return paths
    except sqlite3.Error as error:
        raise CleanupError("cannot verify agent-workflows assignments") from error


def legacy_records(root: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Support inline v1 records and indexed v2 records until old jobs finish."""
    folder = root / "parent-sessions"
    index = folder / "registry.json"
    if os.path.lexists(folder / "worktree-expiry-transaction.json"):
        raise CleanupError("unfinished legacy registry transaction")
    try:
        index.lstat()
    except FileNotFoundError:
        return
    data = read_json(index)
    if (
        data.keys() != {"version", "parents"}
        or type(data["version"]) is not int
        or data["version"] not in (1, 2)
        or not isinstance(data.get("parents"), dict)
    ):
        raise CleanupError("invalid legacy registry")
    for key, row in data["parents"].items():
        if (
            not isinstance(row, dict)
            or row.get("status")
            not in ("active", "handoff_pending", "released", "ended")
            or not isinstance(row.get("session"), str)
            or not row["session"].strip()
            or type(row.get("generation")) is not int
            or row["generation"] < 1
        ):
            raise CleanupError("invalid legacy assignment")
        if data["version"] == 2:
            if row.keys() != {"session", "status", "generation"}:
                raise CleanupError("invalid legacy assignment index")
            digest = hashlib.sha256(
                json.dumps(key, ensure_ascii=False).encode()
            ).hexdigest()
            record = read_json(folder / "parents" / f"{digest}.json")
            if type(record.get("generation")) is not int or any(
                field not in row or row[field] != record.get(field)
                for field in ("session", "status", "generation")
            ):
                raise CleanupError("legacy assignment changed during expiry")
            row = record
        # Both inline and split records require tasks and reviews, even when empty.
        if (
            not isinstance(row.get("tasks"), dict)
            or not all(isinstance(task, dict) for task in row["tasks"].values())
            or not isinstance(row.get("reviews"), list)
            or row.get("owner_mode", "manual") not in ("manual", "autonomous")
            or row.get("assignment_origin", "register")
            not in ("register", "handoff", "dispatcher")
        ):
            raise CleanupError("invalid legacy assignment record")
        yield key, row


def registered_runs(root: Path) -> Iterator[tuple[Path, str | None]]:
    """Explicit run paths can outlive a release and need not use the default layout."""
    folder = root / "parent-sessions"
    for _, row in legacy_records(root):
        for task in row["tasks"].values():
            helpers = task.get("helpers", {})
            if not isinstance(helpers, dict):
                raise CleanupError("invalid legacy helpers")
            for worker in (task, *helpers.values()):
                if not isinstance(worker, dict) or not isinstance(
                    worker.get("worker_runs", []), list
                ):
                    raise CleanupError("invalid legacy worker runs")
                for run in worker.get("worker_runs", []):
                    name = run.get("run_dir") if isinstance(run, dict) else None
                    if not isinstance(name, str) or not name:
                        raise CleanupError("invalid legacy worker run path")
                    directory = (folder / name).resolve()
                    if not Path(name).is_absolute() and not directory.is_relative_to(
                        folder
                    ):
                        raise CleanupError("legacy worker run escapes parent state")
                    if run.get("delegation_id") != worker.get("delegation_id"):
                        # A superseded reservation may never have launched.
                        if directory.exists():
                            yield directory, None
                        continue
                    yield directory, worker.get("worktree")
        for job in (row.get("dispatch") or {}).get("jobs", {}).values():
            if job.get("phase") == "reserved" or job.get("cancelled_before_start"):
                continue
            if "directory" not in job and job.get("phase") == "ended":
                continue  # Historical terminal jobs can predate the runner.
            name = job.get("directory")
            if not isinstance(name, str) or not Path(name).is_absolute():
                raise CleanupError("invalid legacy job directory")
            yield Path(name) / "runtime", job.get("cwd")


def old_worker_uses(root: Path, key: str, path: Path, row: dict[str, Any]) -> bool:
    """A pinned assignment can have a separate checkout even between runs."""

    def uses(worktree: object) -> bool:
        if not isinstance(worktree, str) or not Path(worktree).is_absolute():
            raise CleanupError("invalid legacy worker checkout")
        return Path(worktree).is_relative_to(path)

    for task in row["tasks"].values():
        # The primary and each named helper own independent checkouts.
        helpers = task.get("helpers", {})
        if not isinstance(helpers, dict):
            raise CleanupError("invalid legacy helpers")
        # Undelegated children can contain just planning metadata. Helpers
        # are reserved only after the primary worker has its own checkout.
        if (
            not helpers
            and not task.get("delegated")
            and not task.keys() & {"worktree", "delegation_id", "worker_runs"}
        ):
            continue
        for worker in (task, *helpers.values()):
            if not isinstance(worker, dict):
                raise CleanupError("invalid legacy helper")
            if uses(worker.get("worktree")):
                return True

    repo, _, issue = key.partition("#")
    if not issue.isdecimal():
        raise CleanupError("invalid legacy issue key")
    folder = root / "lead"
    if not folder.is_dir():
        return False
    for project in folder.iterdir():
        if project.name.casefold() != repo.casefold().replace("/", "__"):
            continue
        for file in (project / f"issue-{issue}/workers").glob("*/worker.json"):
            if uses(read_json(file).get("worktree")):
                return True
    return False
