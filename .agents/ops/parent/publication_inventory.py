"""Reuse decision inventory while its private inputs have identical file stamps."""

from __future__ import annotations

import stat
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import cast

from decision_logs.capture import failure_directory
from decision_logs.journal import Journal
from worker_logs.journal import PublicationError, atomic, decode, require
from worker_logs.reconciliation import (
    RemainingPublication,
    remaining_decision_publication,
)
from worker_logs.safety import Guard
from worker_logs.schema import json_bytes, sha


def signature(state_dir: Path, repo: str, parent: int) -> str:
    decision = Journal(state_dir, repo, parent).path.parent
    captures = decision / "captures"
    failures = failure_directory(state_dir, repo, parent)
    paths = [decision / "journal.json", decision / "publication.json"]
    for directory in (captures, failures):
        require(
            not any(path.is_symlink() for path in (directory, *directory.parents)),
            "private_storage_symlink",
        )
        with suppress(FileNotFoundError):
            paths.extend(
                path for path in sorted(directory.iterdir()) if path.suffix == ".json"
            )
    stamps = []
    for path in paths:
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        require(stat.S_ISREG(info.st_mode), "journal_invalid")
        stamps.append(
            (
                str(path.relative_to(state_dir)),
                info.st_dev,
                info.st_ino,
                info.st_mode,
                info.st_size,
                info.st_mtime_ns,
                info.st_ctime_ns,
            )
        )
    return cast(str, sha(json_bytes(stamps)))


def decision_inventory(
    repo: str,
    parent: int,
    *,
    state_dir: Path,
    cache_path: Path,
    on_miss: Callable[[], None],
) -> RemainingPublication | None:
    try:
        key = signature(state_dir, repo, parent)
    except (OSError, PublicationError):
        on_miss()
        return remaining_decision_publication(repo, parent, state_dir=state_dir)
    safe_cache = not any(p.is_symlink() for p in (cache_path, *cache_path.parents))
    if safe_cache:
        try:
            cached = decode(cache_path.read_bytes())
            item = cached["remaining"]
            if (
                cached.get("version") == 1
                and cached.get("signature") == key
                and (
                    item is None
                    or isinstance(item, dict)
                    and item.get("kind") == "decision_log"
                    and item.get("parent") == parent
                    and isinstance(item.get("state"), str)
                    and "error" in item
                )
            ):
                Guard().check(item)
                return cast(RemainingPublication | None, item)
        except (OSError, PublicationError, KeyError, TypeError):
            pass  # A missing or invalid cache can be rebuilt from the journal.

    on_miss()
    remaining = remaining_decision_publication(repo, parent, state_dir=state_dir)
    if not safe_cache or remaining and "journal_reason" in remaining:
        return remaining
    try:
        if signature(state_dir, repo, parent) == key:
            atomic(cache_path, {"version": 1, "signature": key, "remaining": remaining})
    except (OSError, PublicationError):
        # Inventory remains authoritative, even if there is no reusable cache.
        pass
    return remaining
