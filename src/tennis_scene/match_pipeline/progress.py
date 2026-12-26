"""Persist progress outside the match and verify completed stage outputs."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Any

from src.utils.checksum import hash_files
from src.utils.io import utc_now_iso, write_json_atomic

from .deadline import announce_stage


@dataclass(frozen=True)
class StageResult:
    files: tuple[Path, ...]
    details: dict[str, Any] = field(default_factory=dict)
    # Checksums of the files that the stage has hashed itself.
    digests: dict[Path, str] = field(default_factory=dict)


class StageFailure(RuntimeError):
    def __init__(self, reason: str, details: dict[str, Any]) -> None:
        super().__init__(reason)
        self.details = details


class MatchProgress:
    def __init__(self, path: Path, root: Path, identity: dict[str, Any]) -> None:
        self.path = path
        self.root = root
        self.lock = Lock()
        if path.is_file():
            self.document = json.loads(path.read_text())
            if self.document["identity"] != identity:
                raise ValueError(
                    "Match build inputs or settings changed. Choose a new output."
                )
        else:
            self.document = {"schema_version": 1, "identity": identity, "stages": {}}
            self._save()

    def _save(self) -> None:
        write_json_atomic(self.path, self.document)

    def _require_unchanged(self, files: Mapping[str, str]) -> None:
        paths = {relative: self.root / relative for relative in files}
        for relative, path in paths.items():
            if self._relative(path) != relative:
                raise ValueError(f"Completed match stage output changed: {relative}")
        digests = hash_files(paths.values())
        for relative, path in paths.items():
            if digests[path] != files[relative]:
                raise ValueError(f"Completed match stage output changed: {relative}")

    def _relative(self, path: Path) -> str:
        relative = path.relative_to(self.root).as_posix()
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Match stage output must be a regular file: {relative}")
        return relative

    def complete(self, name: str) -> bool:
        status: str | None = self.document["stages"].get(name, {}).get("status")
        return status == "complete"

    def completed_stage(self, name: str) -> dict[str, Any] | None:
        if self.complete(name):
            row: dict[str, Any] = self.document["stages"][name]
            return row
        return None

    def run(
        self, name: str, action: Callable[[], StageResult], *, timeout_factor: int = 1
    ) -> dict[str, Any]:
        from src.tennis_scene.pipeline.runtime.cpu_workers import (
            finish_interrupt_cleanup,
        )

        announce_stage(name, self.path.parent, timeout_factor=timeout_factor)
        with self.lock:
            stages = self.document["stages"]
            previous = stages.get(name)
            if previous and previous["status"] == "complete":
                row = None
            else:
                row = stages[name] = {
                    "status": "running",
                    "started_at": utc_now_iso(),
                    "attempt": 1 if previous is None else previous["attempt"] + 1,
                }
                self._save()
        if row is None:
            self._require_unchanged(previous["files"])
            print(f"{name}: reused", flush=True)
            details: dict[str, Any] = previous["details"]
            return details

        start = monotonic()
        update: dict[str, Any]
        print(f"{name}: running", flush=True)
        try:
            result = action()
            paths = {path: self._relative(path) for path in sorted(set(result.files))}
            digests = {
                **result.digests,
                **hash_files(path for path in paths if path not in result.digests),
            }
            files = {relative: digests[path] for path, relative in paths.items()}
            update = dict(status="complete", files=files, details=result.details)
        except BaseException as error:
            # Operational logs can contain local paths from dependency errors.
            reason = re.sub(r"(?<![\w/])/(?:[^\s'\x22:]+)", "<path>", str(error))
            update = dict(
                status="failed" if isinstance(error, Exception) else "interrupted",
                reason=reason or type(error).__name__,
                error_type=type(error).__name__,
            )
            if isinstance(error, StageFailure):
                update["details"] = error.details
            raise
        finally:
            with finish_interrupt_cleanup(), self.lock:
                row.update(
                    update,
                    seconds=round(monotonic() - start, 3),
                    finished_at=utc_now_iso(),
                )
                self._save()
            # Stages of other threads can go on for hours before the build stops.
            cause = f": {row['reason']}" if "reason" in row else ""
            print(f"{name}: {row['status']} ({row['seconds']:.3f}s){cause}", flush=True)
        return result.details
