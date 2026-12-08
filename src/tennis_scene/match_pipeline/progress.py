"""Persist progress outside the match and verify completed stage outputs."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import Any

from src.tennis_scene.pipeline.runtime.cpu_workers import finish_interrupt_cleanup
from src.utils.checksum import dual_sha256
from src.utils.io import utc_now_iso, write_json_atomic

from .deadline import announce_stage


@dataclass(frozen=True)
class StageResult:
    files: tuple[Path, ...]
    details: dict[str, Any] = field(default_factory=dict)


class MatchProgress:
    def __init__(self, path: Path, root: Path, identity: dict[str, Any]) -> None:
        self.path = path
        self.root = root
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

    def verify(self, relative: str, digest: str) -> None:
        path = self.root / relative
        if self._relative(path) != relative or dual_sha256(path) != digest:
            raise ValueError(f"Completed match stage output changed: {relative}")

    def _relative(self, path: Path) -> str:
        relative = path.relative_to(self.root).as_posix()
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Match stage output must be a regular file: {relative}")
        return relative

    def complete(self, name: str) -> bool:
        status: str | None = self.document["stages"].get(name, {}).get("status")
        return status == "complete"

    def run(self, name: str, action: Callable[[], StageResult]) -> dict[str, Any]:
        announce_stage(name, self.path.parent)
        stages = self.document["stages"]
        previous = stages.get(name)
        if previous and previous["status"] == "complete":
            for path, digest in previous["files"].items():
                self.verify(path, digest)
            print(f"{name}: reused", flush=True)
            details: dict[str, Any] = previous["details"]
            return details

        row = stages[name] = {
            "status": "running",
            "started_at": utc_now_iso(),
            "attempt": 1 if previous is None else previous["attempt"] + 1,
        }
        self._save()
        start = monotonic()
        print(f"{name}: running", flush=True)
        try:
            result = action()
            files = {
                self._relative(path): dual_sha256(path)
                for path in sorted(set(result.files))
            }
            row.update(status="complete", files=files, details=result.details)
        except BaseException as error:
            # Operational logs can contain local paths from dependency errors.
            reason = re.sub(r"(?<![\w/])/(?:[^\s'\x22:]+)", "<path>", str(error))
            row.update(
                status="failed" if isinstance(error, Exception) else "interrupted",
                reason=reason or type(error).__name__,
                error_type=type(error).__name__,
            )
            raise
        finally:
            with finish_interrupt_cleanup():
                row.update(
                    seconds=round(monotonic() - start, 3), finished_at=utc_now_iso()
                )
                self._save()
        print(f"{name}: complete ({row['seconds']:.3f}s)", flush=True)
        return result.details
