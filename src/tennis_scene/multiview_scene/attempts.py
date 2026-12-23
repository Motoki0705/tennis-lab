"""Keep the last outcome of each clip beside its scene store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from src.utils.io import write_json_atomic

Phase = Literal["prepare", "run"]
ATTEMPTS_FILE = "attempts.json"
UNFINISHED = "unfinished"
RUN_NOT_RECORDED = "run_not_recorded"


def read_attempts(clip_root: Path) -> dict[str, dict[str, Any]]:
    path = clip_root / ATTEMPTS_FILE
    if not path.is_file():
        return {}
    attempts: dict[str, dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return attempts


def record_attempt(
    clip_root: Path,
    phase: Phase,
    *,
    error: str | None,
    seconds: float | None = None,
) -> None:
    """Record an outcome; ``error`` is None only after the phase succeeded.

    A run prepares its own inputs and replaces both outcomes. A preparation
    replaces only the earlier preparation, so one in the file is always newer
    than the run beside it.
    """
    attempts = {} if phase == "run" else read_attempts(clip_root)
    attempts[phase] = {"error": error, "seconds": seconds}
    write_json_atomic(clip_root / ATTEMPTS_FILE, attempts)


def attempt_error(attempts: dict[str, dict[str, Any]], *, exported: bool) -> str:
    """Why the saved scene is not the result of the last attempt, or an empty string."""
    for phase in ("prepare", "run"):
        if phase in attempts and attempts[phase]["error"] is not None:
            return f"{phase}: {attempts[phase]['error']}"
    return RUN_NOT_RECORDED if exported and "run" not in attempts else ""
