"""The completion table must describe the last attempt of each clip."""

from pathlib import Path

import pytest

from src.tennis_scene.multiview_scene.attempts import (
    Phase,
    attempt_error,
    read_attempts,
    record_attempt,
)


@pytest.mark.parametrize(
    ("history", "expected"),
    [
        ([], "run_not_recorded"),
        ([("prepare", None)], "run_not_recorded"),
        ([("run", None)], ""),
        ([("run", "lost rays"), ("run", None)], ""),
        # A new preparation succeeded, but the scene still needs its run.
        ([("run", "lost rays"), ("prepare", None)], "run: lost rays"),
        ([("run", None), ("prepare", "no tracks")], "prepare: no tracks"),
        ([("run", None), ("prepare", "no tracks"), ("prepare", None)], ""),
        # A run prepares its inputs again.
        ([("prepare", "no tracks"), ("run", None)], ""),
        ([("prepare", "no tracks"), ("run", "lost rays")], "run: lost rays"),
    ],
)
def test_the_last_attempt_decides_whether_the_saved_scene_is_current(
    tmp_path: Path, history: list[tuple[Phase, str | None]], expected: str
) -> None:
    for phase, error in history:
        record_attempt(tmp_path / "clip", phase, error=error)
    assert attempt_error(read_attempts(tmp_path / "clip"), exported=True) == expected


def test_a_prepared_clip_without_a_scene_needs_no_run_record(tmp_path: Path) -> None:
    # The table already reports the missing scene of a clip that was only prepared.
    record_attempt(tmp_path, "prepare", error=None)
    assert attempt_error(read_attempts(tmp_path), exported=False) == ""


def test_an_attempt_keeps_its_processing_time(tmp_path: Path) -> None:
    record_attempt(tmp_path, "run", error=None, seconds=12.5)
    record_attempt(tmp_path, "prepare", error="no tracks")
    assert read_attempts(tmp_path)["run"]["seconds"] == 12.5
