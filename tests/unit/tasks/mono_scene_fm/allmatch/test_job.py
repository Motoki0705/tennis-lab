"""What the check before the run on all matches concludes from its numbers."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.tasks.mono_scene_fm.allmatch import job


def test_the_mean_update_is_that_of_all_lengths() -> None:
    """Every update takes 0.1 s and 1 ms for each time, and the loop adds 0.05 s."""
    rows: list[dict[str, Any]] = [
        dict(frames=n, seconds=0.1 + 0.001 * n) for n in (100, 200, 600)
    ]
    elapsed = sum(row["seconds"] for row in rows) + 3 * 0.05
    # The views are shorter than the timed ones: 200 times on average, not 300.
    assert job.at_all_lengths(rows, elapsed, [100, 100, 400]) == pytest.approx(0.35)
    falling = [dict(frames=n, seconds=1 - 0.001 * n) for n in (100, 200, 600)]
    with pytest.raises(ValueError, match="No usable estimate"):
        job.at_all_lengths(falling, 2.1, [2000])


def example(frames: int, disk: bool, slots: tuple[bool, ...] | None) -> Any:
    return SimpleNamespace(
        frames=frames, disk=object() if disk else None, player_slots=slots
    )


def test_every_kind_is_tried_at_its_longest() -> None:
    doubles, singles = (True,) * 4, (True, False, True, False)
    examples = [
        example(5, True, singles),
        example(9, False, doubles),
        example(7, True, singles),
        example(8, True, doubles),
        example(6, False, singles),
    ]
    # Of all, in RAM and in doubles it is the same. Then on disk, then in singles.
    assert job.longest_of_each(examples) == [1, 3, 2]
    with pytest.raises(ValueError, match="No example to try: singles"):
        job.longest_of_each([examples[1], examples[3]])
    with pytest.raises(ValueError, match="No example to try: on disk"):
        job.longest_of_each([examples[1], examples[4]])


@pytest.mark.parametrize(
    ("written", "code", "passed"),
    [
        (dict(passed=True, reasons=[]), 0, True),
        # Killed for its memory, before or after it wrote its result.
        (dict(passed=False, reasons=["the check did not reach its end"]), -9, False),
        (dict(passed=True, reasons=[]), -9, False),
        (None, 1, False),
    ],
)
def test_only_a_check_that_ended_well_has_passed(
    written: Any, code: int, passed: bool, tmp_path: Path, monkeypatch: Any
) -> None:
    def process(
        target: Any, name: str, output: Path, prepared: Any, *, limit: float
    ) -> int:
        assert limit == 3600
        if written is not None:
            (output / job.REPORT).write_text(json.dumps(written))
        return code

    monkeypatch.setattr(job, "spawn_and_join", process)
    unused: Any = None
    report = job.check_first("e034-allmatch-video", tmp_path, unused)
    assert report["passed"] is passed and report["returncode"] == code
    assert bool(report["reasons"]) != passed
    assert json.loads((tmp_path / job.REPORT).read_text()) == report


def stuck(name: str, output: Path, prepared: Any) -> None:
    """In place of the check, in its process: a report, and then no end."""
    (output / job.REPORT).write_text(json.dumps(dict(passed=False, reasons=["begun"])))
    time.sleep(600)


def test_a_stuck_check_is_ended(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(job, "_check", stuck)
    monkeypatch.setattr(job, "CHECK_MINUTES", 0.5)
    unused: Any = None
    start = time.monotonic()
    report = job.check_first("e034-allmatch-video", tmp_path, unused)
    assert 30 <= time.monotonic() - start < 120
    assert not report["passed"] and report["returncode"] == -9
    begun, late, code = report["reasons"]
    assert (begun, code) == ("begun", "exit code -9")
    assert late == "time of the check: no end within 30 s, killed (gone=True)"
