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


def test_a_slow_disk_sets_the_time_of_an_update() -> None:
    """All 4 views come equally often, and the first updates had fewer from disk."""
    disk = SimpleNamespace(nbytes=600)
    views: Any = [
        SimpleNamespace(frames=n, disk=disk if n < 500 else None)
        for n in (200, 300, 500, 1000)
    ]
    rows: list[dict[str, Any]] = [
        dict(frames=200, seconds=3.0, disk_bytes=600),
        dict(frames=1000, seconds=0.0),
        dict(frames=500, seconds=0.0),
        dict(frames=300, seconds=3.0, disk_bytes=600),
        dict(frames=1000, seconds=0.0),
    ]
    # 200 bytes in a second, and 300 in an update of the run but 240 in the timed ones.
    found = job.update_seconds(rows, 6.0, views)
    assert found["update_seconds_by_reads"] == pytest.approx(300 / 200)
    assert found["update_seconds"] == max(1.5, found["update_seconds_by_length"])
    assert found["disk_bytes_per_update"] == 300

    # Fast enough, the disk takes no time and the length decides, as without a disk.
    fast = [r | dict(seconds=r["frames"] / 1000) for r in rows]
    found = job.update_seconds(fast, 3.0, views[2:] + views[:2])
    assert found["update_seconds_by_length"] == pytest.approx(0.5)
    in_ram: Any = [SimpleNamespace(frames=v.frames, disk=None) for v in views]
    plain = [dict(frames=r["frames"], seconds=r["frames"] / 1000) for r in rows]
    found = job.update_seconds(plain, 3.0, in_ram)
    assert found["update_seconds"] == pytest.approx(0.5)
    assert found["update_seconds_by_reads"] == 0


def example(frames: int, place: str, slots: tuple[bool, ...] | None) -> Any:
    return SimpleNamespace(
        frames=frames,
        disk=object() if place == "disk" else None,
        on_device=place == "gpu",
        player_slots=slots,
    )


def test_every_kind_is_tried_at_its_longest() -> None:
    doubles, singles = (True,) * 4, (True, False, True, False)
    examples = [
        example(5, "disk", singles),
        example(9, "gpu", doubles),
        example(7, "disk", singles),
        example(8, "ram", doubles),
        example(6, "gpu", singles),
    ]
    # Of all, on the GPU and in doubles it is the same. Then in RAM, on disk and singles.
    assert job.longest_of_each(examples) == [1, 3, 2]
    with pytest.raises(ValueError, match="No example to try: singles"):
        job.longest_of_each([example(5, "disk", doubles), examples[1], examples[3]])
    for missing, kind in ((1, "on the GPU"), (3, "in RAM"), (0, "on disk")):
        left = {id(examples[i]) for i in {1: (1, 4), 3: (3,), 0: (0, 2)}[missing]}
        with pytest.raises(ValueError, match=f"No example to try: {kind}"):
            job.longest_of_each([e for e in examples if id(e) not in left])


def test_the_limit_is_what_the_job_has_left(monkeypatch: pytest.MonkeyPatch) -> None:
    """44 h while the grids and the check took less than 3.5 of the 48 hours."""
    monkeypatch.setattr(job.time, "time", lambda: 1000.0)
    for hours, limit in ((46, 44), (44.5, 44), (43, 42.5), (0.25, -0.25)):
        assert job.hours_for_the_run(1000 + 3600 * hours) == pytest.approx(limit)
    cfg: Any = SimpleNamespace(updates=1000, validate_every=500)
    timing: dict[str, Any] = dict(
        update_seconds=3.0, validation_seconds=300.0, train_hours=1.0
    )
    saved: dict[str, Any] = {}

    def reasons(hours: float) -> list[str]:
        ends = 1000 + 3600 * (hours + 0.5)
        return job.time_reasons(timing, cfg, ends, saved.update)

    assert reasons(1.2) == [] and saved["limit_hours"] == pytest.approx(1.2)
    # An hour, with the margin and without the last validation, at 3.6 s an update.
    (reason,) = reasons(1.0)
    fit = int((3600 / 1.1 - 300) / 3.6)
    assert f"At most {fit} updates fit" in reason
    assert saved["timing"]["updates_within_limit"] == fit
    assert "At most 0 updates" in reasons(-0.2)[0]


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
        target: Any,
        name: str,
        output: Path,
        prepared: Any,
        temp: Path,
        kind: Any,
        known: Any,
        *,
        limit: float,
    ) -> int:
        # For the checkpoints of the restart, on the disk of the results and beside them.
        assert limit == 3600 and temp.is_dir() and temp.parent == tmp_path
        assert known == dict(before=1)
        if written is not None:
            (output / job.REPORT).write_text(json.dumps(written))
        return code

    monkeypatch.setattr(job, "spawn_and_join", process)
    unused: Any = None
    output = tmp_path / "results"
    output.mkdir()
    report = job.check_first(
        "e034-allmatch-video", output, unused, known=dict(before=1)
    )
    assert report["passed"] is passed and report["returncode"] == code
    assert bool(report["reasons"]) != passed
    assert json.loads((output / job.REPORT).read_text()) == report
    assert [*tmp_path.iterdir()] == [output]


def stuck(
    name: str, output: Path, prepared: Any, temp: Path, kind: Any, known: Any
) -> None:
    """In place of the check, in its process: a report, and then no end."""
    (output / job.REPORT).write_text(json.dumps(dict(passed=False, reasons=["begun"])))
    time.sleep(600)


def test_a_stuck_check_is_ended(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(job, "_check", stuck)
    monkeypatch.setattr(job, "CHECK_MINUTES", 0.5)
    unused: Any = None
    start = time.monotonic()
    output = tmp_path / "results"
    output.mkdir()
    report = job.check_first("e034-allmatch-video", output, unused)
    assert 30 <= time.monotonic() - start < 120
    assert not report["passed"] and report["returncode"] == -9
    begun, late, code = report["reasons"]
    assert (begun, code) == ("begun", "exit code -9")
    assert late == "time of the check: no end within 30 s, killed (gone=True)"
