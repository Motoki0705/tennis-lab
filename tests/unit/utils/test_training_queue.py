"""Shared readers must distinguish deliberate expiry from missing/corrupt history."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.utils.training_queue import (
    NS_PER_SECOND,
    RETENTION_NS,
    ScheduleJob,
    ScheduleTime,
    expired_completion,
    forecast_schedule,
    job_label,
    latest_named_job,
    read_completion,
)


@pytest.mark.parametrize(
    "damage", ["json", "identity", "source", "time", "premature", "timing", "symlink"]
)
def test_invalid_completion_never_authorizes_expiry(
    tmp_path: Path, damage: str
) -> None:
    path = tmp_path / "control/completions/123_4_name.json"
    path.parent.mkdir(parents=True)
    record = dict(
        version=1,
        job="123_4_name.job",
        state="done",
        finished_at_ns=123,
        retention_started_at_ns=123,
        time_source="recorded",
        expired_at_ns=123 + RETENTION_NS + 1,
    )
    if damage == "identity":
        record["job"] = "other.job"
    elif damage == "source":
        record["time_source"] = "mtime"
    elif damage == "time":
        record["finished_at_ns"] = "123"
    elif damage == "premature":
        record["expired_at_ns"] = 123 + RETENTION_NS
    elif damage == "timing":
        record["timing"] = dict(
            started_at_ns=122,
            initial_estimate_seconds=2,
            estimate_at_start_seconds=2,
            updates=[dict(estimate_seconds=True, updated_at_ns=121)],
        )
    path.write_text("{" if damage == "json" else json.dumps(record))
    if damage == "symlink":
        target = path.with_suffix(".saved")
        path.rename(target)
        path.symlink_to(target)
    with pytest.raises(ValueError):
        expired_completion(tmp_path, "123_4_name.job")


def test_missing_history_is_not_expiry_and_traversal_is_rejected(
    tmp_path: Path,
) -> None:
    assert read_completion(tmp_path, "123.job") is None
    assert expired_completion(tmp_path, "123.job") is None
    with pytest.raises(ValueError, match="invalid published"):
        read_completion(tmp_path, "../123.job")


def test_new_and_legacy_names_share_chronological_selection(tmp_path: Path) -> None:
    legacy = "1792367999999999999_1_readable_name"
    newest = "0-8207631999999999999_2026-10-19T00-00-00-000000000Z_2_readable_name"
    assert job_label(newest) == job_label(legacy) == "readable_name"
    repro = tmp_path / "repro"
    repro.mkdir()
    (repro / legacy).mkdir()
    (repro / newest).mkdir()
    assert latest_named_job(tmp_path, "readable_name") == newest + ".job"


def test_expired_completion_cannot_override_active_identity(tmp_path: Path) -> None:
    path = tmp_path / "control/completions/123.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            dict(
                version=1,
                job="123.job",
                state="done",
                finished_at_ns=1,
                retention_started_at_ns=1,
                time_source="recorded",
                expired_at_ns=RETENTION_NS + 2,
            )
        )
    )
    (tmp_path / "running").mkdir()
    (tmp_path / "running/123.job").touch()
    with pytest.raises(ValueError, match="conflicts with an active"):
        expired_completion(tmp_path, "123.job")


NOW = 1_792_368_000 * NS_PER_SECOND


def _at(seconds: int) -> ScheduleTime:
    return ScheduleTime(NOW + seconds * NS_PER_SECOND)


def test_fifo_forecast_fills_both_slots_and_waits_for_all() -> None:
    running = [
        ScheduleJob("slot-0", "half", "0", 50, _at(-30).at_ns),
        ScheduleJob("slot-1", "half", "1", 75, _at(-10).at_ns),
    ]
    pending = [
        ScheduleJob("next-half", "half", "-", 10, None),
        ScheduleJob("all", "all", "-", 40, None),
        ScheduleJob("tail-half", "half", "-", 16, None),
    ]
    assert forecast_schedule(NOW, running, pending) == {
        "slot-0": (_at(-30), _at(20)),
        "slot-1": (_at(-10), _at(65)),
        "next-half": (_at(20), _at(30)),
        "all": (_at(65), _at(105)),
        "tail-half": (_at(105), _at(121)),
    }


@pytest.mark.parametrize(
    ("estimate", "started_at", "block", "reason"),
    [
        (None, _at(-30).at_ns, None, "missing-estimate"),
        (30, _at(-30).at_ns, None, "estimate-overrun"),
        (60, None, None, "missing-start"),
        (60, _at(-30).at_ns, "external-teardown", "external-teardown"),
    ],
)
def test_unknown_release_only_blocks_dependent_jobs(
    estimate: int | None, started_at: int | None, block: str | None, reason: str
) -> None:
    running = [ScheduleJob("active", "half", "0", estimate, started_at, block)]
    pending = [
        ScheduleJob("free-slot", "half", "-", 20, None),
        ScheduleJob("needs-both", "all", "-", 5, None),
        ScheduleJob("tail", "half", "-", 7, None),
    ]
    unknown = ScheduleTime(None, reason)
    result = forecast_schedule(NOW, running, pending)
    assert result["active"][1] == unknown
    assert result["free-slot"] == (_at(0), _at(20))
    assert result["needs-both"] == result["tail"] == (unknown, unknown)


def test_pending_without_estimate_can_start_but_blocks_a_later_forecast() -> None:
    pending = [
        ScheduleJob("legacy", "half", "-", None, None),
        ScheduleJob("known", "half", "-", 20, None),
        ScheduleJob("tail", "half", "-", 10, None),
    ]
    unknown = ScheduleTime(None, "missing-estimate")
    assert forecast_schedule(NOW, [], pending) == {
        "legacy": (_at(0), unknown),
        "known": (_at(0), _at(20)),
        "tail": (unknown, unknown),
    }
