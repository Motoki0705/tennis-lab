"""Readers of the queue must not mistake one state of a job for another."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.utils import training_queue
from src.utils.training_queue import (
    NS_PER_SECOND,
    RETENTION_NS,
    ScheduleJob,
    ScheduleTime,
    boot_id,
    expired_completion,
    follow_job,
    forecast_schedule,
    job_label,
    latest_named_job,
    observe_job,
    process_stat,
    read_completion,
)


@pytest.mark.parametrize(
    "damage",
    [
        "json",
        "identity",
        "source",
        "time",
        "premature",
        "timing",
        "outcome",
        "symlink",
    ],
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
    elif damage == "outcome":
        record["outcome"] = dict(exit_code=256, reason=None, log_tail=[])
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


def test_dependent_job_is_expected_after_its_prerequisite_despite_a_free_slot() -> None:
    running = [ScheduleJob("active", "half", "0", 50, _at(-30).at_ns)]
    pending = [
        ScheduleJob("evaluate", "half", "-", 10, None, after=("ended", "active")),
        ScheduleJob("next", "half", "-", 5, None),
    ]
    assert forecast_schedule(NOW, running, pending) == {
        "active": (_at(-30), _at(20)),
        "evaluate": (_at(20), _at(30)),
        # It cannot pass the job before it.
        "next": (_at(20), _at(25)),
    }
    running = [ScheduleJob("active", "half", "0", None, _at(-30).at_ns)]
    unknown = ScheduleTime(None, "missing-estimate")
    forecast = forecast_schedule(NOW, running, pending)
    assert forecast["evaluate"] == forecast["next"] == (unknown, unknown)


JOB = "1792368000000000000_1_observed.job"


@pytest.fixture
def queue(tmp_path: Path) -> Path:
    for name in ("jobs", "running", "state", "control/completions"):
        (tmp_path / name).mkdir(parents=True)
    return tmp_path


def _start_time() -> str:
    return process_stat(str(os.getpid()))[19]


def _declare_worker(queue: Path, start_time: str) -> None:
    """Let this process pass for the worker, or for one that had its PID."""
    (queue / "worker.pid").write_text(f"{os.getpid()}\n")
    (queue / "control/worker.admission").write_text(
        json.dumps(dict(pid=str(os.getpid()), start_time=start_time))
    )


def _finish(queue: Path, state: str = "done") -> None:
    (queue / f"control/completions/{JOB[:-4]}.json").write_text(
        json.dumps(
            dict(
                version=1,
                job=JOB,
                state=state,
                finished_at_ns=1,
                retention_started_at_ns=1,
                time_source="recorded",
            )
        )
    )


def test_queued_job_progresses_only_with_a_worker_that_takes_new_jobs(
    queue: Path,
) -> None:
    (queue / "jobs" / JOB).touch()
    status = observe_job(queue, JOB)
    assert (status.phase, status.wait) == ("queued", "fifo")
    assert status.problem == "the queue worker is stopped"
    _declare_worker(queue, _start_time())
    assert observe_job(queue, JOB).problem is None
    (queue / "stop").touch()
    problem = observe_job(queue, JOB).problem
    assert problem is not None and "is stopping" in problem
    # After a restart of the host another program can have the worker's PID.
    _declare_worker(queue, _start_time() + "0")
    assert observe_job(queue, JOB).problem == "the queue worker is stopped"


@pytest.mark.parametrize(
    ("state", "owner_alive", "boot", "members", "lost"),
    [
        ("running", True, None, "S", None),
        ("running", False, None, "S", False),
        ("terminating", False, None, "S", False),
        ("running", False, None, "", True),
        # Nobody has collected the zombies, but they hold no GPU.
        ("running", False, None, "ZX", True),
        ("running", False, None, "ZS", False),
        # A lower-case member has a group of its own, as a command of `timeout`.
        ("running", False, None, "s", False),
        # Another process group can have the same number after a restart.
        ("running", False, "previous", "S", True),
        # The command is released only after ``running`` has been published.
        ("waiting", False, None, "S", True),
    ],
)
def test_job_without_owner_is_lost_only_when_its_processes_are_gone(
    queue: Path,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
    owner_alive: bool,
    boot: str | None,
    members: str,
    lost: bool | None,
) -> None:
    fields = ["S", "1", "77", "77", *("0" for _ in range(15)), "4242"]
    processes = {
        str(200 + i): [s.upper(), "1", "77" if s.isupper() else "79", *fields[3:]]
        for i, s in enumerate(members)
    }
    processes["300"] = ["S", "1", "78", "78", *fields[4:]]
    if owner_alive:
        processes["100"] = fields
    monkeypatch.setattr(training_queue, "process_stat", lambda pid: processes.get(pid, []))
    entries = [SimpleNamespace(name=name) for name in ("self", *processes)]
    monkeypatch.setattr(training_queue.os, "scandir", lambda _path: iter(entries))
    (queue / "running" / JOB).touch()
    (queue / f"state/{JOB[:-4]}.state").write_text(f"state={state}\npgid=77\n")
    (queue / f"state/{JOB[:-4]}.owner").write_text(
        f"pid=100\nstart_time=4242\njob={JOB}\nboot_id={boot or boot_id()}\n"
    )
    status = observe_job(queue, JOB)
    assert status.phase == "running"
    assert (None if status.problem is None else status.lost) == lost


class _Clock:
    """Time passes only while the observer sleeps; ``events`` happen on the way."""

    def __init__(self, events: dict[float, object]) -> None:
        self.now = 0.0
        self.events = events

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        for moment in [moment for moment in self.events if moment <= self.now]:
            event = self.events.pop(moment)
            assert callable(event)
            event()


@pytest.mark.parametrize(
    ("back_at", "done_at", "problem_at"),
    [
        (9, 30, None),  # a restart of the worker
        (None, 9, None),  # the record appears just before the limit
        (12, 30, 10),
    ],
)
def test_problem_is_reported_only_after_it_has_lasted(
    queue: Path,
    monkeypatch: pytest.MonkeyPatch,
    back_at: float | None,
    done_at: float,
    problem_at: float | None,
) -> None:
    (queue / "jobs" / JOB).touch()
    events: dict[float, object] = {done_at: lambda: _finish(queue)}
    if back_at is not None:
        events[back_at] = lambda: _declare_worker(queue, _start_time())
    clock = _Clock(events)
    monkeypatch.setattr(training_queue, "time", clock)
    reported = []
    for status in follow_job(queue, JOB):
        if status.problem is not None:
            reported.append(clock.now)
    assert status.completion is not None and status.phase == "done"
    assert clock.now == done_at
    assert (reported[0] if reported else None) == problem_at
    # The caller may keep following; the report ends with the problem.
    assert all(moment < (back_at or 0) for moment in reported)


def test_record_published_during_the_last_look_wins_over_the_problem(
    queue: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner of a job exits right after it has published the record."""
    (queue / "running" / JOB).touch()
    observe = training_queue.observe_job

    def observe_then_finish(directory: Path, job: str) -> training_queue.JobStatus:
        status = observe(directory, job)
        _finish(queue, "failed")
        return status

    monkeypatch.setattr(training_queue, "observe_job", observe_then_finish)
    (status,) = follow_job(queue, JOB, grace_seconds=0)
    assert (status.phase, status.problem) == ("failed", None)
