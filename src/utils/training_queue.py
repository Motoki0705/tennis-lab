"""Training queue identities, terminal records and FIFO forecasts (stdlib only).

Queue history policy and its on-disk contract are documented in the
training-queue SKILL.md. Readers never infer completion from file timestamps.
"""

from __future__ import annotations

import json
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict, cast

NS_PER_SECOND = 10**9
CEILING = 10**19 - 1
RETENTION_NS = 7 * 24 * 60 * 60 * NS_PER_SECOND
TERMINAL = ("done", "failed", "cancelled")
NEW_NAME = re.compile(r"^0-([0-9]{19})_[0-9T.Z-]+_[0-9]+_[A-Za-z0-9._-]+\.job$")


class InvalidQueueRecord(ValueError):
    """A job's record is unreadable; its history must be retained for inspection.

    Unsafe filesystem paths still raise ValueError, so maintenance can isolate
    bad job data without suppressing structural safety failures.
    """


def registration_order(job: str) -> tuple[int, str]:
    match = NEW_NAME.fullmatch(job)
    # Legacy jobs keep their identity and embedded paths. Small numeric prefixes
    # also cover manually written legacy queue entries.
    timestamp = CEILING - int(match[1]) if match else int(job.split("_", 1)[0])
    return timestamp, job


def registered_at_ns(job: str) -> int | None:
    """Read a timestamp from a published ID, without dating manual sequences."""
    if NEW_NAME.fullmatch(job) or re.fullmatch(r"[0-9]{19}_[0-9]+_.+\.job", job):
        return registration_order(job)[0]
    return None


class EstimateUpdate(TypedDict):
    estimate_seconds: int
    updated_at_ns: int


class JobTiming(TypedDict):
    started_at_ns: int | None
    estimate_at_start_seconds: int | None
    updates: list[EstimateUpdate]


def positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def validate_timing(record: object, job: str) -> JobTiming:
    if isinstance(record, dict):
        started, at_start, updates = (
            record.get("started_at_ns"),
            record.get("estimate_at_start_seconds"),
            record.get("updates"),
        )
        if (
            {"started_at_ns", "estimate_at_start_seconds", "updates"} <= record.keys()
            and (started is None or positive_int(started))
            and (at_start is None or (started is not None and positive_int(at_start)))
            and isinstance(updates, list)
            and all(
                isinstance(event, dict)
                and positive_int(event.get("estimate_seconds"))
                and positive_int(event.get("updated_at_ns"))
                for event in updates
            )
        ):
            return cast(JobTiming, record)
    raise InvalidQueueRecord(f"invalid queue timing record: {job}")


def regular(path: Path) -> bool:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise ValueError(f"queue history path must be a regular file: {path}")
    return True


def published_job_stem(job: str) -> str:
    if Path(job).name != job or not job.endswith(".job") or job.startswith("."):
        raise ValueError(f"invalid published job filename: {job}")
    return job.removesuffix(".job")


def completion_path(queue: Path, job: str) -> Path:
    return queue / "control/completions" / f"{published_job_stem(job)}.json"


def read_completion(queue: Path, job: str) -> dict[str, Any] | None:
    path = completion_path(queue, job)
    if not regular(path):
        return None
    return parse_completion(path.read_bytes(), job)


def parse_completion(contents: bytes, job: str) -> dict[str, Any]:
    """Validate record contents after the caller has checked the file's type."""
    try:
        record = json.loads(contents)
    except (ValueError, UnicodeError) as exc:
        raise InvalidQueueRecord(f"invalid queue completion record: {job}") from exc
    if (
        not isinstance(record, dict)
        or type(record.get("version")) is not int
        or record.get("version") != 1
        or record.get("job") != job
        or record.get("state") not in TERMINAL
        or record.get("time_source") not in ("recorded", "legacy-observed")
        or type(record.get("retention_started_at_ns")) is not int
        or record["retention_started_at_ns"] <= 0
        or (
            record.get("time_source") == "recorded"
            and (
                type(record.get("finished_at_ns")) is not int
                or record["finished_at_ns"] != record["retention_started_at_ns"]
            )
        )
        or (
            record.get("time_source") == "legacy-observed"
            and record.get("finished_at_ns") is not None
        )
        or (
            "expired_at_ns" in record
            and (
                type(record["expired_at_ns"]) is not int
                or record["expired_at_ns"] - record["retention_started_at_ns"]
                <= RETENTION_NS
            )
        )
    ):
        raise InvalidQueueRecord(f"invalid queue completion record: {job}")
    if "timing" in record:
        timing = record["timing"]
        validate_timing(timing, job)
        if "initial_estimate_seconds" not in timing or (
            timing["initial_estimate_seconds"] is not None
            and not positive_int(timing["initial_estimate_seconds"])
        ):
            raise InvalidQueueRecord(f"invalid queue initial estimate: {job}")
    return cast(dict[str, Any], record)


@dataclass(frozen=True)
class ScheduleJob:
    job: str
    resource: str
    slot: str
    estimate_seconds: int | None
    started_at_ns: int | None
    block: str | None = None


@dataclass(frozen=True)
class ScheduleTime:
    at_ns: int | None
    reason: str = "-"


def forecast_schedule(
    now: int,
    running: list[ScheduleJob],
    pending: list[ScheduleJob],
    pending_block: str | None = None,
) -> dict[str, tuple[ScheduleTime, ScheduleTime]]:
    """Forecast local slot releases and place pending jobs in FIFO order."""

    def finish(job: ScheduleJob, start: ScheduleTime) -> ScheduleTime:
        if job.block:
            return ScheduleTime(None, job.block)
        if start.at_ns is None:
            return start
        if job.estimate_seconds is None:
            return ScheduleTime(None, "missing-estimate")
        end = start.at_ns + job.estimate_seconds * NS_PER_SECOND
        if end <= now:
            return ScheduleTime(None, "estimate-overrun")
        return ScheduleTime(end)

    forecast = {}
    slots = [ScheduleTime(now), ScheduleTime(now)]
    occupied: set[int] = set()
    for job in running:
        if job.started_at_ns is None:
            start = ScheduleTime(None, "missing-start")
        elif job.started_at_ns > now:
            start = ScheduleTime(None, "clock-before-start")
        else:
            start = ScheduleTime(job.started_at_ns)
        end = finish(job, start)
        forecast[job.job] = (start, end)
        allocation: tuple[int, ...] = ()
        if job.resource == job.slot == "all":
            allocation = (0, 1)
        elif job.resource == "half" and job.slot in ("0", "1"):
            allocation = (int(job.slot),)
        if not allocation or occupied.intersection(allocation):
            pending_block = pending_block or "admission-transition"
        for slot in allocation:
            slots[slot] = end
        occupied.update(allocation)

    fifo_floor = now
    for job in pending:
        block = pending_block or job.block
        if block:
            start = ScheduleTime(None, block)
        else:
            known = [
                (release.at_ns, i)
                for i, release in enumerate(slots)
                if release.at_ns is not None
            ]
            unknown = next(
                (release for release in slots if release.at_ns is None), None
            )
            if job.resource == "all" and unknown is None:
                start = ScheduleTime(max(at_ns for at_ns, _ in known))
                allocation = (0, 1)
            elif (
                job.resource == "half"
                and known
                and (unknown is None or min(known)[0] <= fifo_floor)
            ):
                # An unknown slot cannot release sooner than this job can
                # follow the preceding FIFO start.
                at_ns, slot = min(known)
                start = ScheduleTime(max(at_ns, fifo_floor))
                allocation = (slot,)
            else:
                start = ScheduleTime(
                    None, unknown.reason if unknown else "invalid-resource"
                )
        end = finish(job, start)
        forecast[job.job] = (start, end)
        if start.at_ns is None:
            pending_block = start.reason
        else:
            fifo_floor = start.at_ns
            for slot in allocation:
                slots[slot] = end
    return forecast


def expired_completion(queue: Path, job: str) -> dict[str, Any] | None:
    record = read_completion(queue, job)
    if record is None or "expired_at_ns" not in record:
        return None
    if any((queue / state / job).exists() for state in ("jobs", "running")):
        raise ValueError(f"expired queue history conflicts with an active job: {job}")
    return record


def job_label(stem: str) -> str:
    """Read the sanitized name from a new or legacy immutable run id."""
    return (
        stem.split("_", 3)[-1]
        if NEW_NAME.fullmatch(stem + ".job")
        else stem.split("_", 2)[-1]
    )


def named_jobs(queue: Path, name: str) -> set[str]:
    """Find identities across live, expired and repro-only history."""
    jobs = set()
    for directory, suffix in (
        ("jobs", ".job"),
        ("running", ".job"),
        ("done", ".job"),
        ("failed", ".job"),
        ("cancelled", ".job"),
        ("logs", ".log"),
        ("control/completions", ".json"),
        ("repro", ""),
    ):
        for path in (queue / directory).glob(f"*_{name}{suffix}"):
            stem = path.name.removesuffix(suffix) if suffix else path.name
            jobs.add(stem + ".job")
    return jobs


def latest_named_job(queue: Path, name: str) -> str | None:
    """Choose the latest registration, independently of display filenames."""
    jobs = named_jobs(queue, name)
    return max(jobs, key=registration_order) if jobs else None
