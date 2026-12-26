"""Training queue identities, job observation and FIFO forecasts (stdlib only).

Queue history policy and its on-disk contract are documented in the
training-queue skill's reference/internals.md. Readers never infer completion
from file timestamps.
"""

from __future__ import annotations

import json
import os
import re
import stat
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypedDict, cast

NS_PER_SECOND = 10**9
# The queue's helper scripts need exactly this version of the module. A
# deployment replaces the files one after the other; see queue_history.py.
RUNTIME_VERSION = 2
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


def completion_path(queue: Path, job: str) -> Path:
    if Path(job).name != job or not job.endswith(".job") or job.startswith("."):
        raise ValueError(f"invalid published job filename: {job}")
    return queue / "control/completions" / f"{job.removesuffix('.job')}.json"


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
    if "outcome" in record:
        validate_outcome(record["outcome"], job)
    return cast(dict[str, Any], record)


class Outcome(TypedDict):
    """Why a job ended, kept in its completion record after the log expires."""

    exit_code: int | None
    reason: str | None
    log_tail: list[str]


def validate_outcome(record: object, job: str) -> Outcome:
    if isinstance(record, dict):
        code, reason, tail = (
            record.get(key) for key in ("exit_code", "reason", "log_tail")
        )
        if (
            (code is None or (type(code) is int and 0 <= code <= 255))
            and (reason is None or isinstance(reason, str))
            and isinstance(tail, list)
            and all(isinstance(line, str) for line in tail)
        ):
            return cast(Outcome, record)
    raise InvalidQueueRecord(f"invalid queue outcome record: {job}")


def valid_pid(value: str) -> bool:
    return (
        value.isascii()
        and value.isdigit()
        and len(value) <= 10
        and not value.startswith("0")
        and int(value) <= 2**31 - 1
    )


def process_stat(pid: str) -> list[str]:
    """The /proc fields from the process state on; empty when it does not exist."""
    try:
        # comm may contain spaces or parentheses; fields after it start at 3.
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return []


def boot_id() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def record_values(path: Path | None) -> dict[str, str]:
    """Read an optional state/owner file whose type the caller has checked."""
    if path is None:
        return {}
    result = {}
    try:
        lines = path.read_text().splitlines()
    except UnicodeError as exc:
        raise InvalidQueueRecord(f"invalid queue state/owner record: {path}") from exc
    for line in lines:
        key, separator, value = line.partition("=")
        if not separator or not key or key in result:
            raise InvalidQueueRecord(f"invalid queue state/owner record: {path}")
        result[key] = value
    if not result:
        raise InvalidQueueRecord(f"empty queue state/owner record: {path}")
    if path.suffix == ".state" and result.get("state") not in (
        "queued",
        "waiting",
        "running",
        "terminating",
        *TERMINAL,
    ):
        raise InvalidQueueRecord(f"invalid queue lifecycle state: {path}")
    if path.suffix == ".state":
        for key, allowed in (
            ("resource", ("half", "all", "invalid")),
            ("slot", ("-", "0", "1", "all")),
        ):
            if key in result and result[key] not in allowed:
                raise InvalidQueueRecord(f"invalid queue state {key}: {path}")
        for key in ("pid", "pgid"):
            if key in result and result[key] != "-" and not valid_pid(result[key]):
                raise InvalidQueueRecord(f"invalid queue state {key}: {path}")
        if "wait" in result and not result["wait"]:
            raise InvalidQueueRecord(f"empty queue state wait reason: {path}")
    return result


def state_values(queue: Path, job: str, kind: str = "state") -> dict[str, str]:
    path = queue / "state" / completion_path(queue, job).with_suffix(f".{kind}").name
    try:
        return record_values(path) if regular(path) else {}
    except FileNotFoundError:
        return {}


def owner_running(job: str, owner: dict[str, str]) -> bool:
    if not owner:
        return False
    if (
        owner.get("job") != job
        or not valid_pid(owner.get("pid", ""))
        or not owner.get("start_time", "").isascii()
        or not owner.get("start_time", "").isdigit()
        or len(owner["start_time"]) > 20
    ):
        raise InvalidQueueRecord(f"invalid queue owner record: {job}")
    process = process_stat(owner["pid"])
    return bool(process and process[19] == owner["start_time"])


def worker_identity(queue: Path) -> tuple[str, list[str]]:
    """The live worker's PID and /proc fields, or ``("", [])`` when none runs."""
    path = queue / "worker.pid"
    try:
        pid = path.read_text().strip() if regular(path) else ""
    except FileNotFoundError:
        pid = ""
    process = process_stat(pid) if valid_pid(pid) else []
    if not process or process[0] in ("Z", "X"):
        return "", []
    # worker.pid survives a host restart, after which any process can have that
    # PID. Workers older than this declaration are recognized by the PID alone.
    if _declared_start(queue, pid) not in (None, process[19]):
        return "", []
    return pid, process


def _declared_start(queue: Path, pid: str) -> str | None:
    path = queue / "control/worker.admission"
    try:
        record = json.loads(path.read_bytes()) if regular(path) else None
    except (FileNotFoundError, ValueError):
        return None
    if isinstance(record, dict) and record.get("pid") == pid:
        start = record.get("start_time")
        return start if isinstance(start, str) else None
    return None


# A worker restart or the publication of a terminal record takes less than this.
GRACE_SECONDS = 10.0


@dataclass(frozen=True)
class JobStatus:
    """One observation of a job; ``problem`` tells why it cannot progress."""

    job: str
    phase: str  # queued, running, unpublished, or a terminal state
    state: str
    wait: str
    problem: str | None = None
    lost: bool = False  # it ended without a record: owner and workload are gone
    completion: dict[str, Any] | None = None


def observe_job(queue: Path, job: str) -> JobStatus:
    """Read the lifecycle of ``job`` once; the queue may be between two renames."""
    completion = read_completion(queue, job)
    if completion is not None:
        state = completion["state"]
        return JobStatus(job, state, state, "none", completion=completion)
    phase = next(
        (
            phase
            for phase, directory in (("queued", "jobs"), ("running", "running"))
            if regular(queue / directory / job)
        ),
        "unpublished",
    )
    record = state_values(queue, job)
    problem, lost = None, False
    if phase == "queued":
        problem = admission_problem(queue)
    elif phase == "running":
        problem, lost = _ownership_problem(queue, job, record)
    else:
        problem = "the queue has neither an active job nor a completion record"
    return JobStatus(
        job,
        phase,
        record.get("state", phase),
        record.get("wait", "fifo" if phase == "queued" else "none"),
        problem,
        lost,
    )


def admission_problem(queue: Path) -> str | None:
    """Why no worker will start the jobs that are queued now."""
    _, process = worker_identity(queue)
    if not process:
        return "the queue worker is stopped"
    if process[0] in ("T", "t"):
        return "the queue worker is paused"
    if (queue / "stop").exists():
        return "the queue worker is stopping and will not start this job"
    return None


def _ownership_problem(
    queue: Path, job: str, state: dict[str, str]
) -> tuple[str | None, bool]:
    owner = state_values(queue, job, "owner")
    if owner_running(job, owner):
        return None, False
    # The command is released only after ``running`` has been published.
    never_released = state.get("state") not in ("running", "terminating")
    if (
        never_released
        or owner.get("boot_id") not in (None, boot_id())
        or _workload_ended(state.get("pgid", ""))
    ):
        return "the job lost its owner and workload", True
    return (
        "the job has no verified owner and its workload has not been proven stopped",
        False,
    )


def _workload_ended(pgid: str) -> bool:
    """Whether no process of the job is alive; zombies hold no GPU.

    The recorded group is that of a session leader, and `timeout` gives its
    command another group in the same session.
    """
    if not valid_pid(pgid):
        return False
    for entry in os.scandir("/proc"):
        process = process_stat(entry.name) if entry.name.isdigit() else []
        if process and pgid in process[2:4] and process[0] not in ("Z", "X"):
            return False
    return True


def follow_job(
    queue: Path,
    job: str,
    *,
    poll_seconds: float = 1.0,
    grace_seconds: float = GRACE_SECONDS,
) -> Iterator[JobStatus]:
    """Observe ``job`` until its completion record exists.

    A problem is reported once it has lasted ``grace_seconds``. The caller
    decides whether to give up or to keep following.
    """
    problem: str | None = None
    since = time.monotonic()
    while True:
        status = observe_job(queue, job)
        now = time.monotonic()
        if status.problem != problem:
            problem, since = status.problem, now
        if status.problem is not None:
            if now - since < grace_seconds:
                status = replace(status, problem=None, lost=False)
            elif read_completion(queue, job) is not None:
                # The last owner can exit right after publishing the record.
                continue
        yield status
        if status.completion is not None:
            return
        time.sleep(poll_seconds)


@dataclass(frozen=True)
class ScheduleJob:
    job: str
    resource: str
    slot: str
    estimate_seconds: int | None
    started_at_ns: int | None
    block: str | None = None
    after: tuple[str, ...] = ()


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
        prerequisites = [forecast[name][1] for name in job.after if name in forecast]
        open_end = next((end for end in prerequisites if end.at_ns is None), None)
        if block:
            start = ScheduleTime(None, block)
        elif open_end is not None:
            start = ScheduleTime(None, open_end.reason)
        else:
            fifo_floor = max(
                [fifo_floor, *(end.at_ns for end in prerequisites if end.at_ns)]
            )
            known = [
                (release.at_ns, i)
                for i, release in enumerate(slots)
                if release.at_ns is not None
            ]
            unknown = next(
                (release for release in slots if release.at_ns is None), None
            )
            if job.resource == "all" and unknown is None:
                start = ScheduleTime(max(fifo_floor, *(at_ns for at_ns, _ in known)))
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
