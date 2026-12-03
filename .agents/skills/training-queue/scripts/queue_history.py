#!/usr/bin/env python3
"""Queue filename ordering and bounded history (stdlib only).

The shell owns process teardown. Only its terminal publications, or legacy
files already in terminal directories, authorize history collection here.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
import stat
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Checkouts and installed bundles use the same shared source module. Resolve
# only these explicit layouts, never an unrelated parent checkout or the CWD.
script_directory = Path(__file__).resolve().parent
module_root = (
    script_directory.parents[3]
    if script_directory.parts[-4:] == (".agents", "skills", "training-queue", "scripts")
    else script_directory
)
if not (module_root / "src/utils/training_queue.py").is_file():
    raise ImportError(f"training queue shared module is missing under {module_root}")
sys.path.insert(0, str(module_root))
from src.utils import training_queue as queue_records  # noqa: E402
from src.utils.training_queue import (  # noqa: E402
    CEILING,
    RETENTION_NS,
    TERMINAL,
    InvalidQueueRecord,
    completion_path,
    parse_completion,
    read_completion,
    registration_order,
    regular,
)

if TYPE_CHECKING:
    from src.utils.training_queue import JobTiming, ScheduleJob

NS_PER_SECOND = 10**9
TIMING_VERSION = 1


def timing_supported() -> bool:
    # The legacy operations above can run while git-sync or the installer has
    # placed this helper but the shared module still exposes the old API.
    return getattr(queue_records, "TIMING_RECORD_VERSION", None) == TIMING_VERSION


def require_timing_runtime() -> None:
    if not timing_supported():
        raise ValueError(
            "queue timing runtime version mismatch; deploy the complete runtime"
        )


def now_ns() -> int:
    value = os.environ.get("TRAINING_QUEUE_TEST_NOW_NS")
    result = time.time_ns() if value is None else int(value)
    if not 0 < result <= CEILING:
        raise ValueError("queue clock must be a positive epoch nanosecond value")
    return result


def job_name(pid: str, name: str) -> str:
    timestamp = now_ns()
    seconds, nanos = divmod(timestamp, 10**9)
    readable = datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%dT%H-%M-%S")
    return f"0-{CEILING - timestamp:019d}_{readable}-{nanos:09d}Z_{pid}_{name}"


def ordered_jobs(directory: Path, newest: bool = False) -> list[str]:
    jobs = [p.name for p in directory.glob("*.job") if not p.name.startswith(".")]
    return sorted(jobs, key=registration_order, reverse=newest)


def valid_pid(value: str) -> bool:
    return (
        value.isascii()
        and value.isdigit()
        and len(value) <= 10
        and not value.startswith("0")
        and int(value) <= 2**31 - 1
    )


def values(path: Path | None) -> dict[str, str]:
    """Read an optional state/owner file already type-checked by the scan."""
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


def write_record(path: Path, record: dict[str, Any] | JobTiming) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=".tmp.", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(record, stream, sort_keys=True)
            stream.write("\n")
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


@contextlib.contextmanager
def history_lock(queue: Path) -> Iterator[None]:
    for name in (
        "jobs",
        "running",
        *TERMINAL,
        "logs",
        "state",
        "cancel-requests",
        "control",
        "control/completions",
        "control/external-acks",
        "control/registrations",
    ):
        directory = queue / name
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"queue history directory is unsafe: {directory}")
    descriptor = os.open(
        queue / "control/history.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
    )
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("queue history lock must be a regular file")
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def estimate_seconds(value: str) -> int:
    if not re.fullmatch(r"[0-9]+", value) or (seconds := int(value)) <= 0:
        raise ValueError("estimate-seconds must be a positive integer")
    return seconds


def read_headers(path: Path, keys: set[str]) -> dict[str, str]:
    """Read queue metadata only from the leading comments of a job file."""
    headers = {}
    with path.open("rb") as stream:
        for line in stream:
            if not line.startswith(b"#"):
                break
            if not line.startswith(b"# "):
                continue
            key, separator, value = line[2:].removesuffix(b"\n").partition(b": ")
            if not separator or not key.isascii() or key.decode() not in keys:
                continue
            name = key.decode()
            if name in headers:
                raise InvalidQueueRecord(f"duplicate {name} header: {path.name}")
            try:
                headers[name] = value.decode()
            except UnicodeError as exc:
                raise InvalidQueueRecord(f"invalid {name} header: {path.name}") from exc
    return headers


def initial_estimate(headers: dict[str, str], job: str) -> int | None:
    if "estimate_seconds" not in headers:
        return None
    try:
        return estimate_seconds(headers["estimate_seconds"])
    except ValueError as exc:
        raise InvalidQueueRecord(f"invalid estimate_seconds header: {job}") from exc


def timing_path(queue: Path, job: str) -> Path:
    return queue / "state" / completion_path(queue, job).with_suffix(".timing").name


def read_timing(queue: Path, job: str) -> JobTiming:
    path = timing_path(queue, job)
    if not regular(path):
        return dict(started_at_ns=None, estimate_at_start_seconds=None, updates=[])
    try:
        record = json.loads(path.read_bytes())
    except (ValueError, UnicodeError) as exc:
        raise InvalidQueueRecord(f"invalid queue timing record: {job}") from exc
    return queue_records.validate_timing(record, job)


def latest_estimate(initial: int | None, timing: JobTiming) -> int | None:
    updates = timing["updates"]
    return updates[-1]["estimate_seconds"] if updates else initial


def state_values(queue: Path, job: str, kind: str = "state") -> dict[str, str]:
    path = queue / "state" / completion_path(queue, job).with_suffix(f".{kind}").name
    try:
        return values(path) if regular(path) else {}
    except FileNotFoundError:
        return {}


def set_estimate(queue: Path, job: str, seconds: int) -> None:
    with history_lock(queue):
        require_estimates(queue)
        if (
            read_completion(queue, job) is not None
            or not any(
                regular(queue / directory / job) for directory in ("jobs", "running")
            )
            or state_values(queue, job).get("state") in ("terminating", *TERMINAL)
        ):
            raise ValueError(f"estimate updates require a queued or running job: {job}")
        timing = read_timing(queue, job)
        timing["updates"].append(dict(estimate_seconds=seconds, updated_at_ns=now_ns()))
        write_record(timing_path(queue, job), timing)


def record_start(queue: Path, job: str) -> None:
    with history_lock(queue):
        if not timing_supported():
            print(
                f"[history] timing runtime version mismatch at launch: {job}",
                file=sys.stderr,
            )
            return
        jobfile = queue / "running" / job
        timing = read_timing(queue, job)
        if timing["started_at_ns"] is not None:
            raise ValueError(f"job already recorded a start: {job}")
        if not regular(jobfile):
            raise ValueError(f"running job file is missing: {job}")
        headers = read_headers(jobfile, {"estimate_seconds"})
        timing["estimate_at_start_seconds"] = latest_estimate(
            initial_estimate(headers, job), timing
        )
        timing["started_at_ns"] = now_ns()
        write_record(timing_path(queue, job), timing)


def terminal_timing(
    queue: Path, job: str, jobfile: Path | None
) -> dict[str, Any] | None:
    headers = {} if jobfile is None else read_headers(jobfile, {"estimate_seconds"})
    initial = initial_estimate(headers, job)
    timing = read_timing(queue, job)
    if initial is not None or timing["started_at_ns"] is not None or timing["updates"]:
        return dict(timing, initial_estimate_seconds=initial)
    return None


def terminal_record(
    job: str, state: str, timestamp: int, *, observed: bool = False
) -> dict[str, Any]:
    return dict(
        version=1,
        job=job,
        state=state,
        finished_at_ns=None if observed else timestamp,
        retention_started_at_ns=timestamp,
        time_source="legacy-observed" if observed else "recorded",
    )


def write_terminal(queue: Path, job: str, state: str, timestamp: int) -> None:
    record = terminal_record(job, state, timestamp)
    if timing_supported():
        try:
            timing = terminal_timing(queue, job, queue / state / job)
        except InvalidQueueRecord as exc:
            print(f"[history] retaining unreadable timing data: {exc}", file=sys.stderr)
        else:
            if timing is not None:
                record["timing"] = timing
    else:
        print(
            f"[history] timing runtime version mismatch; recording terminal state for {job} and retaining timing files",
            file=sys.stderr,
        )
    write_record(completion_path(queue, job), record)


def complete(queue: Path, job: str, state: str) -> None:
    if state not in TERMINAL:
        raise ValueError(f"invalid terminal state: {state}")
    with history_lock(queue):
        if not regular(queue / state / job):
            raise ValueError(f"cannot complete job without terminal history: {job}")
        previous = read_completion(queue, job)
        if previous is not None:
            if previous["state"] != state or "expired_at_ns" in previous:
                raise ValueError(f"conflicting completion for {job}")
            if previous["time_source"] == "recorded":
                return
        write_terminal(queue, job, state, now_ns())


def clear(queue: Path) -> None:
    with history_lock(queue):
        for path in (queue / "jobs").glob("*.job"):
            job = path.name
            if job.startswith("."):
                continue
            try:
                headers = read_headers(
                    path, {"estimate_seconds", "idempotency_key_sha256"}
                )
                if headers or regular(timing_path(queue, job)):
                    path.rename(queue / "cancelled" / job)
                    write_terminal(queue, job, "cancelled", now_ns())
                else:
                    path.unlink()
            except FileNotFoundError:
                # Admission or cancellation moved it first.
                continue
            for directory, suffix in (
                ("state", ".state"),
                ("state", ".owner"),
                ("cancel-requests", ".cancel"),
                ("control/external-acks", ".ack"),
            ):
                (queue / directory / f"{job[:-4]}{suffix}").unlink(missing_ok=True)


def process_stat(pid: str) -> list[str]:
    try:
        # comm may contain spaces or parentheses; fields after it start at 3.
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return []


WORKER_PHASES = ("starting", "ready", "after-pid")


def worker_identity(queue: Path) -> tuple[str, list[str]]:
    path = queue / "worker.pid"
    try:
        pid = path.read_text().strip() if regular(path) else ""
    except FileNotFoundError:
        pid = ""
    process = process_stat(pid) if valid_pid(pid) else []
    if not process or process[0] in ("Z", "X"):
        return "", []
    return pid, process


@dataclass(frozen=True)
class WorkerAdmission:
    phase: str
    gpu_lock_file: str


def read_worker_admission(
    queue: Path, pid: str, process: list[str]
) -> WorkerAdmission | None:
    path = queue / "control/worker.admission"
    if not regular(path):
        return None
    try:
        record = json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError, UnicodeError):
        return None
    if (
        isinstance(record, dict)
        and record.get("pid") == pid
        and record.get("start_time") == process[19]
        and type(record.get("timing_version")) is int
        and record["timing_version"] == TIMING_VERSION
        and record.get("phase") in WORKER_PHASES
        and isinstance(record.get("gpu_lock_file"), str)
        and (not record["gpu_lock_file"] or Path(record["gpu_lock_file"]).is_absolute())
    ):
        return WorkerAdmission(record["phase"], record["gpu_lock_file"])
    return None


def publish_worker_admission(queue: Path, pid: str, phase: str, lock_file: str) -> None:
    if phase == "starting":
        require_timing_runtime()
    process = process_stat(pid) if valid_pid(pid) else []
    if (
        not process
        or phase not in WORKER_PHASES
        or (lock_file and not Path(lock_file).is_absolute())
    ):
        raise ValueError("invalid worker admission declaration")
    path = queue / "control/worker.admission"
    regular(path)
    write_record(
        path,
        dict(
            pid=pid,
            start_time=process[19],
            timing_version=TIMING_VERSION,
            phase=phase,
            gpu_lock_file=lock_file,
        ),
    )


def require_estimates(queue: Path) -> None:
    require_timing_runtime()
    pid, process = worker_identity(queue)
    if process:
        if read_worker_admission(queue, pid, process) is None:
            raise ValueError(
                "running queue worker does not support timing records; let it finish and start the updated worker"
            )
        return
    # The worker holds its singleton lock before publishing its identity and
    # after removing it. Avoid treating that transition as a stopped worker.
    try:
        if not lock_available(queue / "worker.lock", fcntl.LOCK_SH):
            raise ValueError(
                "queue worker identity is unavailable; retry after its transition"
            )
    except FileNotFoundError:
        pass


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


def collection_paths(queue: Path, job: str, state: str) -> list[Path]:
    stem = job[:-4]
    return [
        queue / state / job,
        queue / "logs" / f"{stem}.log",
        queue / "state" / f"{stem}.state",
        queue / "state" / f"{stem}.owner",
        timing_path(queue, job),
        queue / "cancel-requests" / f"{stem}.cancel",
        queue / "control/external-acks" / f"{stem}.ack",
    ]


@dataclass
class HistoryEntry:
    job: str
    directories: list[str]
    record: dict[str, Any] | None = None
    protected: bool = False
    problem: str | None = None
    orphaned: bool = False
    timing: dict[str, Any] | None = None


@dataclass
class HistoryFiles:
    files: dict[str, dict[str, Path]]
    terminal: dict[str, list[str]]
    related: set[str]


def scan_history(queue: Path) -> HistoryFiles:
    """Index each directory once, using entry types rather than candidate stats."""
    files: dict[str, dict[str, Path]] = {}
    terminal: dict[str, list[str]] = {}
    related: set[str] = set()
    for directory, suffixes in (
        ("jobs", (".job",)),
        ("running", (".job",)),
        *((state, (".job",)) for state in TERMINAL),
        ("logs", (".log",)),
        ("state", (".state", ".owner", ".timing")),
        ("cancel-requests", (".cancel",)),
        ("control/external-acks", (".ack",)),
        ("control/completions", (".json",)),
    ):
        files[directory] = {}
        with os.scandir(queue / directory) as entries:
            for entry in entries:
                if entry.name.startswith(".") or not entry.name.endswith(suffixes):
                    continue
                # Validate before inspecting any records. Corrupt job data must
                # not hide a symlink, directory or special file for that job.
                if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                    raise ValueError(
                        f"queue history path must be a regular file: {entry.path}"
                    )
                files[directory][entry.name] = Path(entry.path)
                if directory != "control/completions":
                    job = entry.name.rsplit(".", 1)[0] + ".job"
                    related.add(job)
                    if directory in TERMINAL:
                        terminal.setdefault(job, []).append(directory)
    return HistoryFiles(files, terminal, related)


def history_entries(
    queue: Path, *, include_expired: bool = True
) -> Iterator[HistoryEntry]:
    """Inspect under history_lock; only job-local record errors are recoverable."""
    snapshot = scan_history(queue)
    files = snapshot.files
    jobs = set(snapshot.terminal)
    jobs.update(name[:-5] + ".job" for name in files["control/completions"])
    jobs.update(name[:-4] + ".job" for name in files["logs"])
    jobs.update(
        name.removesuffix(".timing") + ".job"
        for name in files["state"]
        if name.endswith(".timing")
    )
    for job in sorted(jobs):
        entry = HistoryEntry(job, snapshot.terminal.get(job, []))
        try:
            completion = files["control/completions"].get(f"{job[:-4]}.json")
            if completion is not None:
                entry.record = parse_completion(completion.read_bytes(), job)
            # Retain record validation (including missing unexpired history),
            # but do no per-job path probes or deletion retries for an already
            # collected tombstone. Any reappearing related file disables this.
            if (
                job not in snapshot.related
                and entry.record is not None
                and "expired_at_ns" in entry.record
            ):
                if include_expired:
                    yield entry
                continue
            if len(entry.directories) > 1:
                raise InvalidQueueRecord("job appears in multiple terminal directories")
            state_value = values(files["state"].get(f"{job[:-4]}.state")).get("state")
            owner = values(files["state"].get(f"{job[:-4]}.owner"))
            entry.protected = (
                owner_running(job, owner)
                or (state_value is not None and state_value not in TERMINAL)
                or job in files["jobs"]
                or job in files["running"]
            )
            terminal_directory = entry.directories[0] if entry.directories else None
            expected = (
                terminal_directory if entry.record is None else entry.record["state"]
            )
            if (
                expected is not None
                and state_value is not None
                and state_value != expected
            ):
                raise InvalidQueueRecord(
                    f"terminal state {state_value} disagrees with history {expected}"
                )
            if entry.record is not None:
                if (
                    terminal_directory is not None
                    and entry.record["state"] != terminal_directory
                ):
                    raise InvalidQueueRecord(
                        "terminal directory disagrees with completion"
                    )
                if (
                    terminal_directory is None
                    and "expired_at_ns" not in entry.record
                    and not entry.protected
                ):
                    raise InvalidQueueRecord("terminal history missing before expiry")
            elif terminal_directory is None and not entry.protected:
                if f"{job[:-4]}.timing" in files["state"]:
                    raise InvalidQueueRecord("timing record without terminal evidence")
                entry.orphaned = True
            if (
                timing_supported()
                and expected is not None
                and not entry.protected
                and (entry.record is None or "timing" not in entry.record)
            ):
                jobfile = (
                    None
                    if terminal_directory is None
                    else files[terminal_directory][job]
                )
                entry.timing = terminal_timing(queue, job, jobfile)
        except InvalidQueueRecord as exc:
            entry.problem = str(exc)
        yield entry


def maintain(queue: Path) -> None:
    migrated = orphaned = inconsistent = 0
    timestamp = now_ns()
    with history_lock(queue):
        if not timing_supported():
            print(
                "[history] timing runtime version mismatch; postponing history collection",
                file=sys.stderr,
            )
            return
        for entry in history_entries(queue, include_expired=False):
            if entry.problem:
                inconsistent += 1
                continue
            if entry.orphaned:
                orphaned += 1
                continue
            if entry.protected:
                continue
            job, record = entry.job, entry.record
            if record is None:
                # No reliable end timestamp exists for old data. Start a full
                # grace period on first observation, never use registration/mtime.
                record = terminal_record(
                    job, entry.directories[0], timestamp, observed=True
                )
                migrated += 1
                changed = True
            else:
                changed = False
            if entry.timing is not None:
                record["timing"] = entry.timing
                changed = True
            if timestamp - record["retention_started_at_ns"] <= RETENTION_NS:
                if changed:
                    write_record(completion_path(queue, job), record)
                continue
            paths = collection_paths(queue, job, record["state"])
            for path in paths:
                regular(path)  # Validate the complete deletion set before acting.
            if "expired_at_ns" not in record:
                record["expired_at_ns"] = timestamp
                changed = True
            if changed:
                write_record(completion_path(queue, job), record)
            # Publish the small tombstone first. Retrying after interruption is
            # safe both for collection and for idempotent registration.
            for path in paths:
                path.unlink(missing_ok=True)
    if migrated:
        print(
            f"[history] {migrated} legacy terminal jobs: retaining for 7 days from first observation (end time unknown)",
            file=sys.stderr,
        )
    if orphaned:
        print(
            f"[history] retaining {orphaned} logs without terminal evidence; inspect with list --include-expired (history=orphaned)",
            file=sys.stderr,
        )
    if inconsistent:
        print(
            f"[history] retaining {inconsistent} inconsistent jobs; inspect with list --include-expired (history=inconsistent)",
            file=sys.stderr,
        )


def list_history(queue: Path) -> None:
    with history_lock(queue):
        for entry in history_entries(queue):
            if entry.problem or entry.orphaned:
                kind = "inconsistent" if entry.problem else "orphaned"
                reason = entry.problem or "log without terminal evidence"
                print(
                    f"{entry.job} resource=- slot=- pid=- pgid=- state=unknown "
                    f"wait=history-{kind} history={kind} "
                    f"directories={','.join(entry.directories) or '-'} reason={json.dumps(reason)}"
                )
            elif (
                not entry.protected
                and entry.record is not None
                and "expired_at_ns" in entry.record
            ):
                print(
                    f"{entry.job} resource=- slot=- pid=- pgid=- state={entry.record['state']} wait=history-expired history=expired"
                )


@dataclass
class ScheduleRow:
    job: ScheduleJob
    state: str
    wait: str
    issue: str = "-"
    pid: str = "-"
    pgid: str = "-"


def schedule_row(
    queue: Path, directory: str, job: str, fallback_wait: str
) -> ScheduleRow:
    pending = directory == "jobs"
    fallback_state = "queued" if pending else "running"
    try:
        headers = read_headers(
            queue / directory / job, {"resource", "issue", "estimate_seconds"}
        )
        timing = read_timing(queue, job)
        estimate = latest_estimate(initial_estimate(headers, job), timing)
        state = state_values(queue, job)
        wrapper_present = pending or owner_running(
            job, state_values(queue, job, "owner")
        )
    except FileNotFoundError:
        return ScheduleRow(
            queue_records.ScheduleJob(
                job, "-", "-", None, None, "admission-transition"
            ),
            fallback_state,
            fallback_wait,
        )
    except InvalidQueueRecord:
        return ScheduleRow(
            queue_records.ScheduleJob(job, "-", "-", None, None, "invalid-job-record"),
            fallback_state,
            fallback_wait,
        )
    resource = headers.get("resource", "all")
    slot = state.get("slot", "-")
    lifecycle = state.get("state", fallback_state)
    wait = state.get("wait", fallback_wait)
    block = None
    if resource not in ("half", "all"):
        resource, block = "invalid", "invalid-resource"
    elif not wrapper_present:
        block = "wrapper-unverified"
    elif lifecycle == "terminating":
        block = (
            wait
            if wait in ("process-group-teardown", "external-teardown")
            else "terminating"
        )
    elif lifecycle not in (("queued", "waiting") if pending else ("running",)):
        block = "admission-transition"
    return ScheduleRow(
        queue_records.ScheduleJob(
            job, resource, slot, estimate, timing["started_at_ns"], block
        ),
        lifecycle,
        wait,
        headers.get("issue") or "-",
        state.get("pid", "-"),
        state.get("pgid", "-"),
    )


def lock_available(path: Path, mode: int) -> bool:
    # An inherited flock can outlive its acquiring process and disappear from
    # /proc/locks. Probe one existing file at a time and release immediately.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"queue lock path is unsafe: {path}")
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


def gpu_wait_reason(
    lock_file: str, running: list[ScheduleRow], head: ScheduleRow
) -> str | None:
    if not lock_file:
        return "gpu-lock-unobservable"
    if head.wait == "admission-gate":
        return "shared-gpu-lock"
    probes = dict.fromkeys(("", ".gate", ".slot-0", ".slot-1"), fcntl.LOCK_EX)
    for row in running:
        job = row.job
        if job.block == "wrapper-unverified":
            return job.block
        if job.resource == job.slot == "all":
            probes.pop("", None)
        elif job.resource == "half" and job.slot in ("0", "1"):
            probes[""] = fcntl.LOCK_SH
            probes.pop(f".slot-{job.slot}", None)
        else:
            return "admission-transition"
    # The waiting wrapper can itself hold the gate, and a half waiting on an
    # all can hold one slot. Attribute those only when it reports that wait.
    if head.wait == "main-exclusive-lock":
        probes.pop(".gate")
    elif head.wait == "main-shared-lock" and head.job.slot in ("0", "1"):
        probes[".gate"] = fcntl.LOCK_SH
        probes.pop(f".slot-{head.job.slot}", None)
    elif head.wait == "slot-capacity":
        probes[".gate"] = fcntl.LOCK_SH
    try:
        if any(
            not lock_available(Path(lock_file + suffix), mode)
            for suffix, mode in probes.items()
        ):
            return "shared-gpu-lock"
    except (OSError, ValueError):
        return "gpu-lock-unobservable"
    return None


def worker_wait_reason(queue: Path, observer_lock: str) -> str | None:
    pid, process = worker_identity(queue)
    if not process:
        return "worker-stopped"
    if process[0] in ("T", "t"):
        return "worker-paused"
    if (queue / "stop").exists():
        return "worker-stopping"
    worker = read_worker_admission(queue, pid, process)
    if worker is None or worker.phase == "starting":
        return "worker-admission-unknown"
    if worker.phase == "after-pid":
        return "worker-after-pid"
    if not worker.gpu_lock_file or not observer_lock:
        return "worker-lock-unverified"
    if Path(worker.gpu_lock_file) != Path(observer_lock):
        return "worker-lock-mismatch"
    return None


def time_label(at_ns: int | None) -> str:
    if at_ns is None:
        return "unknown"
    seconds = at_ns // NS_PER_SECOND
    try:
        return (
            datetime.fromtimestamp(seconds, UTC)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z")
        )
    except (OverflowError, OSError, ValueError):
        return f"epoch-seconds:{seconds}"


def schedule(queue: Path, lock_file: str) -> None:
    require_timing_runtime()
    with history_lock(queue):
        timestamp = now_ns()
        queued = ordered_jobs(queue / "jobs")
        executing = ordered_jobs(queue / "running")
        running_ids = set(executing)
        running = [schedule_row(queue, "running", job, "none") for job in executing]
        pending = [
            schedule_row(queue, "jobs", job, "next" if index == 0 else "fifo")
            for index, job in enumerate(queued)
            if job not in running_ids
        ]
        block = None
        if pending:
            block = worker_wait_reason(queue, lock_file)
            if block is None and running_ids.intersection(queued):
                block = "admission-transition"
            if block is None:
                head = pending[0]
                block = (
                    "d-capacity"
                    if head.wait == "d-capacity"
                    else gpu_wait_reason(lock_file, running, head)
                )
        forecast = queue_records.forecast_schedule(
            timestamp, [row.job for row in running], [row.job for row in pending], block
        )
    print(f"schedule: as_of={time_label(timestamp)} scope=local-fifo times=estimates")
    rows = [*(("-", row) for row in running), *enumerate(pending, 1)]
    for order, row in rows:
        job = row.job
        start, end = forecast[job.job]
        registered = queue_records.registered_at_ns(job.job)
        admission = timestamp if order != "-" else start.at_ns
        if registered is None or admission is None or registered > admission:
            elapsed, elapsed_reason = "unknown", "missing-registration-or-start-time"
        else:
            elapsed, elapsed_reason = (
                str((admission - registered) // NS_PER_SECOND),
                "-",
            )
        source = "recorded" if order == "-" else "estimated"
        print(
            f"{job.job} resource={job.resource} slot={job.slot} pid={row.pid} pgid={row.pgid} "
            f"state={row.state} wait={row.wait} fifo={order} issue={json.dumps(row.issue)} "
            f"waited_seconds={elapsed} wait_time_reason={elapsed_reason} "
            f"estimate_seconds={job.estimate_seconds or 'unknown'} "
            f"start={time_label(start.at_ns)} start_source={source if start.at_ns is not None else 'unknown'} "
            f"start_reason={start.reason} end={time_label(end.at_ns)} end_reason={end.reason}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "name",
            "order",
            "maintain",
            "complete",
            "expired",
            "list-history",
            "estimate",
            "set-estimate",
            "record-start",
            "schedule",
            "clear",
            "require-estimates",
            "worker-admission",
        ),
    )
    parser.add_argument("path")
    parser.add_argument("arguments", nargs="*")
    args = parser.parse_args()
    queue = Path(args.path)
    try:
        if args.action == "name":
            print(job_name(args.path, args.arguments[0]))
        elif args.action == "estimate":
            print(estimate_seconds(args.path))
        elif args.action == "order":
            jobs = ordered_jobs(queue, newest="newest" in args.arguments)
            if "first" in args.arguments:
                jobs = jobs[:1]
            elif "ten" in args.arguments:
                jobs = jobs[:10]
            for job in jobs:
                print(job)
        elif args.action == "maintain":
            maintain(queue)
        elif args.action == "complete":
            complete(queue, args.arguments[0], args.arguments[1])
        elif args.action == "set-estimate":
            set_estimate(queue, args.arguments[0], estimate_seconds(args.arguments[1]))
        elif args.action == "record-start":
            record_start(queue, args.arguments[0])
        elif args.action == "schedule":
            schedule(queue, args.arguments[0])
        elif args.action == "require-estimates":
            require_estimates(queue)
        elif args.action == "worker-admission":
            publish_worker_admission(
                queue, args.arguments[0], args.arguments[1], args.arguments[2]
            )
        elif args.action == "clear":
            clear(queue)
        elif args.action == "expired":
            record = read_completion(queue, args.arguments[0])
            if record is None or "expired_at_ns" not in record:
                return 1
            print(record["state"])
        elif args.action == "list-history":
            list_history(queue)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        print(f"error: queue history: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
