#!/usr/bin/env python3
"""Queue filename ordering and bounded history (stdlib only).

The shell owns process teardown. Only its terminal publications, or legacy
files already in terminal directories, authorize history collection here.
queue_view.py shows the queue and queue_repro.py keeps what a job ran.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
import time
from collections.abc import Iterator, Sequence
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
    from src.utils.training_queue import JobTiming, Outcome

RUNTIME_VERSION = 2
# Declared by a worker that records starts and estimates.
TIMING_VERSION = 1


def runtime_current() -> bool:
    # git-sync and the installer replace this helper and the shared module one
    # after the other. Jobs that end in between still publish their terminal
    # record, for which the names imported above are enough.
    return getattr(queue_records, "RUNTIME_VERSION", None) == RUNTIME_VERSION


def require_runtime() -> None:
    if not runtime_current():
        raise ValueError("queue runtime version mismatch; deploy the complete runtime")


def now_ns() -> int:
    value = os.environ.get("TRAINING_QUEUE_TEST_NOW_NS")
    result = time.time_ns() if value is None else int(value)
    if not 0 < result <= CEILING:
        raise ValueError("queue clock must be a positive epoch nanosecond value")
    return result


def job_name(pid: str, name: str, after: Sequence[str]) -> str:
    # Names give the order of the queue. A clock that was set back must not put
    # a job in front of the jobs it waits for.
    timestamp = max([now_ns(), *(registration_order(job)[0] + 1 for job in after)])
    seconds, nanos = divmod(timestamp, 10**9)
    readable = datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%dT%H-%M-%S")
    return f"0-{CEILING - timestamp:019d}_{readable}-{nanos:09d}Z_{pid}_{name}"


def published_jobs(directory: Path) -> list[str]:
    return [p.name for p in directory.glob("*.job") if not p.name.startswith(".")]


def ordered_jobs(directory: Path) -> list[str]:
    return sorted(published_jobs(directory), key=registration_order)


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


def set_estimate(queue: Path, job: str, seconds: int) -> None:
    with history_lock(queue):
        require_estimates(queue)
        if (
            read_completion(queue, job) is not None
            or not any(
                regular(queue / directory / job) for directory in ("jobs", "running")
            )
            or queue_records.state_values(queue, job).get("state")
            in ("terminating", *TERMINAL)
        ):
            raise ValueError(f"estimate updates require a queued or running job: {job}")
        timing = read_timing(queue, job)
        timing["updates"].append(dict(estimate_seconds=seconds, updated_at_ns=now_ns()))
        write_record(timing_path(queue, job), timing)


def record_start(queue: Path, job: str) -> None:
    with history_lock(queue):
        if not runtime_current():
            print(
                f"[history] queue runtime version mismatch at launch: {job}",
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


REASON_PREFIX = "[queue] "
LOG_TAIL_LINES, LOG_LINE_LIMIT, LOG_TAIL_LIMIT = 20, 500, 4096
TERMINAL_CONTROL = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|[\x00-\x08\x0b-\x1f\x7f]"
)


def log_lines(path: Path) -> list[str]:
    """The end of a log as a terminal would leave it: progress bars rewrite lines."""
    if not regular(path):
        return []
    with path.open("rb") as stream:
        stream.seek(max(0, stream.seek(0, os.SEEK_END) - 64 * 1024))
        text = stream.read().decode(errors="replace")
    return [
        TERMINAL_CONTROL.sub("", line.rstrip("\r").rpartition("\r")[2]).rstrip()
        for line in text.removesuffix("\n").split("\n")
    ]


def job_outcome(queue: Path, job: str, state: str) -> Outcome:
    """Why a job ended. Its log expires; the completion record keeps this part.

    The shell closes the log of an unsuccessful job with an optional
    ``[queue] reason`` line and ``exit_code=N``.
    """
    if state == "done":
        return dict(exit_code=0, reason=None, log_tail=[])
    lines = log_lines(queue / "logs" / f"{job[:-4]}.log")
    code = re.fullmatch(r"(.*)exit_code=(\d{1,3})", lines[-1]) if lines else None
    if code is not None:
        lines[-1:] = [code[1]] if code[1] else []
    reason = None
    if lines and lines[-1].startswith(REASON_PREFIX):
        reason = lines.pop().removeprefix(REASON_PREFIX)[:LOG_LINE_LIMIT]
    tail: list[str] = []
    if state == "failed":
        size = 0
        for line in reversed([line for line in lines if line][-LOG_TAIL_LINES:]):
            size += len(line[:LOG_LINE_LIMIT].encode())
            if size > LOG_TAIL_LIMIT:
                break
            tail.insert(0, line[:LOG_LINE_LIMIT])
    exit_code = int(code[2]) if code is not None and int(code[2]) <= 255 else None
    return dict(exit_code=exit_code, reason=reason, log_tail=tail)


def write_terminal(queue: Path, job: str, state: str, timestamp: int) -> None:
    record = terminal_record(job, state, timestamp)
    try:
        record["outcome"] = job_outcome(queue, job, state)
    except (OSError, ValueError) as exc:
        # The end of a job must be published even when its log is unreadable.
        print(f"[history] no outcome recorded for {job}: {exc}", file=sys.stderr)
    if runtime_current():
        try:
            timing = terminal_timing(queue, job, queue / state / job)
        except InvalidQueueRecord as exc:
            print(f"[history] retaining unreadable timing data: {exc}", file=sys.stderr)
        else:
            if timing is not None:
                record["timing"] = timing
    else:
        print(
            f"[history] queue runtime version mismatch; recording terminal state for {job} and retaining timing files",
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


WORKER_PHASES = ("starting", "ready", "after-pid")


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
    process = queue_records.process_stat(pid) if queue_records.valid_pid(pid) else []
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


def require_estimates(queue: Path) -> None:
    pid, process = queue_records.worker_identity(queue)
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
            state_value = queue_records.record_values(
                files["state"].get(f"{job[:-4]}.state")
            ).get("state")
            owner = queue_records.record_values(files["state"].get(f"{job[:-4]}.owner"))
            entry.protected = (
                queue_records.owner_running(job, owner)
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
                expected is not None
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


def notice_path(queue: Path) -> Path:
    return queue / "control/history.notice"


def read_notice(queue: Path) -> dict[str, Any]:
    """The retained records that the last maintenance found, for ``status``."""
    path = notice_path(queue)
    try:
        record = json.loads(path.read_bytes()) if regular(path) else {}
    except (FileNotFoundError, ValueError):
        record = {}
    return record if isinstance(record, dict) else {}


def report_retained(queue: Path, retained: dict[str, list[str]]) -> None:
    """Report records that need a person once, and again when they change."""
    digest = hashlib.sha256(json.dumps(retained, sort_keys=True).encode()).hexdigest()
    counts = {kind: len(jobs) for kind, jobs in retained.items()}
    if not any(counts.values()):
        if regular(notice_path(queue)):
            notice_path(queue).unlink()
        return
    notice = dict(counts, jobs_sha256=digest)
    if read_notice(queue) == notice:
        return
    write_record(notice_path(queue), notice)
    if counts["orphaned"]:
        print(
            f"[history] retaining {counts['orphaned']} logs without terminal evidence; inspect with list --include-expired (history=orphaned)",
            file=sys.stderr,
        )
    if counts["inconsistent"]:
        print(
            f"[history] retaining {counts['inconsistent']} inconsistent jobs; inspect with list --include-expired (history=inconsistent) and settle each with resolve",
            file=sys.stderr,
        )


def maintain(queue: Path) -> None:
    migrated = 0
    retained: dict[str, list[str]] = {"inconsistent": [], "orphaned": []}
    timestamp = now_ns()
    with history_lock(queue):
        if not runtime_current():
            print(
                "[history] queue runtime version mismatch; postponing history collection",
                file=sys.stderr,
            )
            return
        for entry in history_entries(queue, include_expired=False):
            if entry.problem:
                retained["inconsistent"].append(entry.job)
                continue
            if entry.orphaned:
                retained["orphaned"].append(entry.job)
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
                if "outcome" not in record:
                    record["outcome"] = job_outcome(queue, job, record["state"])
                changed = True
            if changed:
                write_record(completion_path(queue, job), record)
            # Publish the small tombstone first. Retrying after interruption is
            # safe both for collection and for idempotent registration.
            for path in paths:
                path.unlink(missing_ok=True)
        report_retained(queue, retained)
    if migrated:
        print(
            f"[history] {migrated} legacy terminal jobs: retaining for 7 days from first observation (end time unknown)",
            file=sys.stderr,
        )


def prerequisite(queue: Path, job: str) -> str:
    """How a job that another one waits for has ended; empty while it can end.

    A problem can also be a transition that is under way: ask again before
    acting on it.
    """
    status = queue_records.observe_job(queue, job)
    if status.completion is not None:
        return status.phase
    ended = status.lost or status.phase == "unpublished"
    return status.problem or "" if ended else ""


def owned(queue: Path, job: str) -> bool:
    try:
        return queue_records.owner_running(
            job, queue_records.state_values(queue, job, "owner")
        )
    except InvalidQueueRecord:
        # Unreadable owners are among the records that need settling.
        return False


def resolve(queue: Path, job: str, state: str) -> None:
    """Settle an inconsistent job in the terminal directory that holds its file.

    The contradictory records become evidence in its completion record, and the
    normal retention period starts now.
    """
    if state not in TERMINAL:
        raise ValueError(f"state must be one of {', '.join(TERMINAL)}: {state}")
    with history_lock(queue):
        completion = completion_path(queue, job)
        entry = next((e for e in history_entries(queue) if e.job == job), None)
        if entry is None or entry.problem is None:
            raise ValueError(f"no inconsistent history to resolve: {job}")
        if (
            entry.protected
            or owned(queue, job)
            or any(
                regular(queue / directory / job) for directory in ("jobs", "running")
            )
        ):
            raise ValueError(f"job is still active: {job}")
        if entry.directories != [state]:
            raise ValueError(
                f"{job} is in {', '.join(entry.directories) or 'no terminal directory'}, not in {state} alone"
            )
        sidecars = [
            path
            for path in (
                completion,
                *(
                    queue / "state" / f"{job[:-4]}{suffix}"
                    for suffix in (".state", ".owner")
                ),
            )
            if regular(path)
        ]
        record = terminal_record(job, state, now_ns(), observed=True)
        record["resolved"] = dict(
            problem=entry.problem,
            records={
                path.name: path.read_bytes().decode(errors="replace")
                for path in sidecars
            },
        )
        # Save the evidence first: an interrupted repair can be repeated.
        write_record(completion, record)
        for path in sidecars:
            if path != completion:
                path.unlink()


# These keep running jobs safe while a deployment replaces the shared module.
ANY_RUNTIME = ("maintain", "order", "record-start", "complete")
ACTIONS = (
    *ANY_RUNTIME,
    "name",
    "expired",
    "prerequisite",
    "estimate",
    "set-estimate",
    "require-estimates",
    "worker-pid",
    "worker-admission",
    "admission-problem",
    "clear",
    "resolve",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("path")
    parser.add_argument("arguments", nargs="*")
    args = parser.parse_args()
    queue, arguments = Path(args.path), args.arguments
    try:
        if args.action not in ANY_RUNTIME:
            require_runtime()
        if args.action == "maintain":
            maintain(queue)
        elif args.action == "order":
            # Workers of every version ask for the head of the queue this way.
            print("\n".join(ordered_jobs(queue)[: 1 if "first" in arguments else None]))
        elif args.action == "record-start":
            record_start(queue, arguments[0])
        elif args.action == "complete":
            complete(queue, arguments[0], arguments[1])
        elif args.action == "name":
            print(job_name(args.path, arguments[0], arguments[1:]))
        elif args.action == "expired":
            record = read_completion(queue, arguments[0])
            if record is None or "expired_at_ns" not in record:
                return 1
            print(record["state"])
        elif args.action == "prerequisite":
            print(prerequisite(queue, arguments[0]))
        elif args.action == "estimate":
            print(estimate_seconds(args.path))
        elif args.action == "set-estimate":
            set_estimate(queue, arguments[0], estimate_seconds(arguments[1]))
        elif args.action == "require-estimates":
            require_estimates(queue)
        elif args.action == "worker-pid":
            pid, _ = queue_records.worker_identity(queue)
            if not pid:
                return 1
            print(pid)
        elif args.action == "worker-admission":
            publish_worker_admission(queue, arguments[0], arguments[1], arguments[2])
        elif args.action == "admission-problem":
            print(queue_records.admission_problem(queue) or "")
        elif args.action == "clear":
            clear(queue)
        elif args.action == "resolve":
            resolve(queue, arguments[0], arguments[1])
    except (OSError, ValueError, KeyError, IndexError) as exc:
        print(f"error: queue history: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
