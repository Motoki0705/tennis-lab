#!/usr/bin/env python3
"""Show the training queue: jobs, forecasts, and one job until it ends (stdlib only).

Nothing here changes a job. queue_history.py owns the records.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

# The helper beside this file locates the shared module. An isolated Python
# (-I) does not look there by itself.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_history import (  # noqa: E402
    TERMINAL,
    InvalidQueueRecord,
    history_entries,
    history_lock,
    initial_estimate,
    job_outcome,
    latest_estimate,
    lock_available,
    now_ns,
    ordered_jobs,
    published_jobs,
    queue_records,
    read_headers,
    read_notice,
    read_timing,
    read_worker_admission,
    require_runtime,
)

if TYPE_CHECKING:
    from src.utils.training_queue import Outcome, ScheduleJob

RECENT_JOBS = 10
# 1 and 2 stay free of results: every program can end that way by accident.
WAIT_RESULTS = {"done": 0, "failed": 3, "cancelled": 4}
WAIT_TIMEOUT, WAIT_STUCK = 5, 6


def outcome_fields(outcome: Outcome | None) -> str:
    code = None if outcome is None else outcome["exit_code"]
    reason = None if outcome is None else outcome["reason"]
    return (
        f"exit_code={'-' if code is None else code} "
        f"reason={'-' if reason is None else json.dumps(reason, ensure_ascii=False)}"
    )


def job_row(queue: Path, directory: str, job: str, wait: str) -> str:
    """One job as ``key=value`` fields; it can move while it is being read."""
    fallback = {"jobs": "queued"}.get(directory, directory)
    try:
        headers = read_headers(queue / directory / job, {"resource"})
        resource = headers.get("resource", "all")
        state = queue_records.state_values(queue, job)
    except FileNotFoundError:
        resource, state = "-", {}
    except InvalidQueueRecord:
        resource, state = "invalid", {}
    if resource not in ("half", "all", "-"):
        resource = "invalid"
    row = (
        f"{job} resource={resource} slot={state.get('slot', '-')} "
        f"pid={state.get('pid', '-')} pgid={state.get('pgid', '-')} "
        f"state={state.get('state', fallback)} wait={state.get('wait', wait)}"
    )
    if directory not in TERMINAL:
        return row
    return f"{row} {outcome_fields(recorded_outcome(queue, job, directory))}"


def recorded_outcome(queue: Path, job: str, state: str) -> Outcome | None:
    """The outcome in the completion record, or in the log of an older record."""
    try:
        record = queue_records.read_completion(queue, job)
        if record is not None and "outcome" in record:
            outcome: Outcome = record["outcome"]
            return outcome
        return job_outcome(queue, job, state)
    except (OSError, ValueError):
        # Maintenance reports and retains such a job as inconsistent.
        return None


def pending_rows(queue: Path) -> list[str]:
    return [
        job_row(queue, "jobs", job, "fifo" if index else "next")
        for index, job in enumerate(ordered_jobs(queue / "jobs"))
    ]


def directory_rows(queue: Path, directory: str) -> list[str]:
    return [
        job_row(queue, directory, job, "none")
        for job in sorted(published_jobs(queue / directory))
    ]


def status(queue: Path, lock_file: str, *, forecast: bool) -> None:
    pid, _ = queue_records.worker_identity(queue)
    print(f"worker: RUNNING (PID {pid})" if pid else "worker: stopped")
    pending, running = pending_rows(queue), directory_rows(queue, "running")
    finished = {state: ordered_jobs(queue / state) for state in TERMINAL}
    waiting = sum(" state=waiting " in row for row in pending)
    print("gpu-capacity: slots=2 mode=logical-only mig=unchanged vram-hard-cap=none")
    print(
        f"queued={len(pending) - waiting} running={len(running) + waiting} "
        + " ".join(f"{state}={len(jobs)}" for state, jobs in finished.items())
    )
    print(f"executing={len(running)} waiting={waiting}")
    notice = read_notice(queue)
    if notice:
        print(
            f"history: inconsistent={notice['inconsistent']} orphaned={notice['orphaned']} "
            "(details: list --include-expired)"
        )
    if forecast:
        schedule(queue, lock_file)
    for title, rows in (
        ("running:", [] if forecast else running),
        ("pending (run order):", [] if forecast else pending),
        *(
            (
                f"{'completed' if state == 'done' else state} (latest {RECENT_JOBS}):",
                [
                    job_row(queue, state, job, "none")
                    for job in reversed(jobs[-RECENT_JOBS:])
                ],
            )
            for state, jobs in finished.items()
        ),
    ):
        if rows:
            print(title)
            print("\n".join(f"  {row}" for row in rows))


def list_jobs(
    queue: Path, lock_file: str, *, forecast: bool, include_expired: bool
) -> None:
    if forecast:
        schedule(queue, lock_file)
        rows = []
    else:
        rows = [*pending_rows(queue), *directory_rows(queue, "running")]
    for state in TERMINAL:
        rows += directory_rows(queue, state)
    for row in rows:
        print(row)
    if include_expired:
        list_history(queue)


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
                    f"{entry.job} resource=- slot=- pid=- pgid=- state={entry.record['state']} wait=history-expired history=expired "
                    + outcome_fields(entry.record.get("outcome"))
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
            queue / directory / job,
            {"resource", "issue", "estimate_seconds", "after"},
        )
        timing = read_timing(queue, job)
        estimate = latest_estimate(initial_estimate(headers, job), timing)
        state = queue_records.state_values(queue, job)
        wrapper_present = pending or queue_records.owner_running(
            job, queue_records.state_values(queue, job, "owner")
        )
        after = tuple(headers.get("after", "").split())
        completions = [queue_records.read_completion(queue, name) for name in after]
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
    elif any(
        record is not None and record["state"] != "done" for record in completions
    ):
        block = "prerequisite-not-done"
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
            job, resource, slot, estimate, timing["started_at_ns"], block, after
        ),
        lifecycle,
        wait,
        headers.get("issue") or "-",
        state.get("pid", "-"),
        state.get("pgid", "-"),
    )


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
        probes.pop(".gate", None)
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
    pid, process = queue_records.worker_identity(queue)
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
    seconds = at_ns // queue_records.NS_PER_SECOND
    try:
        return (
            datetime.fromtimestamp(seconds, UTC)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z")
        )
    except (OverflowError, OSError, ValueError):
        return f"epoch-seconds:{seconds}"


def schedule(queue: Path, lock_file: str) -> None:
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
                str((admission - registered) // queue_records.NS_PER_SECOND),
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


def wait(queue: Path, job: str, timeout: float | None) -> int:
    """Follow one job and tell its result apart from every reason to give up."""
    places = ("jobs", "running", *TERMINAL)
    if queue_records.read_completion(queue, job) is None and not any(
        queue_records.regular(queue / place / job) for place in places
    ):
        raise ValueError(f"no such job in {queue}: {job}")
    deadline = None if timeout is None else time.monotonic() + timeout
    shown = ""
    for status in queue_records.follow_job(queue, job):
        if status.completion is not None:
            return report(queue, job, status.completion)
        line = f"{job} state={status.state} wait={status.wait}"
        if status.problem is not None:
            print(f"{line}: {status.problem}")
            return WAIT_STUCK
        if deadline is not None and time.monotonic() >= deadline:
            print(f"{line}: not finished after {timeout:g} seconds")
            return WAIT_TIMEOUT
        if line != shown:
            print(line, file=sys.stderr, flush=True)
            shown = line
    raise AssertionError("a job is followed until its completion")


def report(queue: Path, job: str, completion: dict[str, Any]) -> int:
    state = completion["state"]
    outcome = recorded_outcome(queue, job, state)
    print(f"{job} state={state} {outcome_fields(outcome)}")
    log = queue / "logs" / f"{job.removesuffix('.job')}.log"
    if log.exists():
        print(f"log: {log}")
    for line in outcome["log_tail"] if outcome else ():
        print(f"  | {line}")
    return WAIT_RESULTS[state]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "list", "wait"))
    parser.add_argument("queue", type=Path)
    parser.add_argument("job", nargs="?")
    parser.add_argument("--lock-file", default="")
    parser.add_argument("--schedule", action="store_true")
    parser.add_argument("--include-expired", action="store_true")
    parser.add_argument("--timeout", type=float)
    args = parser.parse_args()
    try:
        require_runtime()
        if args.action == "wait":
            return wait(args.queue, args.job, args.timeout)
        if args.action == "status":
            status(args.queue, args.lock_file, forecast=args.schedule)
        else:
            list_jobs(
                args.queue,
                args.lock_file,
                forecast=args.schedule,
                include_expired=args.include_expired,
            )
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: queue view: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
