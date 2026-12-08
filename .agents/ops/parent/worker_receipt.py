"""Receive an owned parent event using the saved worker termination evidence."""

from __future__ import annotations

import math
import os
import re
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dispatcher.runtime import INSPECT_TIMEOUT
from lib.ops_review import progression_receipt
from lib.state_files import read_state_text

from . import (
    command_attempt,
    manual_workers,
    notification_owners,
    worker_followup,
    worker_notifications,
    worker_result,
    worker_slots,
)
from .policy import digest
from .state import RegistryConflict, Store

REPORT_PREVIEW = 3500


@dataclass(frozen=True)
class Result:
    id: str
    child: int
    worker: str
    delegation_id: str
    directory: Path
    state: str
    reason: str | None
    finished_at: float
    followup: dict[str, Any] | None
    job_id: str | None = None
    received: bool = False


def _recover_registered(
    store: Store,
    key: str,
    row: dict[str, Any],
    child: int,
    worker: str,
    *,
    timeout: float,
) -> None:
    """Bring a saved run without a controller receipt into the same inbox."""
    try:
        task = manual_workers.reserved_task(row, child, worker)
        directories = manual_workers.run_directories(store, task)
        if not directories:
            return
        directory = directories[-1]
        if manual_workers.repair_for_run(task, directory) is not None:
            return  # The review progression owns this report.
        followup = worker_followup.for_run(task, directories, len(directories) - 1)
        if followup is not None and (
            followup["state"] not in worker_result.TERMINAL_STATES
            or not worker_followup.inherited_owner(row, followup)
            or worker_notifications._identifier(followup)
            in row.get(worker_notifications.FIELD, {})
        ):
            return
        record = manual_workers.confirmed_result(task, directory, timeout=timeout)
        if not record.get("agent_spawned", True):
            return
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        OverflowError,
        subprocess.SubprocessError,
    ):
        return  # No terminal event until the saved run and cleanup are verified.

    with store.operation(key), store.locked():
        current = store.parents.get(key, {})
        target = worker_slots.record(current, child, worker)
        if (
            current.get("dispatch")
            or notification_owners.assignment(current)
            != notification_owners.assignment(row)
            or target != task
        ):
            return
        try:
            saved, _ = manual_workers.json_record(directory / "result.json")
        except (OSError, ValueError):
            return
        if saved != record:
            return
        if followup is None:
            state, reason, wait = classify(directory, record, legacy=True)
            if state == "waiting":
                state, reason = "needs_parent", "legacy_wait_requires_continuation"
            followup = {
                "id": digest(
                    [
                        "registered-worker-run",
                        target["delegation_id"],
                        str(directory),
                        record["run_id"],
                    ]
                ),
                "delegation_id": target["delegation_id"],
                "owner": current["session"],
                "generation": current["generation"],
                "state": state,
                "reason": reason,
                "wait": wait,
                "run_dir": str(directory),
                "run_dirs": [str(directory)],
                "resumptions": [],
            }
            target.setdefault("manual_followup_history", {})[followup["id"]] = followup
        if (
            worker_followup.terminal_notice(
                current, followup, child, worker, recovered=True
            )
            is not None
        ):
            target.setdefault(
                "worker_ended",
                {
                    "delegation_id": target["delegation_id"],
                    "evidence": "Common runner confirmed termination and cleanup.",
                },
            )
            store.save()


def _manual(
    store: Store,
    row: dict[str, Any],
    identity: str,
    select: Callable[[int, str, str], bool],
    *,
    current_only: bool,
    include_handled: bool,
    include_received_decisions: bool,
) -> Iterator[Result]:
    for notice in worker_notifications.available(
        row,
        identity,
        include_handled=include_handled,
        current_only=current_only,
        include_received_decisions=include_received_decisions,
    ):
        child, worker = notice["child"], notice["worker"]
        if not select(child, worker, notice["id"]):
            continue
        task = worker_slots.record(row, child, worker)
        for followup in (
            task.get("manual_followup"),
            *task.get("manual_followup_history", {}).values(),
        ):
            if not followup or not followup.get("run_dir"):
                continue
            if worker_notifications._identifier(followup) != notice["id"]:
                continue
            directory = Path(followup["run_dir"])
            if directory not in {
                manual_workers.run_directory(store, run)
                for run in manual_workers.worker_runs(task)
                if run["delegation_id"] == followup["delegation_id"]
            }:
                raise ValueError("worker result does not match a saved run")
            yield Result(
                notice["id"],
                child,
                worker,
                followup["delegation_id"],
                directory,
                notice["result"],
                followup.get("reason"),
                notice["finished_at"],
                worker_followup.public_view(followup),
                received=row[worker_notifications.FIELD][notice["id"]]["acknowledged"],
            )
            break
        else:
            raise ValueError("worker result has no matching follow-up history")


def managed_result_id(dispatch: dict[str, Any], job: dict[str, Any]) -> str:
    return digest(["dispatcher-worker-result", dispatch["assignment_id"], job["id"]])


def _managed(
    row: dict[str, Any],
    select: Callable[[int, str, str], bool],
    *,
    current_only: bool,
    include_handled: bool,
    include_received_decisions: bool,
) -> Iterator[Result]:
    dispatch = row["dispatch"]
    jobs = sorted(
        dispatch["jobs"].values(), key=lambda job: job["sequence"], reverse=True
    )
    considered: set[tuple[int, str]] = set()
    for job in jobs:
        if job["role"] != "implementation" or job.get("repair"):
            continue
        child, worker = job["child"], job.get("worker_name", worker_slots.PRIMARY)
        identifier = managed_result_id(dispatch, job)
        if not select(child, worker, identifier):
            continue
        followup = job.get("worker_result")
        if current_only:
            slot = child, worker
            if slot in considered:
                continue
            considered.add(slot)
        if job["phase"] not in {"ended", "recovery_required"} or (
            job.get("result_received") and not (include_handled or include_received_decisions)
        ):
            continue
        if followup and followup["state"] in {"waiting", "continued"}:
            continue
        directory = Path(job["directory"]) / "runtime"
        state, reason = "runtime_failed", job.get("diagnostic")
        finished_at = float(job.get("finished_at", 0))
        if followup:
            state, reason = followup["state"], followup.get("reason")
        elif not job.get("cancelled_before_start") and job["phase"] == "ended":
            # Older supervisors saved cleanup and runner identity, but no
            # receipt. The current reader can recover it without changing it.
            record = manual_workers.json_record(directory / "result.json")[0]
            if job.get("runtime_run_id") not in (
                None,
                record.get("run_id"),
            ) or not record.get("cleanup_complete"):
                raise ValueError("dispatcher result does not match the ended job")
            state, reason, _ = classify(directory, record)
            if state == "waiting":
                state, reason = "needs_parent", "legacy_wait_requires_continuation"
            finished_at = float(record.get("finished_at") or 0)
        if job["phase"] == "recovery_required":
            state = "needs_parent"
        if job.get("result_received") and not include_handled and state != "needs_parent":
            continue
        yield Result(
            identifier,
            child,
            worker,
            job["delegation_id"],
            directory,
            state,
            reason,
            finished_at,
            followup,
            job["id"],
            job.get("result_received", False),
        )


def classify(
    directory: Path, record: dict[str, Any], *, legacy: bool = False
) -> tuple[str, str | None, dict[str, Any] | None]:
    if record["result"] != "completed":
        return "runtime_failed", record.get("turn_end_reason"), None
    try:
        text = read_state_text(directory / "final.md")
        if (
            legacy
            and text.strip()
            and not any(
                line.lstrip().startswith(worker_result.PREFIX)
                for line in text.splitlines()
            )
        ):
            return "needs_parent", "legacy_report_unstructured", None
        report = worker_result.parse_report(text)
    except (OSError, ValueError) as exc:
        return "error", str(exc), None
    wait = report["wait"]
    if wait and wait["kind"] == "ci":
        return "needs_parent", "legacy_ci_wait", wait
    return report["state"], None, wait


def results(
    store: Store,
    row: dict[str, Any],
    identity: str,
    *,
    child: int | None = None,
    worker: str | None = None,
    result_id: str | None = None,
    include_handled: bool = False,
    include_received_decisions: bool = False,
) -> list[Result]:
    """Select current slot results, or retrieve a historical receipt by its ID."""
    def select(n: int, name: str, identifier: str) -> bool:
        return (
            (child is None or child == n)
            and (worker is None or worker == name)
            and (result_id is None or result_id == identifier)
        )

    options = {
        "current_only": result_id is None,
        "include_handled": include_handled or result_id is not None,
        "include_received_decisions": include_received_decisions,
    }
    source = (
        _managed(row, select, **options)
        if row.get("dispatch")
        else _manual(store, row, identity, select, **options)
    )
    return sorted(source, key=lambda r: (r.finished_at, r.id))


def continuation_source(
    store: Store,
    row: dict[str, Any],
    identity: str,
    child: int,
    worker: str,
    result_id: str,
) -> Path | None:
    """Resolve a receipt or a repair result without publishing a second event."""
    received = results(
        store, row, identity, child=child, worker=worker, result_id=result_id
    )
    if received:
        return received[0].directory
    if dispatch := row.get("dispatch"):
        for job in dispatch["jobs"].values():
            if (
                job["role"] == "implementation"
                and job["child"] == child
                and job.get("worker_name", worker_slots.PRIMARY) == worker
                and job.get("repair")
                and job["phase"] == "ended"
                and not job.get("cancelled_before_start")
                and managed_result_id(dispatch, job) == result_id
            ):
                return Path(job["directory"]) / "runtime"
        return None
    task = worker_slots.record(row, child, worker)
    for directory in manual_workers.run_directories(store, task):
        attempt = manual_workers.repair_for_run(task, directory)
        if attempt and manual_workers.repair_result_id(attempt, directory) == result_id:
            return directory
    return None


def _report(result: Result) -> tuple[str | None, dict[str, Any]]:
    final = None
    report: dict[str, Any] = {}
    try:
        final = read_state_text(result.directory / "final.md")
        report = worker_result.parse_report(final)
    except (OSError, ValueError):
        # A failed runner may have no report. Older reports also lacked
        # structured evidence, which must remain explicitly unconfirmed.
        pass
    return final, report


def received_verification(
    store: Store, row: dict[str, Any], identity: str, child: int, pr: int, head: str
) -> list[dict[str, Any]] | None:
    """Use the latest result from the creating slot, pinned to the reviewed HEAD."""
    delegation = worker_slots.record(row, child, worker_slots.PRIMARY).get("delegation_id")
    received = [
        item
        for item in results(
            store,
            row,
            identity,
            child=child,
            worker=worker_slots.PRIMARY,
            include_handled=True,
        )
        if item.delegation_id == delegation
    ]
    if received:
        latest = received[-1]
        if latest.received and latest.state == "done":
            _, report = _report(latest)
            if report.get("pr") == pr and report.get("head") == head:
                return report["verification"]
    return None


def _event(parent: int, result: Result, *, details: bool) -> dict[str, Any]:
    final, report = _report(result)
    args = {
        "parent": parent,
        "child": result.child,
        "worker": result.worker,
        "result_id": result.id,
    }
    actions: list[dict[str, Any]] = [
        {"command": "delegate", "arguments": {**args, "resume": True}}
    ]
    if report.get("pr") is not None and result.state == "done":
        review = {
            "command": "review-request",
            "arguments": {"parent": parent, "prs": [report["pr"]]},
        }
        if report.get("verification") and all(row["status"] == "passed" for row in report["verification"]):
            actions = [review]
        else:
            actions.insert(0, review)
    elif result.state == "done":
        actions.insert(0, {"command": "reconcile", "arguments": {"parent": parent}})
    elif result.state in {"error", "runtime_failed"} or (
        result.state == "needs_parent"
        and result.reason
        and "起動結果欠落" in result.reason
    ):
        actions = [{
            "command": "worker-diagnostics",
            "arguments": {k: args[k] for k in ("parent", "child", "worker")},
        }]
    truncated = final is not None and len(final) > REPORT_PREVIEW and not details
    if truncated and final is not None:
        final = final[:REPORT_PREVIEW].rstrip()
        actions.insert(0, {
            "command": "receive-worker",
            "purpose": "対象のワーカー報告の全文を確認する。",
            "arguments": {"parent": parent, "result_id": result.id, "details": True},
        })
    return {
        "schema_version": 1,
        "status": "already_received" if result.received else "received",
        "event": {
            "kind": "worker_result",
            "id": result.id,
            "child": result.child,
            "worker": result.worker,
            "delegation_id": result.delegation_id,
            "job_id": result.job_id,
            "run_dir": str(result.directory),
            "result": result.state,
            "reason": result.reason,
            "final_report": final,
            **({"report_truncated": True} if truncated else {}),
            "pr": report.get("pr"),
            "head": report.get("head"),
            "verification": report.get("verification"),
            "verification_source": "worker_report"
            if "verification" in report
            else "unconfirmed",
            "followup": result.followup,
        },
        "next_actions": actions,
    }


def _owner(
    store: Store, key: str, identity: str, generation: int | None = None
) -> dict[str, Any]:
    row = store.read_record(key) or {}
    if (
        row.get("session") != identity
        or row.get("status") != "active"
        or (generation is not None and row.get("generation") != generation)
    ):
        raise ValueError("worker receipt requires the current parent assignment")
    return row


def _acknowledge(
    store: Store, key: str, identity: str, generation: int,
    result: Result | progression_receipt.Receipt,
) -> None:
    for index in range(command_attempt.ATTEMPTS):
        try:
            with store.locked():
                row = store.parents[key]
                if row["generation"] != generation or row["session"] != identity:
                    raise ValueError("parent assignment changed during worker receipt")
                if isinstance(result, progression_receipt.Receipt):
                    row.setdefault(progression_receipt.FIELD, {})[result.id] = True
                elif result.job_id is None:
                    worker_notifications.mark_handled(row, identity, result.id)
                else:
                    row["dispatch"]["jobs"][result.job_id]["result_received"] = True
                store.save()
            return
        except RegistryConflict:
            if index + 1 == command_attempt.ATTEMPTS:
                raise


def receive(
    store: Store,
    repo: str,
    parent: int,
    identity: str,
    emit: Callable[[dict[str, Any]], None],
    *,
    child: int | None = None,
    worker: str | None = None,
    result_id: str | None = None,
    review_run: str | None = None,
    timeout: float | None = None,
    details: bool = False,
    park: Callable[[], dict[str, Any]] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
        raise ValueError("--timeout must be finite and nonnegative")
    if result_id is not None and not re.fullmatch(r"[0-9a-f]{64}", result_id):
        raise ValueError("invalid parent event ID")
    key = f"{repo.casefold()}#{parent}"
    generation = _owner(store, key, identity)["generation"]
    if park is not None and timeout is None:
        timeout = 0
    deadline = None if timeout is None else clock() + timeout

    def ready_results(
        row: dict[str, Any],
    ) -> list[Result | progression_receipt.Receipt]:
        workers = (
            []
            if review_run is not None
            else results(
                store, row, identity, child=child, worker=worker, result_id=result_id
            )
        )
        events: list[Result | progression_receipt.Receipt] = [
            *workers,
            *progression_receipt.available(
                store,
                key,
                row,
                child=child,
                worker=worker,
                result_id=result_id,
                review_run=review_run,
            ),
        ]
        def priority(result: Result | progression_receipt.Receipt) -> tuple[int, float, str]:
            if isinstance(result, Result):
                return 1, -result.finished_at, result.id
            return (
                0 if result.event["kind"] in {"parent_wait", "blocker_objection"} else 2,
                -result.finished_at,
                result.id,
            )

        return sorted(events, key=priority)

    while True:
        row = _owner(store, key, identity, generation)
        if review_run is None and not row.get("dispatch"):
            for n, name, _ in worker_slots.workers(row["tasks"]):
                if (child is not None and n != child) or (
                    worker is not None and worker != name
                ):
                    continue
                probe_timeout = INSPECT_TIMEOUT
                if timeout == 0:
                    # A nonblocking receipt still checks already saved evidence.
                    probe_timeout = 1.0
                elif deadline is not None:
                    probe_timeout = min(INSPECT_TIMEOUT, deadline - clock())
                    if probe_timeout <= 0:
                        break
                if (
                    manual_workers.recover_followup(
                        store, key, row, n, name, timeout=probe_timeout
                    )
                    is None
                ):
                    _recover_registered(store, key, row, n, name, timeout=probe_timeout)
        if ready_results(_owner(store, key, identity, generation)):
            with store.operation(key):
                ready = ready_results(_owner(store, key, identity, generation))
                if not ready:
                    continue
                result = ready[0]
                # Serialize which receiver may output this result. A pipe
                # failure leaves it unreceived and hence safe to read again.
                emit(
                    result.payload()
                    if isinstance(result, progression_receipt.Receipt)
                    else _event(parent, result, details=details)
                )
                if result.received:
                    return 0
                _acknowledge(store, key, identity, generation, result)
            if isinstance(result, Result) and result.job_id is None:
                worker_notifications.project_display(
                    os.environ, store, repo, parent, identity, generation
                )
            return 0
        if result_id is not None:
            raise ValueError(
                "parent event or worker result is unavailable in this parent assignment"
            )
        remaining = None if deadline is None else deadline - clock()
        if remaining is not None and remaining <= 0:
            if park is not None:
                emit(
                    {
                        "schema_version": 1,
                        "status": "parked",
                        "event": None,
                        "workflow_report": park(),
                        "next_actions": [{"command": "receive-worker"}],
                    }
                )
                return 0
            emit(
                {
                    "schema_version": 1,
                    "status": "timeout",
                    "event": None,
                    "error": "receipt_timeout",
                    "reason": (
                        "指定した受領条件で結果を待って時間切れになった。"
                        if any(value is not None for value in (child, worker, review_run))
                        else "この担当のワーカー結果・親待ち・異議・完了を待って時間切れになった。"
                    ),
                    "applied": "none",
                    "repair": (
                        "進行中の指摘対応表（blockers_resolved）とPR取り下げ（pr_withdrawn）は、"
                        "receive-worker --run-id RUN --timeout 0 で対象の進行IDを指定して受領する。"
                        if review_run is None
                        else "この進行の受領待ちを続けるか、merge-status --run-id RUN で状態を確認する。"
                    ),
                    "next_actions": [
                        {"command": "receive-worker", "repeat_request": True}
                    ],
                }
            )
            return 124
        sleep(1 if remaining is None else min(1, remaining))
