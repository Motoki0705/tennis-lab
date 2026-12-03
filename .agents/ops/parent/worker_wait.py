"""Wait for a pinned worker run or manual follow-up."""

from __future__ import annotations

import math
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dispatcher.runtime import INSPECT_TIMEOUT, Runtime, alive
from worker_status.records import json_record

from . import (
    manual_workers,
    notification_owners,
    worker_followup,
    worker_notifications,
    worker_slots,
)
from .state import Store

RECOVERY = ".agents/skills/parent-session/references/recovery.md"
LIVE_KEYS = ("runner_alive", "agent_alive", "agent_group_alive")


@dataclass
class Target:
    task: dict[str, Any]
    directory: Path | None
    job: dict[str, Any] | None = None
    worker: str = "primary"
    parent_binding: tuple[Any, ...] | None = None
    first_run: Path | None = None
    followup: dict[str, Any] | None = None
    parent_row: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def delegation(self) -> tuple[Any, ...] | None:
        if not self.task:
            return None
        return (
            self.task["delegation_id"],
            self.task["worktree"],
            self.task["branch"],
        )

    @property
    def binding(self) -> tuple[Any, ...]:
        followup = self.followup
        return (
            self.delegation,
            self.task.get("model"),
            self.first_run,
            followup["id"] if followup else self.directory,
            self.job["id"] if self.job else None,
        )

    @property
    def worker_ended_recorded(self) -> bool:
        ended = self.task.get("worker_ended", {})
        return bool(
            self.directory is not None
            and isinstance(ended, dict)
            and ended.get("delegation_id") == self.task["delegation_id"]
        )


def target(
    store: Store, key: str, child: int, worker: str | None, after_run: str | None
) -> Target:
    # Atomic registry files are sufficient for observation. No operation,
    # registry or session locks, network calls, or state writes are needed.
    row = store.read_record(key, casefold=True)
    if row is None:
        raise ValueError("manual worker parent is missing or ambiguous")
    name = worker_slots.select(row, child, worker, creating=after_run == "none")
    if row.get("dispatch"):
        if after_run is not None:
            raise ValueError("--after-run requires a manual worker")
        from .development import worker_jobs

        task = worker_slots.record(row, child, name)
        jobs = worker_jobs(row["dispatch"], child, name)
        if not jobs or jobs[-1]["delegation_id"] != task.get("delegation_id"):
            raise ValueError("no job for the current worker delegation")
        return Target(task, Path(jobs[-1]["directory"]) / "runtime", jobs[-1])
    parent_binding = notification_owners.assignment(row)
    if after_run == "none" and not worker_slots.record(row, child, name).get(
        "delegated"
    ):
        return Target(
            {}, None, worker=name, parent_binding=parent_binding, parent_row=row
        )
    task = manual_workers.reserved_task(row, child, name)
    directories = manual_workers.run_directories(store, task)
    if after_run is None:
        if not directories:
            raise ValueError("no recorded run for the current manual worker delegation")
        directory = directories[-1]
        return Target(
            task,
            directory,
            worker=name,
            parent_binding=parent_binding,
            followup=worker_followup.for_run(task, [directory], 0),
            parent_row=row,
        )

    index = 0
    if after_run != "none":
        matches = [i for i, path in enumerate(directories) if str(path) == after_run]
        if len(matches) != 1:
            raise ValueError(
                "--after-run must identify a recorded run of the current delegation"
            )
        index = matches[0] + 1
    first = directories[index] if index < len(directories) else None
    followup = (
        worker_followup.for_run(task, directories, index) if first is not None else None
    )
    return Target(
        task,
        Path(followup["run_dir"]) if followup else first,
        worker=name,
        parent_binding=parent_binding,
        first_run=first,
        followup=followup,
        parent_row=row,
    )


def anchor_state(task: dict[str, Any], directory: Path) -> str:
    try:
        record, _ = json_record(directory / "result.json")
        manual_workers.validate_result(record)
        manual_workers.model_settings(task, record)
        if record.get("run_dir", str(directory)) != str(directory):
            return "unknown"
        return (
            "termination_recorded"
            if record["result"] != "running"
            else "running_recorded"
        )
    except (ValueError, OSError, KeyError, TypeError, OverflowError):
        return "unknown"


def repair_starting(
    task: dict[str, Any], directory: Path, attempt: dict[str, Any]
) -> bool:
    if attempt["launch_state"] == "reserved":
        return True
    if attempt["launch_state"] != "starting":
        return False
    launcher = task.get("manual_launcher", {})
    if launcher.get("directory") == str(directory):
        if type(launcher.get("exit_code")) is int:
            return False
        if alive(launcher.get("process")):
            return True
    return alive(attempt.get("claim_process"))


def wait_worker(
    store: Store,
    key: str,
    child: int,
    *,
    worker: str | None = None,
    timeout: float | None = None,
    after_run: str | None = None,
    recipient: str | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[int, dict[str, Any]]:
    if timeout is not None and (
        type(timeout) not in {int, float} or not math.isfinite(timeout) or timeout <= 0
    ):
        raise ValueError("--timeout must be a finite positive number of seconds")
    if after_run is not None and after_run != "none":
        anchor = Path(after_run)
        if not anchor.is_absolute():
            raise ValueError("--after-run requires an absolute run directory or none")
        after_run = str(anchor.resolve())
    deadline = None if timeout is None else clock() + timeout
    pinned = target(store, key, child, worker, after_run)
    runtime = Runtime(
        Path(pinned.job["runner"]) if pinned.job else manual_workers.RUNNER
    )
    run_id = None
    proof: dict[str, Any] | None = None
    current = pinned
    registration: dict[str, Any] | None = None
    anchor_status = None

    def pause(remaining: float | None) -> None:
        sleep(1.0 if remaining is None else min(1.0, remaining))

    def read_bound() -> Target:
        observed = target(
            store,
            key,
            child,
            pinned.worker if after_run is not None else worker,
            after_run,
        )
        if (
            observed.parent_binding != pinned.parent_binding
            or pinned.delegation is not None
            and observed.delegation != pinned.delegation
            or pinned.directory is not None
            and observed.binding != pinned.binding
        ):
            raise ValueError("manual worker delegation/latest run changed during wait")
        return observed

    def response(state: str, error: str | None = None) -> dict[str, Any]:
        record = proof["record"] if proof is not None else {}
        directory = pinned.directory
        final = directory / "final.md" if directory is not None else None
        value = {
            "child": child,
            "delegation_id": pinned.task.get("delegation_id"),
            "run_id": run_id,
            "run_dir": str(directory) if directory is not None else None,
            "wait_state": state,
            "runner_summary": (
                {
                    **{k: record[k] for k in manual_workers.SUMMARY_KEYS},
                    **{k: proof["summary"][k] for k in LIVE_KEYS},
                }
                if proof is not None
                else None
            ),
            "final_file": str(final) if final is not None and final.is_file() else None,
            "termination_recorded": record.get("result") in {"completed", "failed"},
            "cleanup_complete": record.get("cleanup_complete"),
            "worker_ended_recorded": current.worker_ended_recorded,
        }
        if error is not None:
            value.update(error=error, recovery=RECOVERY)
        if current.followup:
            value["followup"] = worker_followup.public_view(current.followup)
        if registration is not None:
            value["wait_target"] = registration
        identifier = worker_notifications.for_run(
            current.parent_row,
            recipient,
            child,
            current.worker,
            current.followup,
            directory,
        )
        if identifier is not None:
            value.update(
                worker_result_id=identifier,
                worker_result_generation=current.parent_row["generation"],
            )
        value.update(
            worker_notifications.response_fields(current.parent_row, recipient)
        )
        return value

    def report_registration(directory: Path | None, result_exists: bool) -> None:
        nonlocal registration, anchor_status
        if after_run is None:
            return
        detail: dict[str, Any] = {"after_run": after_run}
        if after_run != "none":
            if anchor_status != "termination_recorded":
                anchor_status = anchor_state(current.task, Path(after_run))
            detail["anchor_state"] = anchor_status
        if directory is None:
            followup = worker_followup.current(current.task)
            if (
                followup is not None
                and followup["state"] == "resuming"
                and followup["run_dir"] == after_run
                and worker_followup.same_owner(current.parent_row, followup)
            ):
                detail["state"] = "successor_resuming"
            else:
                detail["state"] = "successor_unregistered"
                if after_run != "none":
                    detail["hint"] = "Omit --after-run to wait for the current run."
        else:
            detail.update(
                state="successor_registered" if result_exists else "successor_reserved",
                run_dir=str(directory),
            )
        if detail != registration:
            registration = detail
            if progress is not None:
                progress(detail)

    while True:
        current = read_bound()
        if (
            current.directory != pinned.directory
            or current.delegation != pinned.delegation
        ):
            pinned, run_id, proof = current, None, None
        directory = pinned.directory
        result_exists = directory is not None and (directory / "result.json").exists()
        report_registration(directory, result_exists)
        remaining = None if deadline is None else deadline - clock()
        if remaining is not None and remaining <= 0:
            return 124, response("timeout", "wait_timeout")
        if directory is None:
            pause(remaining)
            continue
        if not result_exists:
            followup = current.followup
            repair = (
                manual_workers.repair_for_run(current.task, directory)
                if current.job is None and followup is None
                else None
            )
            if followup or repair:
                starting = (
                    followup["state"] == "running" and worker_followup.live(followup)
                    if followup is not None
                    else repair_starting(current.task, directory, repair)
                    if repair is not None
                    else False
                )
                if not starting:
                    if read_bound() != current or (directory / "result.json").exists():
                        continue
                    return 2, response(
                        "liveness_unknown",
                        "followup_runtime_unconfirmed"
                        if followup
                        else "repair_runtime_unconfirmed",
                    )
                pause(remaining)
                continue
        # While the CLI monitors a job, the recovered runtime cannot change.
        # Inspect again only if the current turn is still live or a resume
        # created a new run directory.
        if proof is None or not runtime.ended(proof):
            try:
                settings = (
                    None
                    if pinned.job
                    else manual_workers.validate_run(pinned.task, directory)
                )
                remaining = None if deadline is None else deadline - clock()
                if remaining is not None and remaining <= 0:
                    return 124, response("timeout", "wait_timeout")
                observed = runtime.inspect(
                    directory,
                    timeout=INSPECT_TIMEOUT
                    if remaining is None
                    else min(remaining, INSPECT_TIMEOUT),
                )
                record = observed["record"]
                manual_workers.validate_result(record)
                if pinned.job:
                    from dispatcher.supervisor import Supervisor

                    Supervisor._check_contract(pinned.job, record)
                elif manual_workers.model_settings(pinned.task, record) != settings:
                    raise ValueError("runner settings changed during observation")
                if run_id is not None and record["run_id"] != run_id:
                    raise ValueError("runner run ID changed during wait")
            except subprocess.TimeoutExpired:
                if remaining is not None and remaining <= INSPECT_TIMEOUT:
                    return 124, response("timeout", "wait_timeout")
                proof = None
                return 2, response("liveness_unknown", "runner_status_timed_out")
            except (OSError, ValueError, KeyError, TypeError, OverflowError):
                proof = None
                return 2, response(
                    "liveness_unknown", "runner_records_unavailable_or_invalid"
                )
            proof, run_id = observed, record["run_id"]
        current = read_bound()
        if current.directory != directory:
            continue
        if runtime.ended(proof):
            followup = current.followup
            if not followup or followup["state"] not in worker_followup.ACTIVE:
                if followup and followup["state"] == "error":
                    return 2, response("followup_error", followup["reason"])
                return 0, response("ended")
            if not worker_followup.live(followup):
                # The controller writes its terminal state before exiting.
                # A negative liveness result may therefore race its final save.
                if read_bound().followup != followup:
                    continue
                if (
                    recipient is not None
                    and current.parent_row.get("session") == recipient
                ):
                    recovered = manual_workers.recover_followup(
                        store,
                        key,
                        current.parent_row,
                        child,
                        current.worker,
                        proof=proof,
                    )
                    if recovered is not None:
                        if recovered.followup["reason"] == "capacity_blocked":
                            current.followup = recovered.followup
                            return 2, response("launch_rejected", "capacity_blocked")
                        continue
                return 2, response(
                    "liveness_unknown", "followup_controller_unconfirmed"
                )
        elif not proof["summary"]["runner_alive"]:
            state = (
                "cleanup_unconfirmed"
                if proof["record"]["result"] in {"completed", "failed"}
                else "liveness_unknown"
            )
            return 2, response(state, "runner_termination_or_cleanup_unconfirmed")
        remaining = None if deadline is None else deadline - clock()
        if remaining is not None and remaining <= 0:
            return 124, response("timeout", "wait_timeout")
        pause(remaining)
