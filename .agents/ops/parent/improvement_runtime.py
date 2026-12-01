"""Serialize the final spawn with decisions; reuse existing runner stop proof."""

from __future__ import annotations

import os
import signal
import subprocess
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from decision_logs.capture import CaptureInputError, runtime_environment
from dispatcher.runtime import Runtime, alive, process_identity
from issues.improvement import human_state
from runtime.context import ChildCommand

from parent import worker_followup, worker_slots

from .execution import authorization
from .improvements import get, lock_key, require
from .repair_admission import require_repair_labels
from .session import ParentSession

if TYPE_CHECKING:
    from .github import GitHub
    from .state import Store

REPAIR_LAUNCHER_OVERHEAD = 10
REPAIR_TERMINATE_GRACE = 8
REPAIR_KILL_GRACE = 2


@dataclass(frozen=True)
class ManualExecution:
    completed: subprocess.CompletedProcess[bytes]
    spawned: bool
    reused: bool = False
    repair_claim: str | None = None


def _stop_repair_launcher(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.terminate()
    try:
        process.communicate(timeout=REPAIR_TERMINATE_GRACE)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.wait(timeout=REPAIR_KILL_GRACE)
        finally:
            for pipe in (process.stdin, process.stdout, process.stderr):
                if pipe is not None:
                    pipe.close()


def execute_manual(
    gh: GitHub,
    store: Store,
    parent: int,
    identity: str,
    child: int,
    launch: ChildCommand,
    instruction: str,
    delegation: str,
    *,
    generation: int,
    worker: str = "primary",
    reserved_run: dict[str, Any],
    reserved_turn: dict[str, Any],
    apply_reservation: Callable[[], None],
    commit_reservation: Callable[[bool], None],
) -> ManualExecution:
    from .manual_workers import (
        MANUAL_REPAIR_TIMEOUT,
        RunnerEnvironmentUnavailable,
        WorkerCapacityUnavailable,
        current_task,
        latest_run,
        require_runner_environment,
        worker_runs,
    )

    command = launch.argv
    directory = Path(command[command.index("--run-dir") + 1])
    process: subprocess.Popen[bytes] | None = None
    repair_claim = None
    wait_limit = (
        MANUAL_REPAIR_TIMEOUT + REPAIR_LAUNCHER_OVERHEAD
        if "--repair-id" in command
        else None
    )
    try:
        with (
            store.operation(lock_key(gh.repo)),
            store.operation(f"{gh.repo.casefold()}#{parent}"),
            store.locked(),
        ):
            apply_reservation()
            try:
                session = ParentSession(gh, store, parent, identity, worker=worker)
                task = current_task(session, child)
                attempt = None
                if "--repair-id" in command:
                    repair_id = command[command.index("--repair-id") + 1]
                    attempt = task["repair_attempts"][repair_id]
                    if (
                        attempt["command"] != command
                        or attempt["instruction"] != instruction
                    ):
                        raise ValueError("repair launch differs from its reservation")
                    if attempt["launch_state"] != "reserved":
                        return ManualExecution(
                            subprocess.CompletedProcess(command, 0, b"", b""),
                            False,
                            True,
                        )
                require(session, fresh=True)
                current = authorization(session)
                require(session, child, fresh=True)
                if (
                    task["delegation_id"] != delegation
                    or session.row["generation"] != generation
                    or worker_runs(task)[-1] != reserved_run
                    or task["preflight"]["turns"][-1] != reserved_turn
                    or task["worktree"] != command[command.index("--cwd") + 1]
                    or task["branch"] != command[command.index("--branch") + 1]
                    or task.get("model") != reserved_run["model"]
                    or latest_run(session, task) != directory
                    or task.get("worker_ended")
                    or task.get("stopped")
                    or session.row["tasks"][str(child)].get("stopped")
                    or task.get("authorization") != current
                ):
                    raise ValueError(
                        "manual reservation/authority changed before runtime admission"
                    )
                followup = worker_followup.current(task)
                if followup and followup["run_dir"] == str(directory):
                    if followup["state"] != "running":
                        raise ValueError(
                            "worker follow-up no longer authorizes this launch"
                        )
                    wait = followup["wait"]
                    if followup["monitor_started"] and wait and wait["kind"] == "ci":
                        from .policy import object_value
                        from .worker_wait_sources import require_ci_target

                        with session.gh.fresh_reads():
                            pr = session.gh.get(f"repos/{gh.repo}/pulls/{wait['pr']}")
                        require_ci_target(
                            object_value(pr), gh.repo, task["branch"], wait
                        )
                        require_repair_labels(session, child, wait["pr"])
            except Exception:
                # Keep the rejection receipt for ordinary admission failures.
                # A bad environment leaves the launch draft entirely in memory.
                require_runner_environment()
                commit_reservation(False)
                raise
            require_runner_environment()
            commit_reservation(True)
            if attempt is not None:
                # Save intent before Popen. An interrupted starting claim is
                # recovered by inspection, never by resubmitting the launch.
                repair_claim = uuid.uuid4().hex
                attempt.update(
                    launch_state="starting",
                    launch_claim=repair_claim,
                    claim_process=process_identity(os.getpid()),
                )
                store.save()
                require_repair_labels(session, child, attempt["request"]["pr"])
            process = launch.popen(
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=runtime_environment(
                    directory,
                    actual_operation="continue_ai"
                    if "--resume-from" in command
                    else "start_ai",
                ),
            )
            task["manual_launcher"] = {
                "directory": str(directory),
                "process": process_identity(process.pid),
            }
            session.row.pop("improvement_stop", None)
            store.save()
        stdout, stderr = process.communicate(
            instruction.encode("utf-8"), timeout=wait_limit
        )
        return ManualExecution(
            subprocess.CompletedProcess(command, process.returncode, stdout, stderr),
            True,
            repair_claim=repair_claim,
        )
    except (CaptureInputError, RunnerEnvironmentUnavailable, WorkerCapacityUnavailable):
        raise
    except (Exception, KeyboardInterrupt) as exc:
        if process is not None:
            # A failed post-spawn persistence is not a pre-start rejection.
            if wait_limit is not None:
                _stop_repair_launcher(process)
                if isinstance(exc, subprocess.TimeoutExpired):
                    raise ValueError(
                        f"manual repair launcher exceeded {wait_limit}s; "
                        "inspect its runtime and cleanup before retrying"
                    ) from exc
            else:
                if process.poll() is None:
                    process.terminate()
                process.communicate()
            raise ValueError(
                "manual launcher started but admission persistence failed; inspect its runtime and cleanup before retrying"
            ) from exc
        if repair_claim is not None and not isinstance(exc, (OSError, ValueError)):
            # An interruption inside Popen can leave a child even though its
            # constructor never returned. Retain the durable starting claim.
            raise ValueError(
                "repair launch is unconfirmed; inspect the saved reservation and cleanup"
            ) from exc
        return ManualExecution(
            subprocess.CompletedProcess(
                command, 127 if isinstance(exc, OSError) else 2, b"", str(exc).encode()
            ),
            False,
            repair_claim=repair_claim,
        )


def reconcile_stop(
    gh: GitHub,
    store: Store,
    source_parent: int,
    identity: str,
    candidate: str,
    dispatcher_directory: Path | None = None,
) -> dict[str, Any]:
    """Replay a decision's unfinished stop without claiming the target's owner.

    The explicit human decision authorizes this targeted stop. Source completion,
    target ownership, logs and the old execution evidence are never reset.
    """
    manual: list[tuple[int, str, str, Path, dict[str, Any] | None]] = []
    with store.operation(lock_key(gh.repo)), store.locked():
        source_session = ParentSession(gh, store, source_parent, identity)
        source, observed = get(source_session, candidate)
        publication = observed["extraction"] or observed["publication"]
        if publication is None or (
            observed["extraction"] is None and publication["data"]["mode"] != "created"
        ):
            return {"state": "reference_only"}
        target = publication["data"]["issue"]
        target_key = f"{gh.repo.casefold()}#{target}"
        row = store.parents.get(target_key)
        if row is None:
            return {
                "state": "not_started"
                if human_state(observed) in {"held", "declined", "revoked"}
                else "not_requested"
            }
        pending = row.get("improvement_stop", {})
        if (
            human_state(observed) not in {"held", "declined", "revoked"}
            and pending.get("state") != "stopping"
        ):
            return {"state": "not_requested"}
        # A later approval does not erase an already committed stop request.
        decision_id = pending.get("decision_id") or observed["decisions"][-1]["id"]
        # Focus on the row being saved; unrelated parents must retain their latest data.
        store.focus(target_key)
        row["improvement_stop"] = {
            "candidate_id": source.candidate_id,
            "decision_id": decision_id,
            "state": "stopping",
        }
        managed = row.get("dispatch") is not None
        if not managed:
            from .manual_workers import run_directory, worker_runs

            for n, name, task in worker_slots.workers(row["tasks"]):
                run_entries = [
                    run
                    for run in worker_runs(task)
                    if run["delegation_id"] == task.get("delegation_id")
                ]
                if run_entries and not task.get("worker_ended"):
                    run = run_entries[-1]
                    directory = run_directory(store, run)
                    launcher = task.get("manual_launcher", {})
                    process = (
                        launcher.get("process")
                        if launcher.get("directory") == str(directory)
                        else None
                    )
                    manual.append(
                        (int(n), name, task["delegation_id"], directory, process)
                    )
        store.save()
    errors: list[str] = []
    if managed:
        from dispatcher.schedule import Schedule
        from dispatcher.supervisor import Supervisor, children_pending

        control = Supervisor(
            gh,
            store,
            Schedule(dispatcher_directory or store.directory.parent / "dispatcher"),
        )
        try:
            control.reconcile(stop=True, parent=target)
        except (ValueError, OSError):
            errors.append("managed runtime stop remains unconfirmed")
        current_row = store.read_record(target_key)
        if current_row is None:
            raise ValueError("improvement parent disappeared during stop")
        complete = not children_pending(current_row) and all(
            job["phase"] == "ended" for job in current_row["dispatch"]["jobs"].values()
        )
    else:
        from .manual_workers import RUNNER, validate_run

        complete = True
        for n, name, delegation, directory, process in manual:
            try:
                if process is not None and alive(process):
                    os.kill(process["pid"], signal.SIGTERM)
                if not (directory / "result.json").exists():
                    # Prepared/startup is not end evidence. The admission gate
                    # prevents a later spawn; replay checks runner cleanup.
                    complete = False
                    continue
                current_row = store.read_record(target_key)
                if current_row is None:
                    raise ValueError("improvement parent disappeared during stop")
                task = worker_slots.record(current_row, n, name)
                if task.get("delegation_id") != delegation:
                    raise ValueError("manual delegation changed during stop")
                validate_run(task, directory)
                runtime = Runtime(RUNNER)
                proof = runtime.inspect(directory, stop=True)
                if not runtime.ended(proof):
                    complete = False
                    continue
                with store.operation(target_key), store.locked():
                    store.focus(target_key)
                    task = worker_slots.record(store.parents[target_key], n, name)
                    current_entries = [
                        entry
                        for entry in worker_runs(task)
                        if entry["delegation_id"] == delegation
                    ]
                    if (
                        task.get("delegation_id") != delegation
                        or not current_entries
                        or run_directory(store, current_entries[-1]) != directory
                    ):
                        raise ValueError(
                            "manual delegation changed during stop confirmation"
                        )
                    task["worker_ended"] = {
                        "delegation_id": delegation,
                        "evidence": "Human improvement decision: common runner confirmed stop and cleanup.",
                    }
                    store.save()
            except (ValueError, OSError):
                complete = False
                errors.append(f"worker #{n}: stop or cleanup unconfirmed")
    state = "stopped" if complete and not errors else "stopping"
    with store.operation(target_key), store.locked():
        store.focus(target_key)
        row = store.parents[target_key]
        saved = row.get("improvement_stop", {})
        if saved.get("decision_id") == decision_id:
            row["improvement_stop"] = {**saved, "state": state}
            store.save()
    return {"state": state, "errors": errors}
