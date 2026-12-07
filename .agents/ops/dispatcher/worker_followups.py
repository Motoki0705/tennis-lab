"""Advance managed turns that delegated their wait to the dispatcher."""

from __future__ import annotations

import hashlib
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from parent import worker_followup, worker_preflight, worker_receipt, worker_slots
from parent.execution import authorization
from parent.state import RegistryConflict
from parent.worker_instruction import prepare_instruction
from parent.worker_monitor import resume_prompt, wait_observer
from worker_logs import service as worker_logs

from .runtime import load

if TYPE_CHECKING:
    from .supervisor import Supervisor


def record(job: dict[str, Any], runner: dict[str, Any]) -> bool:
    """Record the outcome of an ordinary turn after its runner was reaped."""
    if job.get("repair"):
        return True
    state, reason, wait = worker_receipt.classify(
        Path(job["directory"]) / "runtime", runner
    )
    job["finished_at"] = runner.get("finished_at") or time.time()
    job["worker_result"] = {
        "state": state,
        "reason": reason,
        "wait": wait,
        "auto_resumes": job.get("automatic_resume_count", 0),
        "observation": job.get("automatic_resume_observation"),
    }
    return state != "waiting"


def wake(dispatch: dict[str, Any]) -> None:
    if dispatch["phase"] in {"stopped", "recovery_required", "failed", "completed"}:
        return
    if dispatch.get("controller_mode") == "handoff":
        dispatch["wake_requested"] = False
        if dispatch["phase"] not in {"stopped", "recovery_required"}:
            dispatch["phase"] = "waiting"
        return
    dispatch["wake_requested"] = True
    if dispatch["phase"] == "waiting":
        dispatch.update(
            phase="resume_pending", reason="子runtimeの終了イベントを確認する"
        )


def _current(row: dict[str, Any], job: dict[str, Any]) -> bool:
    dispatch = row["dispatch"]
    return (
        job["phase"] == "ended"
        and job.get("worker_result", {}).get("state") == "waiting"
        and job["delegation_id"]
        == worker_slots.job_record(row, job).get("delegation_id")
        and not any(
            other.get("role") == "implementation"
            and other["child"] == job["child"]
            and other.get("worker_name", "primary") == job.get("worker_name", "primary")
            and other["sequence"] > job["sequence"]
            for other in dispatch["jobs"].values()
        )
    )


def _advance(
    control: Supervisor,
    key: str,
    job_id: str,
    observed: dict[str, Any] | None,
    error: str | None,
) -> bool:
    from .supervisor import children_pending, occupies

    store = control.store
    with store.operation(key), store.locked(), control.gh.fresh_reads():
        row = store.parents[key]
        dispatch = row["dispatch"]
        job = dispatch["jobs"][job_id]
        if not _current(row, job):
            return True
        if not control.schedule.read()["enabled"] or dispatch["phase"] in {
            "stopped",
            "recovery_required",
        }:
            return False
        task = worker_slots.job_record(row, job)
        result = job["worker_result"]
        event_key = worker_followup.event_key(result["wait"])
        source = job["child"], job.get("worker_name", "primary")
        consumed = job.get("consumed_worker_events", [])
        if task.get("stopped") or row["tasks"][str(job["child"])].get("stopped"):
            error = "worker_stopped"
        elif job["authorization"] != dispatch["authorization"]:
            error = "worker_authority_changed"
        elif event_key in consumed:
            error = "event_already_consumed"
        elif result["auto_resumes"] >= worker_followup.RESUME_LIMIT:
            error = "automatic_resume_limit"
        if error:
            result.update(state="needs_parent", reason=error, observation=observed)
            wake(dispatch)
            store.save()
            return True
        if observed is None:
            return False
        if len(children_pending(row)) >= dispatch["child_limit"]:
            return False
        if (
            not occupies(row)
            and sum(
                occupies(other) for name, other in store.parents.items() if name != key
            )
            >= control.schedule.read()["config"]["max_parents"]
        ):
            return False
        control._authorized(key, row)
        session = control._session(key, row, source[1])
        if authorization(session) != job["authorization"]:
            raise ValueError("worker execution basis changed after beginning the wait")
        if any(
            not d["invalidated"] and d["delivered_turn_id"] is None
            for d in worker_preflight.state(task)["decisions"]
        ):
            raise ValueError("automatic resume cannot deliver a saved parent answer")
        resume_from = control.resume_source(row, job)
        if resume_from is None:
            raise ValueError("saved worker wait has no resumable runtime")
        previous = load(Path(resume_from) / "result.json")
        child = source[0]
        phase, instruction = worker_preflight.prepare_turn(
            session,
            child,
            resume_prompt(result["wait"], observed),
            resume=True,
            previous_record=previous,
            planning=job["preflight"]["phase"] == "planning",
        )
        _, items = session.work_items()
        issue_body = items[child].body
        prepared = prepare_instruction(
            session.parent,
            child,
            Path(task["worktree"]),
            task["branch"],
            issue_body,
            instruction,
            phase["turns"][-1]["snapshot"],
            worker=source[1],
        )
        with session.gh.io_scope():
            worker_preflight.commit_turn(task, phase)
        worker_logs.capture(session, child, issue_body, prepared)
        task["preflight"]["turns"][-1]["prompt_sha256"] = hashlib.sha256(
            prepared.text.encode()
        ).hexdigest()
        model = previous["contract"]["settings"]["overrides"].get("model")
        successor = control._job(
            key,
            row,
            child=child,
            worker=source[1],
            delegation_id=job["delegation_id"],
            prompt=prepared.text,
            model=model,
            resume_from=resume_from,
        )
        task.pop("worker_ended", None)
        successor.update(
            automatic_resume_count=result["auto_resumes"] + 1,
            automatic_resume_observation=observed,
            consumed_worker_events=[*consumed, event_key],
        )
        result.update(state="continued", observation=observed)
        store.save()
        return True


def _fail(control: Supervisor, key: str, job_id: str, reason: str) -> None:
    with control.store.operation(key), control.store.locked():
        row = control.store.parents[key]
        job = row["dispatch"]["jobs"].get(job_id)
        if job and _current(row, job):
            job["worker_result"].update(state="needs_parent", reason=reason)
            wake(row["dispatch"])
            control.store.save()


def observe(
    control: Supervisor,
    keys: list[str],
    observers: dict[str, Callable[[], dict[str, Any] | None]],
) -> None:
    if not control.schedule.read()["enabled"]:
        return
    with control.store.snapshot():
        targets = []
        for key in keys:
            row = control.store.parents[key]
            dispatch = row.get("dispatch")
            if dispatch and dispatch["phase"] not in {"stopped", "recovery_required"}:
                targets.extend(
                    (key, job, worker_slots.job_record(row, job))
                    for job in dispatch["jobs"].values()
                    if job["role"] == "implementation" and _current(row, job)
                )
    for key, job, task in targets:
        identifier = job["id"]
        error = None
        result = None
        try:
            poll = observers.get(identifier)
            if poll is None:
                poll = wait_observer(control.store, task, job["worker_result"]["wait"])
                observers[identifier] = poll
            result = poll()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            error = str(exc)
        try:
            if _advance(control, key, identifier, result, error):
                observers.pop(identifier, None)
        except RegistryConflict:
            continue  # The next supervisor cycle checks the saved wait again.
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            _fail(control, key, identifier, f"automatic_resume_refused: {exc}")
            observers.pop(identifier, None)
