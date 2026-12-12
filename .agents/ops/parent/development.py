"""Explicit development actions connecting parent claims to managed workers."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import os
import signal
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from dispatcher.runtime import Runtime, alive, gate, load
from dispatcher.schedule import Schedule
from dispatcher.state import DispatchStore, require_client
from dispatcher.supervisor import (
    Supervisor,
    check_handoff_capacity,
    check_observation,
    children_pending,
    current_job,
    job_snapshot,
    managed,
    observation_intent,
    resume_job,
    unstarted,
)
from issues import Issue, task_status
from lib.agent_settings import implementation_model
from worker_logs import service as worker_logs

from . import work_targets, worker_preflight, worker_result, worker_slots
from .adopted_tasks import check_task_adoptions
from .execution import (
    authorization,
    task_errors,
)
from .github import GitHub
from .policy import (
    closing_issues,
    digest,
    nonempty,
    object_value,
    raw_section,
    replace_section,
)
from .session import ParentSession
from .state import RegistryConflict, Store
from .worker_instruction import prepare_instruction


def workflow_store(directory: Path, dispatcher_directory: Path | None) -> DispatchStore:
    return DispatchStore(
        directory, Schedule(dispatcher_directory or directory.parent / "dispatcher")
    )


def controller(session: ParentSession, directory: Path | None) -> Supervisor:
    schedule = Schedule(directory or session.store.directory.parent / "dispatcher")
    config = schedule.read()["config"]
    if config["repo"].casefold() != session.gh.repo.casefold():
        raise ValueError("dispatcher repository differs from the parent")
    return Supervisor(session.gh, session.store, schedule)


def rebind_controller(
    session: ParentSession, evidence: str = "現在の担当親が保存済みworkerの操作を要求。"
) -> None:
    """Move control, preserving jobs and their original runtime/evidence bindings.

    Only the current owner can call this, and current_basis still rejects an
    explicit revocation. No job is marked ended or restarted here.
    """
    row = session.owner()
    dispatch = managed(row)
    if dispatch is None:
        return
    fresh = authorization(session)
    takeover = (
        dispatch["session"] != row["session"]
        or dispatch["jobs"][dispatch["active_job"]]["phase"] == "ended"
    )
    if not takeover and dispatch["authorization"] == fresh:
        return
    transfer_controller(row, fresh, evidence, takeover=takeover)
    session.store.save()


def transfer_controller(
    row: dict[str, Any], fresh: dict[str, Any] | None, evidence: str, *, takeover: bool
) -> None:
    """Apply ownership/control changes together; no network or storage side effects."""
    dispatch = managed(row)
    if dispatch is None:
        return
    dispatch.setdefault("context_rebindings", []).append(
        {
            "previous_authorization": copy.deepcopy(dispatch["authorization"]),
            "authorization": fresh,
            "evidence": evidence,
        }
    )
    dispatch["session"] = row["session"]
    if fresh is not None:
        dispatch["authorization"] = fresh
    if takeover:
        dispatch.update(controller_mode="handoff", wake_requested=False)
        if dispatch["phase"] not in {"stopped", "recovery_required"}:
            dispatch["phase"] = "waiting"


def _require_parent_runtime(dispatch: dict[str, Any], env: dict[str, str]) -> None:
    job = dispatch["jobs"][dispatch["active_job"]]
    if (
        env.get("AGENT_RUNTIME_RUN_DIR") != str(Path(job["directory"]) / "runtime")
        or env.get("AGENT_RUNTIME_TASK_ID") != job["task_id"]
    ):
        raise ValueError("worker action belongs to another parent runtime")


def require_receipt_owner(session: ParentSession, env: dict[str, str]) -> None:
    dispatch = managed(session.owner())
    if dispatch and dispatch.get("controller_mode") != "handoff":
        _require_parent_runtime(dispatch, env)


def accepted(session: ParentSession, env: dict[str, str]) -> dict[str, Any]:
    rebind_controller(session)
    dispatch: dict[str, Any] | None = managed(session.owner())
    if dispatch and dispatch.get("controller_mode") == "handoff":
        if dispatch["phase"] not in {"running", "waiting"}:
            raise ValueError("handed-off dispatcher is stopped or requires recovery")
        return dispatch
    if not dispatch or dispatch["phase"] != "running":
        raise ValueError("accept the running dispatcher parent before worker actions")
    _require_parent_runtime(dispatch, env)
    return dispatch


def worker_jobs(
    dispatch: dict[str, Any], child: int, worker: str = "primary"
) -> list[dict[str, Any]]:
    return sorted(
        (
            j
            for j in dispatch["jobs"].values()
            if j["child"] == child and j.get("worker_name", "primary") == worker
        ),
        key=lambda j: j["sequence"],
    )


def check_dependencies(session: ParentSession, dispatch: dict[str, Any]) -> None:
    for n in dispatch["candidate"]["dependencies"]:
        raw = session.gh.issue(n)
        if raw["state"] != "closed" or raw.get("state_reason") != "completed":
            raise ValueError(f"candidate dependency #{n} is no longer completed")


def ended(job: dict[str, Any]) -> dict[str, Any] | None:
    directory = Path(job["directory"])
    if job.get("cancelled_before_start"):
        with gate(directory / "lifetime.lock") as fd:
            if job["phase"] != "ended" or fd is None or not unstarted(job):
                raise ValueError(
                    "cancelled reservation has unconfirmed launch evidence"
                )
        return None
    evidence = Runtime(Path(job["runner"])).inspect(directory / "runtime")
    with gate(directory / "lifetime.lock") as fd:
        if (
            job["phase"] != "ended"
            or fd is None
            or alive(job["worker"])
            or not Runtime(Path(job["runner"])).ended(evidence)
        ):
            raise ValueError(
                "worker termination must be reconciled before continuation/completion"
            )
    return cast(dict[str, Any], evidence["record"])


def start_worker(
    session: ParentSession,
    directory: Path | None,
    env: dict[str, str],
    *,
    child: int,
    prompt: str | None,
    model: str | None,
    branch: str | None = None,
    worktree: Path | None = None,
    base_ref: str | None = None,
    continuation: str | None = None,
    additional: str | None = None,
    planning: bool = False,
    handoff_from_astra: str | None = None,
    handoff_evidence: str | None = None,
    expected_generation: int | None = None,
    prepare_decision: Callable[[ParentSession], None] | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Reserve via parent.delegate, then use the dispatcher start-child contract.

    The caller must hold neither a registry nor a parent operation lock. Reconcile
    may publish logs; only the reservation below owns the operation lock. A
    failure between the two claims intentionally leaves the delegation intact.
    """
    require_client(session.gh, session.store)
    if base_ref is not None:
        if continuation or handoff_from_astra or (branch is None) != (worktree is None):
            raise ValueError(
                "--from cannot be combined with an existing branch, worktree or handoff"
            )
        from .snapshot import worker_location

        if branch is None:
            branch, worktree = worker_location(session.parent, child, session.worker)
    if continuation is None:
        implementation_model(model)
        if additional is not None:
            raise ValueError(
                "additional instructions require an undelivered planning decision"
            )
    with session.store.locked():
        session.agreed()
        control = controller(session, directory)
    control.reconcile(parent=session.parent)
    with session.store.operation(session.key):
        announcements: list[Callable[[], None]] = []
        previous_jobs = []
        checkpoint = None
        if continuation is not None:
            with session.store.locked():
                dispatch = accepted(session, env)
                previous_jobs = [
                    observation_intent(session.store, session.row, job, "continue")
                    for job in worker_jobs(dispatch, child, session.worker)
                ]
                checkpoint = session.store.checkpoint()
            for previous in previous_jobs:
                ended(previous["job"])
        with session.store.locked():
            if checkpoint is not None:
                session.store.revalidate(checkpoint)
            for previous in previous_jobs:
                current_job(session.store, session.key, previous)
            dispatch = accepted(session, env)
            session.agreed()
            if (
                expected_generation is not None
                and session.row["generation"] != expected_generation
            ):
                raise ValueError("parent assignment changed before worker launch")
            if request_id is not None:
                for job in worker_jobs(dispatch, child, session.worker):
                    if job.get("launch_request_id") == request_id:
                        return {
                            "child": child,
                            "delegation_id": job["delegation_id"],
                            "job_id": job["id"],
                            "result": "reserved",
                        }
                pending = session.worker_task(child).get("pending_worker_launch")
                if pending:
                    if pending["id"] == request_id:
                        raise RegistryConflict(
                            "this request already prepared the worker turn"
                        )
                    raise ValueError(
                        "another launch already owns the prepared worker turn"
                    )
            if prepare_decision is not None:
                prepare_decision(session)
            control = controller(session, directory)
            if authorization(session) != dispatch["authorization"]:
                raise ValueError("dispatcher execution basis changed")
            check_dependencies(session, dispatch)
            check_handoff_capacity(session.store.parents, control.schedule, session.key)
            jobs = worker_jobs(dispatch, child, session.worker)
            previous_record = None
            prepared = None
            if continuation is not None:
                worker_preflight.observe(session, child, persist=True)
            if continuation is not None:
                nonempty(continuation, "continuation evidence")
                if not jobs:
                    raise ValueError(
                        "no existing worker session; never create a replacement"
                    )
                source = control.resume_source(session.row, jobs[-1])
                if source is None:
                    if any(not job.get("cancelled_before_start") for job in jobs):
                        raise ValueError(
                            "cancelled reservation lost its saved resume source"
                        )
                    if any(
                        child in closing_issues(p.get("body") or "", session.gh.repo)
                        for p in session.gh.pulls()
                    ):
                        raise ValueError(
                            "existing PR has no implementation session to resume"
                        )
                    implementation_model(
                        model, previous=implementation_model(jobs[-1]["model"])
                    )
                    model = jobs[-1]["model"]
                else:
                    record = load(Path(source) / "result.json")
                    previous_record = record
                    settings = record["contract"]["settings"]
                    implementation_model(
                        model,
                        previous=nonempty(
                            settings["selected"]["model"], "saved worker model"
                        ),
                    )
                    # A same-value request must retain the original override provenance.
                    model = settings["overrides"].get("model")
                task = session.worker_task(child)
                branch, worktree = task["branch"], Path(task["worktree"])
                # Admission precedes a new delegation/job reservation.
                prepared, prompt = worker_preflight.prepare_turn(
                    session,
                    child,
                    prompt,
                    resume=True,
                    additional=additional,
                    previous_record=previous_record,
                    planning=planning,
                )
            elif jobs and handoff_from_astra is None:
                raise ValueError(
                    "existing worker: receive the result and use delegate --resume"
                )
            if branch is None or worktree is None:
                raise ValueError("a dedicated branch and worktree are required")
            saved_task = session.worker_task(child)
            if (
                not jobs
                and saved_task.get("delegated")
                and not saved_task.get("worker_ended")
                and saved_task.get("branch") == branch
                and saved_task.get("worktree") == str(worktree.resolve())
                and saved_task.get("authorization") == dispatch["authorization"]
                and handoff_from_astra is None
            ):
                delegation = saved_task["delegation_id"]
            else:
                if len(children_pending(session.row)) >= dispatch["child_limit"]:
                    raise ValueError("implementation slots are occupied")
                session.delegate(
                    child,
                    "codex",
                    branch,
                    worktree,
                    None,
                    continuation or handoff_evidence,
                    handoff_from_astra=handoff_from_astra,
                    continue_existing=continuation is not None,
                    base_ref=base_ref,
                    deferred=announcements if continuation is not None else None,
                )
                delegation = session.worker_task(child)["delegation_id"]
            parent, items = session.work_items()
            check_task_adoptions(session.gh, parent.body)
            check_task_adoptions(session.gh, items[child].body)
            check_dependencies(session, dispatch)
            if authorization(session) != dispatch["authorization"]:
                raise ValueError("execution basis changed after delegation")
            task = session.worker_task(child)
            if prepared is None:
                prepared, prompt = worker_preflight.prepare_turn(
                    session,
                    child,
                    prompt,
                    resume=False,
                    planning=planning,
                    additional=additional,
                )
            # The instruction reads only the reserved turn's snapshot, which
            # committing leaves unchanged. Building it first refuses an
            # oversized instruction before the turn is saved.
            prepared_instruction = prepare_instruction(
                session.parent,
                child,
                worktree,
                branch,
                items[child].body,
                prompt,
                copy.deepcopy(prepared["turns"][-1]["snapshot"]),
                worker=session.worker,
            )
            with session.gh.io_scope():
                worker_preflight.commit_turn(task, prepared)
            text = prepared_instruction.text
            worker_logs.capture(session, child, items[child].body, prepared_instruction)
            task["preflight"]["turns"][-1]["prompt_sha256"] = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()
            if request_id is not None:
                task["pending_worker_launch"] = {
                    "id": request_id,
                    "prompt": text,
                    "model": model,
                }
            # A continuation retry must see either the previous ended delegation
            # or the new delegation together with its frozen turn and launch request.
            session.store.save()
            for announce in announcements:
                announce()
        job_id = control.start_child(
            session.parent,
            child,
            delegation,
            text,
            env,
            model,
            worker=session.worker,
            request_id=request_id,
        )
        return {
            "child": child,
            "delegation_id": delegation,
            "job_id": job_id,
            "result": "reserved",
        }


def _inspection_target(
    session: ParentSession, child: int
) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
    """Read one snapshot's owner/job/delegation and runtime identity without writes."""
    row = session.owner()
    dispatch = managed(row)
    if not dispatch:
        raise ValueError("worker inspection requires a managed parent")
    jobs = worker_jobs(dispatch, child, session.worker)
    if not jobs:
        raise ValueError("no managed runtime for this issue")
    job = jobs[-1]
    observed: dict[str, Any] | None = job
    if job.get("cancelled_before_start"):
        if job.get("runtime_run_id") is not None:
            raise RegistryConflict("cancelled job acquired launch evidence")
        lifetime = Path(job["directory"]) / "lifetime.lock"
        if lifetime.exists():
            with lifetime.open("r", encoding="utf-8") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RegistryConflict(
                        "cancelled job still has a live launcher"
                    ) from exc
        observed = resume_job(row, job)
    if observed is None:
        return job_snapshot(row, job), None, None
    path = Path(observed["directory"]) / "runtime/result.json"
    run_id = (
        nonempty(load(path).get("run_id"), "runtime run ID") if path.exists() else None
    )
    if (
        observed.get("runtime_run_id") is not None
        and observed["runtime_run_id"] != run_id
    ):
        raise RegistryConflict("saved runtime run identity changed")
    return job_snapshot(row, job), job_snapshot(row, observed), run_id


def inspect_worker(session: ParentSession, child: int) -> dict[str, Any]:
    """Observe a frozen job unlocked, then recheck it in a new read-only snapshot."""
    if session.gh._store is not None:
        require_client(session.gh, session.store)
    session.store.require_unlocked()
    session = session.detached()
    with session.store.snapshot(), session.gh.fresh_reads():
        expected = _inspection_target(session, child)
        worker_phase = worker_preflight.observe(session, child)
    latest, observed, run_id = expected
    evidence = None
    if observed is not None and run_id is not None:
        saved = observed["job"]
        directory = Path(saved["directory"]) / "runtime"
        evidence = Runtime(Path(saved["runner"])).inspect(directory)
        if evidence["record"]["run_id"] != run_id:
            raise RegistryConflict("runtime run changed during inspection")
        Supervisor._check_contract(saved, evidence["record"])
    with session.store.snapshot():
        if _inspection_target(session, child) != expected:
            raise RegistryConflict(
                "worker job/run/delegation or generation changed during inspection"
            )
        job = latest["job"]
        cancelled = bool(job.get("cancelled_before_start"))
        result: dict[str, Any] = {
            "child": child,
            "job_id": job["id"],
            "phase": job["phase"],
            "delegation_id": job["delegation_id"],
            "task_success": None,
            "termination_confirmed": cancelled,
            "worker_phase": worker_phase,
            "cancelled_before_start": cancelled,
        }
        if cancelled:
            result["reason"] = job.get("diagnostic")
        if evidence is not None:
            assert observed is not None
            source = observed["job"]
            record = evidence["record"]
            terminated = source["phase"] == "ended" and Runtime(
                Path(source["runner"])
            ).ended(evidence)
            if not cancelled:
                result.update(
                    runtime_result=record["result"],
                    turn_end_reason=record["turn_end_reason"],
                    termination_confirmed=terminated,
                    settings=record["contract"]["settings"],
                    final_file=str(Path(source["directory"]) / "runtime/final.md"),
                )
            followup = source.get("worker_result")
            if (
                terminated
                and worker_result.has_resumable_session(record)
                and (not followup or followup["state"] in worker_result.TERMINAL_STATES)
            ):
                from .worker_receipt import managed_result_id

                result.update(
                    worker_result_id=managed_result_id(session.row["dispatch"], source),
                    worker_result_generation=session.row["generation"],
                )
                if cancelled:
                    result["resume_source_job_id"] = source["id"]
        return result


def stop_worker(
    session: ParentSession, child: int, detail: dict[str, Any]
) -> dict[str, Any]:
    require_client(session.gh, session.store)
    with session.store.locked():
        dispatch = managed(session.owner())
        if not dispatch:
            raise ValueError("worker stop requires a managed parent")
        individual = bool(session.row["tasks"].get(str(child), {}).get("helpers"))
        stopped = {} if individual else session.stop_or_resume(child, detail, False)
        plan = None if stopped.get("target_conflict") else session.launch_plan()
        targets = {child} | (
            {t["child"] for t in plan["tasks"] if t["state"] == "held"}
            if plan
            else set()
        )
        jobs = []
        for job in dispatch["jobs"].values():
            if (
                job["role"] != "implementation"
                or (
                    individual
                    and (
                        job["child"] != child
                        or job.get("worker_name", "primary") != session.worker
                    )
                )
                or job["child"] not in targets
                or job["phase"] == "ended"
            ):
                continue
            if job["phase"] == "reserved":
                Supervisor.cancel_reservation(
                    session.row, job, "cancelled by parent before launch"
                )
            else:
                job["stop_requested"] = True
                jobs.append(job)
        session.store.save()
        pending = [
            observation_intent(session.store, session.row, job, "stop") for job in jobs
        ]
    for expected in pending:
        saved = expected["job"]
        proof = None
        if saved["observation"]["run_id"] is not None:
            proof = Runtime(Path(saved["runner"])).inspect(
                Path(saved["directory"]) / "runtime", stop=True
            )
            check_observation(saved, proof)
            Supervisor._check_contract(saved, proof["record"])
        elif alive(saved["worker"]):
            os.kill(saved["worker"]["pid"], signal.SIGTERM)
        with session.store.locked():
            _, job = current_job(session.store, session.key, expected)
            if proof is not None:
                job["runtime_run_id"] = proof["record"]["run_id"]
                session.store.save()
    with session.store.locked(), session.gh.fresh_reads():
        session.owner()
        return {
            "child": child,
            "result": "stop_requested",
            "launch_plan": session.launch_plan() if plan is not None else None,
            **({"target_conflict": stopped["target_conflict"]} if plan is None else {}),
        }


def cancellation_workers_ended(session: ParentSession, child: int) -> None:
    if child in children_pending(session.row):
        raise ValueError(f"#{child}: cancelled worker termination is still pending")
    dispatch = managed(session.row)
    if dispatch:
        for job in worker_jobs(dispatch, child, session.worker):
            with session.gh.io_scope():
                ended(job)


def record_cancellation(
    session: ParentSession, child: int, spec: dict[str, Any]
) -> dict[str, Any]:
    """Record the parent's explicit cancellation/handoff check, never success."""
    session.owner()
    auth = authorization(session)
    _, items = session.work_items()
    if child not in items or task_status(items[child]) != "cancelled":
        raise ValueError("cancellation evidence requires a cancelled direct child")
    text = cancellation_text(spec)
    session.public(spec)
    cancellation_workers_ended(session, child)
    if any(
        p["state"] == "open"
        and child in closing_issues(p.get("body") or "", session.gh.repo)
        for p in session.gh.pulls()
    ):
        raise ValueError(f"#{child}: cancelled task still has an open PR")
    item = items[child]
    current = raw_section(item.body, "作業状況・停止事項")
    body = replace_section(
        item.body,
        "作業状況・停止事項",
        current if current.endswith(text) else current + "\n\n" + text,
    )
    session.update_body(child, body, item.body)
    session.row["tasks"].setdefault(str(child), {})["cancellation"] = {
        "schema_version": 1,
        "authorization": auth,
        "state_reason": item.state_reason,
        "body_sha256": digest(body),
        "confirmation": dict(spec),
    }
    session.store.save()
    return {"child": child, "state": "cancelled", "progress": session.sync_progress()}


def cancellation_text(spec: dict[str, Any]) -> str:
    if (
        set(spec) != {"schema_version", "reason", "handoff", "evidence"}
        or type(spec["schema_version"]) is not int
        or spec["schema_version"] != 1
    ):
        raise ValueError("invalid cancellation evidence schema")
    for key in ("reason", "handoff", "evidence"):
        nonempty(spec[key], key)
    return "取消の確認\n\n" + "\n\n".join(
        f"{key}: {spec[key]}" for key in ("reason", "handoff", "evidence")
    )


def verify_cancellation(
    session: ParentSession, item: Issue, auth: dict[str, Any]
) -> None:
    record = session.row["tasks"].get(str(item.number), {}).get("cancellation", {})
    if (
        record.get("schema_version") != 1
        or record.get("state_reason") != item.state_reason
    ):
        raise ValueError(
            f"#{item.number}: cancellation reason/handoff evidence missing or stale; "
            "inspect the issue and use record-cancellation"
        )
    confirmation = object_value(record.get("confirmation"))
    if cancellation_text(confirmation) not in raw_section(
        item.body, "作業状況・停止事項"
    ):
        raise ValueError(
            f"#{item.number}: cancellation confirmation differs from the issue"
        )
    cancellation_workers_ended(session, item.number)
    if "needs-human" in item.labels or any(
        p["state"] == "open"
        and item.number in closing_issues(p.get("body") or "", session.gh.repo)
        for p in session.gh.pulls()
    ):
        raise ValueError(
            f"#{item.number}: cancellation still has unresolved work or PR"
        )


def verify_completion(session: ParentSession) -> list[int]:
    """Confirm implementation acceptance and the saved automatic post-merge result."""
    auth = authorization(session)  # Also works after a standalone issue was closed.
    parent, items = session.work_items()
    if not items:
        raise ValueError(
            "no implementation targets; acceptance and merged PR evidence are required"
        )
    if "needs-human" in parent.labels or children_pending(session.row):
        raise ValueError("human decision or worker termination is still pending")
    dispatch = managed(session.row)
    if dispatch:
        check_dependencies(session, dispatch)
        for job in dispatch["jobs"].values():
            if job["role"] == "implementation":
                with session.gh.io_scope():
                    ended(job)
    check_task_adoptions(session.gh, parent.body)
    from lib.ops_review.merge_gate_impl import completion as merge_completion
    from lib.ops_review.merge_gate_impl import knowledge_states, withdrawn_prs

    merged: set[int] = set()
    recorded: set[int] = set()  # Completed without a PR; verified by records.
    pulls = session.gh.pulls()
    work_targets.require_separate_self_prs(parent, pulls, session.gh.repo)
    for n, item in items.items():
        if task_status(item) == "cancelled":
            verify_cancellation(session, item, auth)
            continue
        task = session.row["tasks"].get(str(n), {})
        verification = task.get("verification", {})
        preflight = task.get("preflight", {})
        latest_turn = (
            worker_preflight.result_turn(task) if task.get("delegated") else None
        )
        if (
            task_status(item) != "completed"
            or task.get("stopped")
            or "needs-human" in item.labels
            or task_errors(task, auth, item.body)
            or not verification.get("evidence")
            or (
                task.get("delegated")
                and latest_turn is not None
                and preflight.get("accepted_turn_id")
                != latest_turn["snapshot"]["turn_id"]
                and not latest_turn.get("repair")
            )
        ):
            raise ValueError(
                f"#{n}: close, acceptance evidence or current result verification missing"
            )
        check_task_adoptions(session.gh, item.body)
        related = [
            p
            for p in pulls
            if n in closing_issues(p.get("body") or "", session.gh.repo)
        ]
        if verification.get("records"):
            from .result_records import confirm

            confirm(session, n, related)
            recorded.add(n)
            continue
        repair_pr = (latest_turn or {}).get("repair", {}).get("pr")
        recorded_prs = set(verification["prs"])
        referenced_prs = (
            recorded_prs if repair_pr is None else recorded_prs | {repair_pr}
        )
        closed_unmerged = {
            p["number"]
            for p in related
            if p["state"] == "closed" and not p.get("merged_at")
        }
        withdrawn = withdrawn_prs(
            session.store, session.row, n, closed_unmerged & referenced_prs
        )
        if repair_pr in withdrawn:
            repair_pr = None
        if repair_pr is not None and repair_pr not in recorded_prs:
            raise ValueError(
                f"#{n}: verification evidence for current repair PR #{repair_pr} is missing. "
                f"Record its verification with verify-result --child {n} --evidence-file <file>."
            )
        candidates = [
            p
            for p in related
            if p.get("merged_at")
            and p["number"] in recorded_prs
            and (repair_pr is None or p["number"] == repair_pr)
        ]
        if not candidates and recorded_prs.intersection(withdrawn):
            raise ValueError(
                f"#{n}: saved verification refers to a withdrawn PR. "
                f"Use verify-result --child {n} --pr <merged-PR> --evidence-file <file> "
                "to record the verification of the merged implementation."
            )
        if len(candidates) != 1 or any(p["state"] == "open" for p in related):
            raise ValueError(f"#{n}: merged PR is not unique or an open PR remains")
        pr = object_value(
            session.gh.get(f"repos/{session.gh.repo}/pulls/{candidates[0]['number']}")
        )
        if (
            pr.get("number") != candidates[0]["number"]
            or n not in closing_issues(pr.get("body") or "", session.gh.repo)
            or pr.get("state") != "closed"
            or task.get("branch", pr["head"]["ref"]) != pr["head"]["ref"]
            or pr.get("merged") is not True
            or not pr.get("merged_at")
        ):
            raise ValueError(f"#{n}: GitHub merge/close is not confirmed")
        confirmed = merge_completion(
            session.store, session.gh.repo, session.parent, pr["number"]
        )
        if (
            confirmed["merge_commit"] != pr["merge_commit_sha"]
            or confirmed["merge_head"] != pr["head"]["sha"]
            or n not in confirmed["issues"]
        ):
            raise ValueError(
                "merged PR differs from its automatic post-merge confirmation"
            )
        merged.add(pr["number"])
    if not merged and not recorded:
        raise ValueError(
            "no completed implementation targets; cancellation is not success"
        )
    companions = set()
    for state in knowledge_states(session.store, session.row):
        for target in state["targets"].values():
            if target.get("implementation_pr") not in merged:
                continue
            n = target["number"]
            confirmed = merge_completion(
                session.store, session.gh.repo, session.parent, n
            )
            pr = object_value(session.gh.get(f"repos/{session.gh.repo}/pulls/{n}"))
            if (
                pr.get("number") != n
                or pr.get("merged") is not True
                or pr.get("state") != "closed"
                or confirmed["merge_commit"] != pr.get("merge_commit_sha")
                or confirmed["merge_head"] != pr["head"]["sha"]
            ):
                raise ValueError(f"PR #{n}: companion knowledge merge is not confirmed")
            companions.add(n)
    return sorted(merged | companions)


def report(
    session: ParentSession,
    spec: dict[str, Any],
    *,
    verified_prs: list[int] | None = None,
    notification_ref: str | None = None,
) -> dict[str, Any]:
    completed = spec.get("state") == "completed"
    if (
        set(spec)
        != {"schema_version", "state", "reason", "resume_condition", "evidence"}
        | ({"finish"} if completed else set())
        or type(spec["schema_version"]) is not int
        or spec["schema_version"] != (2 if completed else 1)
        or spec["state"] not in {"waiting", "completed", "failed"}
    ):
        raise ValueError(
            "invalid workflow report schema; completed requires version 2 and structured finish"
        )
    session.owner()
    for key in ("reason", "resume_condition", "evidence"):
        nonempty(spec[key], key)
    # Validate public text before any result/state mutation.
    session.public(spec)
    prs = (
        verified_prs
        if verified_prs is not None
        else verify_completion(session)
        if completed
        else []
    )
    completion = None
    if completed:
        from .completion import completion_notice, record, requirements, validate_finish
        from .improvements import candidates
        from .notifications import completion as published_completion
        from .notifications import notify

        if spec["finish"].get("state") != "completed":
            raise ValueError("completed report requires a completed finish")
        if notification_ref is None:
            # A resumed workflow can still carry the previously stored finish.
            # Publish the notification for that finish under the current basis.
            finish = spec["finish"]
            required = requirements(session)
            validate_finish(finish, required, candidates(session), session.parent)
            notice_spec = completion_notice(session, finish, required, prs)
            notification_ref = notify(session, notice_spec, acceptance=True)["record_url"]
        notice = published_completion(session, notification_ref)
        if notice is None:
            raise ValueError("completed requires a matching published notification")
        completion = record(
            session, spec["finish"], prs=prs, notification_ref=notice.url
        )
        session.post(
            {
                "event": "workflow_completed",
                "completion_ref": notice.url,
                "report_sha256": digest(spec),
            },
            f"開発workflow: completed\n\n全体の成果・未達・残件: {notice.url}\n検証記録: {digest(spec)}",
        )
    else:
        session.note(
            f"開発workflow: {spec['state']}\n\n理由: {spec['reason']}\n\n"
            f"再開条件: {spec['resume_condition']}\n\n受入・検証の証拠:\n{spec['evidence']}"
        )
    response = {
        "schema_version": 1,
        **{k: spec[k] for k in ("state", "reason", "resume_condition")},
    }
    session.row["development_result"] = {
        "schema_version": 1,
        "report_sha256": digest(spec),
        "prs": prs,
        "cancelled": sorted(
            n
            for n, item in session.work_items()[1].items()
            if task_status(item) == "cancelled"
        )
        if spec["state"] == "completed"
        else [],
    }
    if completion is not None:
        dispatch = managed(session.row)
        session.row["development_result"]["completion_receipt"] = {
            "job": dispatch["active_job"] if dispatch else None,
            "generation": session.row["generation"],
            "authorization": authorization(session),
            "response_sha256": digest(response),
            "finish_sha256": completion["finish_sha256"],
        }
    session.store.save()
    session.sync_progress()
    return response


def refresh_worker_plan(
    session: ParentSession,
    directory: Path | None,
    child: int,
    evidence: str,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    session.owner()
    nonempty(evidence, "controller refresh evidence")
    controller(session, directory)
    rebind_controller(session, evidence)
    return {
        "child": child,
        "worker_phase": worker_preflight.observe(session, child),
        "result": "controller_updated",
    }


def worker_command(
    args: Any, gh: GitHub, parent: int, identity: str, store: Store
) -> dict[str, Any]:
    diagnostic = args.command == "worker-diagnostics"
    if diagnostic:
        store.require_unlocked()
        gh = gh.detached()
    else:
        require_client(gh, store)
    with store.snapshot() if diagnostic else store.locked():
        session = ParentSession(gh, store, parent, identity)
        session.worker = worker_slots.select(session.row, args.child, args.worker)
        manual = session.row.get("dispatch") is None
    if manual:
        from .manual_workers import inspect_manual

        return inspect_manual(session, args.child, stop=not diagnostic)
    if diagnostic:
        return inspect_worker(session, args.child)
    return stop_worker(session, args.child, load(Path(args.spec)))
