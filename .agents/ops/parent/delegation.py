"""Common worker launch and continuation for an active parent assignment."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

from dispatcher.supervisor import resume_job
from worker_logs.sources import read_original

from . import (
    command_attempt,
    development,
    worker_launch,
    worker_preflight,
    worker_receipt,
    worker_slots,
)
from .github import GitHub
from .session import ParentSession
from .snapshot import git, worker_location
from .state import RegistryConflict, Store
from .worker_prs import OpenPRConflict


def _turn_id(turn: dict[str, Any]) -> str | None:
    return turn.get("snapshot", {}).get("turn_id")


def _request(
    args: Any, gh: GitHub, store: Store, parent: int, identity: str
) -> tuple[dict[str, Any], bool]:
    key = f"{gh.repo.casefold()}#{parent}"
    with store.snapshot():
        row = store.parents.get(key, {})
        if attempt := command_attempt.ACTIVE.get():
            attempt.observe(store.directory, key, row)
    if row.get("status") != "active" or row.get("session") != identity:
        raise ValueError("delegate requires the current parent assignment")
    if args.dependencies is not None:
        raise ValueError("set dependencies in the child Issue before delegating")
    child = args.child
    continuation = args.resume or args.replace_session
    worker = worker_slots.select(row, child, args.worker, creating=not continuation)
    task = worker_slots.record(row, child, worker)
    if (args.branch is None) != (args.worktree is None):
        raise ValueError("--branch and --worktree must be specified together")
    if args.base_ref is not None and args.worktree is not None:
        raise ValueError("--from prepares its own dedicated worktree")
    if continuation and (args.worktree is not None or args.base_ref is not None):
        raise ValueError("continuation uses the existing branch and worktree")
    if (
        args.result_id is not None or args.plan_action is not None
    ) and not continuation:
        raise ValueError("a result or planning answer requires --resume")
    if continuation and args.result_id is None:
        raise ValueError(
            "continuation requires --result-id from receive-worker or worker-diagnostics"
        )
    if args.plan_action and not (args.result_id and args.instruction_file):
        raise ValueError(
            "a planning answer requires --result-id and --instruction-file"
        )
    instruction = (
        read_original(args.instruction_file) if args.instruction_file else None
    )
    restart_evidence = (
        read_original(args.restart_evidence_file)
        if args.restart_evidence_file
        else None
    )
    model_reason = (
        read_original(args.model_reason_file) if args.model_reason_file else None
    )
    branch, tree = args.branch, args.worktree
    base = None
    if continuation or task.get("delegated"):
        if branch and (
            branch != task["branch"] or tree.resolve() != Path(task["worktree"])
        ):
            raise ValueError("requested location differs from the saved worker")
        if args.base_ref and _commit(args.base_ref) != task.get("base_commit"):
            raise ValueError("requested base differs from the saved worker")
        if args.base_ref:
            base = task.get("base_commit")
        branch, tree = (
            task.get("branch"),
            Path(task["worktree"]) if task.get("worktree") else None,
        )
    elif tree is None:
        branch, tree = worker_location(parent, child, worker)
        primary = row["tasks"].get(str(child), {})
        preferred = (
            primary.get("base_commit") if worker != worker_slots.PRIMARY else None
        )
        base = (
            _commit(args.base_ref)
            if args.base_ref
            else _default_base(store, gh, parent, identity, child, worker, preferred)
        )

    source_turn = None
    if args.result_id:
        directory = worker_receipt.continuation_source(
            store, row, identity, child, worker, args.result_id
        )
        if directory is None:
            raise ValueError("continuation result is unavailable for this worker")
        source_turn = next(
            (
                _turn_id(turn)
                for turn in task.get("preflight", {}).get("turns", [])
                if turn.get("source") == str(directory)
            ),
            None,
        )
    return {
        "repo": gh.repo,
        "parent": parent,
        "identity": identity,
        "generation": row["generation"],
        "child": child,
        "worker": worker,
        "resume": args.resume,
        "planning": args.planning,
        "replace_session": args.replace_session,
        "plan_action": args.plan_action,
        "source_turn": source_turn,
        "result_id": args.result_id,
        "instruction": instruction,
        "model": args.model,
        "model_reason": model_reason,
        "restart_evidence": restart_evidence,
        "handoff_from_astra": args.handoff_from_astra,
        "base_ref": base,
        "explicit_base": args.base_ref is not None,
        "branch": branch,
        "worktree": str(tree.absolute()) if tree else None,
    }, bool(row.get("dispatch"))


def _commit(reference: str) -> str:
    return (
        git("rev-parse", "--verify", "--end-of-options", reference + "^{commit}")
        .decode()
        .strip()
    )


def _default_base(
    store: Store,
    gh: GitHub,
    parent: int,
    identity: str,
    child: int,
    worker: str,
    preferred: str | None,
) -> str:
    with store.locked():
        session = ParentSession(gh, store, parent, identity, worker=worker)
        session.agreed()
        task = next(
            (row for row in session.launch_plan()["tasks"] if row["child"] == child),
            None,
        )
        if task is None:
            raise ValueError("delegate requires a direct child or the standalone issue")
        reasons = [
            reason["message"]
            for reason in task["reasons"]
            if worker == worker_slots.PRIMARY
            or reason["code"] not in {"already_delegated", "existing_pr"}
        ]
        if reasons:
            raise ValueError("; ".join(reasons))
    base = _commit(preferred or "origin/main")
    required = [dep["head_sha"] for dep in task["stacked_on"]]
    for head in required:
        try:
            _commit(head)
        except ValueError:
            git("fetch", "--no-tags", "--no-write-fetch-head", "origin", head)
    for candidate in (base, *reversed(required)):
        if all(
            git("merge-base", candidate, ancestor).decode().strip() == ancestor
            for ancestor in (*required, *((preferred,) if preferred else ()))
        ):
            return candidate
    raise ValueError(
        "dependency PRs require an explicit --from commit that includes all heads"
    )


def prepare_continuation(session: ParentSession, request: dict[str, Any]) -> None:
    if not request["resume"] and not request["replace_session"]:
        return
    child = request["child"]
    directory = worker_receipt.continuation_source(
        session.store,
        session.row,
        session.session,
        child,
        session.worker,
        request["result_id"],
    )
    if dispatch := session.row.get("dispatch"):
        jobs = development.worker_jobs(dispatch, child, session.worker)
        source = Path(jobs[-1]["directory"]) / "runtime" if jobs else None
        if jobs and jobs[-1].get("cancelled_before_start"):
            previous = resume_job(session.row, jobs[-1])
            if previous is not None and directory != source:
                source = Path(previous["directory"]) / "runtime"
    else:
        from .manual_workers import run_directories

        paths = run_directories(session.store, session.worker_task(child))
        source = paths[-1] if paths else None
    if directory is None or source != directory:
        raise ValueError("worker result is no longer the latest turn")
    if request["plan_action"]:
        worker_preflight.decide(
            session, child, request["plan_action"], request["instruction"]
        )


def _managed_job(
    store: Store, request: dict[str, Any], launch_id: str
) -> dict[str, Any] | None:
    key = f"{request['repo'].casefold()}#{request['parent']}"
    row = store.read_record(key) or {}
    if (
        row.get("generation") != request["generation"]
        or row.get("session") != request["identity"]
    ):
        raise ValueError("parent assignment changed during worker launch")
    return next(
        (
            job
            for job in row["dispatch"]["jobs"].values()
            if job.get("launch_request_id") == launch_id
        ),
        None,
    )


def _launch_managed(
    args: Any, session: ParentSession, request: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    launch_id = worker_launch.request_key(request)
    resume = request["resume"]
    if request["replace_session"] or request["model_reason"]:
        raise ValueError("managed workers use their saved session and model")
    with session.store.locked():
        development.accepted(session, dict(os.environ))
    # A repeated request may find the job even if the original CLI died before
    # returning. Before reservation, contention can safely retry transactionally.
    for attempt in range(worker_launch.RETRIES):
        if _managed_job(session.store, request, launch_id) is not None:
            break
        try:
            with session.store.locked():
                session.owner()
                task = session.worker_task(request["child"])
                pending = task.get("pending_worker_launch")
                delegation_id = task.get("delegation_id")
                control = (
                    development.controller(session, args.dispatcher_state_dir)
                    if pending
                    else None
                )
            if pending is not None and control is not None:
                if pending["id"] != launch_id:
                    raise ValueError(
                        "another launch already owns the prepared worker turn"
                    )
                control.start_child(
                    session.parent,
                    request["child"],
                    delegation_id,
                    pending["prompt"],
                    dict(os.environ),
                    pending["model"],
                    worker=session.worker,
                    request_id=launch_id,
                )
                break
            development.start_worker(
                session,
                args.dispatcher_state_dir,
                dict(os.environ),
                child=request["child"],
                prompt=None if request["plan_action"] else request["instruction"],
                model=request["model"],
                branch=request["branch"] if not resume else None,
                worktree=Path(request["worktree"]) if not resume else None,
                base_ref=request["base_ref"],
                continuation=(
                    request["restart_evidence"] or "受領した同じワーカーの継続。"
                )
                if resume
                else None,
                planning=request["planning"],
                handoff_from_astra=request["handoff_from_astra"],
                handoff_evidence=request["restart_evidence"]
                if request["handoff_from_astra"]
                else None,
                expected_generation=request["generation"],
                prepare_decision=lambda s: prepare_continuation(s, request),
                request_id=launch_id,
            )
            break
        except RegistryConflict:
            if attempt + 1 == worker_launch.RETRIES:
                raise
            time.sleep(worker_launch.POLL_SECONDS * (2**attempt))
    deadline = time.monotonic() + worker_launch.START_TIMEOUT
    while True:
        job = _managed_job(session.store, request, launch_id)
        if job is None:
            raise ValueError("saved dispatcher job is unavailable")
        directory = Path(job["directory"]) / "runtime"
        value = {
            "schema_version": 1,
            "child": job["child"],
            "worker": request["worker"],
            "job_id": job["id"],
            "delegation_id": job["delegation_id"],
            "branch": job["branch"],
            "worktree": job["cwd"],
            "turn_id": job["preflight"]["turn_id"],
            "run_dir": str(directory),
            "launch_id": launch_id,
            "next_actions": [
                worker_launch.next_action(
                    request["parent"], job["child"], request["worker"]
                )
            ],
        }
        proof = worker_launch.started(directory)
        if proof and proof.get("contract", {}).get("task_id") == job["task_id"]:
            return 0, {
                **value,
                "launch_state": "started",
                "applied": "started",
                "run_id": proof["run_id"],
            }
        if job["phase"] == "recovery_required" or job["phase"] == "ended":
            return 2, {
                **value,
                "applied": "reserved",
                "launch_state": "rejected_before_start"
                if job.get("cancelled_before_start")
                else "runtime_unconfirmed",
                "reason": job.get("diagnostic"),
                "next_actions": job.get("admission_next_actions")
                or [
                    worker_launch.inspect_action(
                        request["parent"], job["child"], request["worker"]
                    )
                ],
            }
        if time.monotonic() >= deadline:
            return 124, {
                **value,
                "launch_state": "startup_timeout",
                "applied": "reserved",
                "reason": job.get("diagnostic")
                or "dispatcher startup confirmation pending",
                "next_actions": [{"command": "delegate", "repeat_request": True}],
            }
        time.sleep(worker_launch.POLL_SECONDS)


def delegate(
    args: Any, gh: GitHub, store: Store, parent: int, identity: str
) -> tuple[int, dict[str, Any]]:
    try:
        for attempt in range(worker_launch.RETRIES):
            try:
                request, managed = _request(args, gh, store, parent, identity)
                break
            except RegistryConflict:
                if attempt + 1 == worker_launch.RETRIES:
                    raise
                time.sleep(worker_launch.POLL_SECONDS * (2**attempt))
        if not managed:
            if request["handoff_from_astra"]:
                raise ValueError(
                    "use --reserve-only with old Astra handoff evidence before launching"
                )
            # A saved manual reservation already owns its worktree.
            return worker_launch.launch(store, request)
        with store.locked():
            session = ParentSession(
                gh, store, parent, identity, worker=request["worker"]
            )
        return _launch_managed(args, session, request)
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        row = store.read_record(f"{gh.repo.casefold()}#{parent}") or {}
        worker = args.worker or worker_slots.PRIMARY
        task = (
            worker_slots.record(row, args.child, worker)
            if row.get("session") == identity and row.get("status") == "active"
            else {}
        )
        return 2, {
            "schema_version": 1,
            "child": args.child,
            "worker": worker,
            "launch_state": "rejected",
            "applied": "reservation_exists" if task.get("delegated") else "none",
            "delegation_id": task.get("delegation_id"),
            "branch": task.get("branch"),
            "worktree": task.get("worktree"),
            "reason": str(exc),
            "next_actions": exc.next_actions
            if isinstance(exc, OpenPRConflict)
            else [worker_launch.inspect_action(parent, args.child, worker)]
            if task.get("delegated") and (args.resume or args.replace_session)
            else [
                {
                    "command": "worker-status" if task.get("delegated") else "status",
                    "arguments": {"parent": parent},
                }
            ],
        }
