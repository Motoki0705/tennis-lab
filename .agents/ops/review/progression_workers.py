"""Creating-worker provenance for a progression and its continuations."""

from __future__ import annotations

import copy
import uuid
from pathlib import Path
from typing import Any

from lib.agent_settings import session_contract
from parent.policy import digest, nonempty
from parent.session import ParentSession


def source(
    session: ParentSession, child: int, *, allow_failed: bool = False
) -> dict[str, Any]:
    """Inspect the latest ended creating runtime, for either worker owner."""
    from dispatcher.runtime import Runtime

    task = session.row["tasks"][str(child)]
    delegation = task["delegation_id"]
    dispatch = session.row.get("dispatch")
    if dispatch:
        from dispatcher.supervisor import Supervisor, resume_job

        jobs = [
            j
            for j in dispatch["jobs"].values()
            if j["child"] == child and j.get("worker_name", "primary") == "primary"
        ]
        if not jobs or any(j["phase"] != "ended" for j in jobs):
            raise ValueError("creating worker termination is unconfirmed")
        job = max(jobs, key=lambda j: j["sequence"])
        if job["delegation_id"] != delegation:
            raise ValueError("creating worker has no completed current turn")
        job = resume_job(session.row, job)
        if job is None:
            raise ValueError("creating worker has no completed current turn")
        directory = Path(job["directory"]) / "runtime"
        runner = Path(job["runner"])
    else:
        from parent.manual_workers import RUNNER, latest_run, validate_run

        directory = latest_run(session, task)
        validate_run(task, directory)
        runner = RUNNER
    with session.gh.io_scope():
        proof = Runtime(runner).inspect(directory)
    record = proof["record"]
    if (
        not Runtime(runner).ended(proof)
        or (not allow_failed and record.get("result") != "completed")
        or record.get("recovery_error")
    ):
        raise ValueError("creating worker termination/completion is unconfirmed")
    if dispatch:
        Supervisor._check_contract(job, record)
    if session.row["tasks"][str(child)]["delegation_id"] != delegation:
        raise ValueError("creating worker changed during inspection")
    return {
        "session_id": nonempty(
            record.get("runtime", {}).get("session_id"), "creating worker session"
        ),
        "contract": session_contract(record["contract"]),
        "directory": str(directory),
    }


def bind_creator(
    session: ParentSession, entry: dict[str, Any], child: int, *, run_id: str
) -> dict[str, Any]:
    from parent.execution import authorization
    from parent.review_handoff import require_followup_ended, runner_ended

    task = session.creating_worker_task(child, entry)
    require_followup_ended(session.row, child)
    runner_ended(session, child, persist=False)
    proof = source(session, child)
    kind = "dispatcher" if session.row.get("dispatch") else "manual"
    auth = authorization(session)
    if kind == "dispatcher" and task.get("authorization") != auth:
        raise ValueError(
            f"PR #{entry['number']}: continue the worker under the current execution basis first"
        )
    delegation = task["delegation_id"]
    return {
        "kind": kind,
        "child": child,
        "delegation_id": delegation,
        "progression_id": digest([run_id, entry["number"], delegation, auth])[:32],
        "source": proof,
    }


def refresh(backend: Any, state: dict[str, Any], prs: list[int] | None) -> None:
    """The owner's explicit continuation may follow a proven same-worker chain."""
    from dispatcher.repairs import register_progression
    from lib.ops_review import blocker_resolution
    from lib.ops_review.progression_backend import ProgressionGitHub
    from parent.manual_workers import (
        cancel_worker_launch,
        latest_run,
        repair_for_run,
        unclaimed_repair,
    )
    from parent.review_handoff import runner_ended

    selected = [
        t
        for t in state["targets"].values()
        if t["stage"] not in blocker_resolution.TERMINAL_STAGES
        and (prs is None or t["number"] in prs)
    ]
    gh = ProgressionGitHub(backend.repo, store=backend.store)
    with backend.store.locked():
        backend.store.focus(backend.key)
        session = ParentSession(gh, backend.store, backend.parent, state["owner"])
        session.agreed()
        replacements = []
        for target in selected:
            worker = target.get("worker")
            if not worker:
                continue
            task = session.row["tasks"].get(str(worker["child"]), {})
            if (
                not task.get("delegated")
                or task.get("agent") != "codex"
                or task.get("branch") != target["branch"]
            ):
                raise ValueError("creating worker identity changed")
            old, current = worker["delegation_id"], task["delegation_id"]
            if (
                old == current
                and "blocker_resolution" in target
                and target.get("resume_stage")
                in blocker_resolution.GATE_STAGES | {"blocker_wait"}
                and not blocker_resolution.pending(state["review"], target)
            ):
                # The parent supplied the remaining dispositions. No worker
                # is required to finish a turn whose fixes are already known.
                continue
            original = worker.get("source")
            if not original:
                raise ValueError("creating worker session provenance is missing")
            handoff = task.get("astra_handoff", {})
            migrated = (
                old == handoff.get("from")
                and target["number"] in handoff["prs"]
                and original["session_id"] == handoff["source"]["session_id"]
                and original["contract"] == handoff["source"]["contract"]
            )
            cursor = handoff["to"] if migrated else old
            for step in task.get("preflight", {}).get("continuations", []):
                if step["from"] == cursor:
                    cursor = step["to"]
            if cursor != current:
                raise ValueError("creating worker continuation lineage is unconfirmed")
            if worker["kind"] == "manual":
                directory = latest_run(session, task)
                reserved = repair_for_run(task, directory)
                if (
                    reserved
                    and unclaimed_repair(task, directory)
                    and any(
                        a["id"] == reserved["request"]["repair_id"]
                        for a in target["attempts"]
                    )
                ):
                    cancel_worker_launch(session, worker["child"], directory)
            runner_ended(session, worker["child"], persist=False)
            actual = source(session, worker["child"], allow_failed=True)
            if not migrated and (
                actual["session_id"] != original["session_id"]
                or actual["contract"] != original["contract"]
            ):
                raise ValueError("creating worker session/model/contract changed")
            replacements.append((target, worker, current, actual))
        # All targets passed before recording acceptance or new repair capabilities.
        for target, worker, current, actual in replacements:
            runner_ended(session, worker["child"])
            if current != worker["delegation_id"]:
                updated = {**worker, "delegation_id": current, "source": actual}
                if worker["kind"] == "dispatcher":
                    updated["progression_id"] = uuid.uuid4().hex
                    register_progression(
                        session,
                        updated["progression_id"],
                        child=worker["child"],
                        pr=target["number"],
                        review_run_id=state["id"],
                    )
                state.setdefault("worker_continuations", []).append(
                    {
                        "pr": target["number"],
                        "from": copy.deepcopy(worker),
                        "to": copy.deepcopy(updated),
                    }
                )
                target["worker"] = updated
