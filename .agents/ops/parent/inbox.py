"""Read the current decisions and unfinished work for a parent assignment."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from dispatcher.supervisor import children_pending
from lib.ops_review import progression_receipt
from lib.ops_review.merge_gate_impl import progression_ids, state_path
from lib.ops_review.progression import read_progression_state

from . import board_sources, completion, execution, worker_receipt
from .guidance import action
from .policy import PHASES, phase

if TYPE_CHECKING:
    from .session import ParentSession


def inspect(session: ParentSession) -> dict[str, Any]:
    row = session.row
    owns = row.get("status") == "active" and row.get("session") == session.session
    history = session.gh.record_history(session.parent, session.login)
    events = history.session_events()
    stage = phase(events)
    output: dict[str, Any] = {
        "parent": session.parent,
        "assignment": row.get("status", "unassigned"),
        "phase": PHASES[stage],
        "current_session_is_owner": owns,
    }
    if not owns:
        return output

    workers = worker_receipt.results(
        session.store, row, row["session"], include_received_decisions=True
    )
    reviews = sorted(
        progression_receipt.available(
            session.store,
            session.key,
            row,
            child=None,
            worker=None,
            result_id=None,
            review_run=None,
            decisions_only=True,
        ),
        key=lambda item: (item.finished_at, item.id),
        reverse=True,
    )
    answers, board_status = board_sources.pending_answers(session, history)
    plan = session.launch_plan()
    tasks = [t for t in plan["tasks"] if t["state"] not in {"completed", "cancelled"}]
    pending_workers = children_pending(row)
    acceptance = completion.status(session)
    record = acceptance["record"] or {}
    changes = execution.input_changes(session)
    output.update(
        worker_results=[
            {
                "id": worker.id,
                "child": worker.child,
                "worker": worker.worker,
                "state": worker.state,
                **({"received": True} if worker.received else {}),
            }
            for worker in workers
        ],
        review_decisions=[
            {
                "id": review.id,
                **{
                    key: review.event[key] for key in ("kind", "run_id", "pr", "reason")
                },
                **({"received": True} if review.received else {}),
            }
            for review in reviews
        ],
        human_answers=[
            {**answer, "quote": answer["quote"][:240]} for answer in answers
        ],
        board_status=board_status,
        remaining={
            "tasks": [
                {
                    "child": t["child"],
                    "state": t["state"],
                    "dependencies": t["dependencies"],
                    "launchable": t["action"] == "ready",
                    "reasons": [reason["code"] for reason in t["reasons"]],
                }
                for t in tasks
            ],
            "pending_workers": pending_workers,
            "acceptance": acceptance["acceptance"],
            "unmet_criteria": record.get("remaining_required", [])
            if acceptance["applies_to_current_basis"]
            else [],
            "requirement_changes": changes,
        },
    )
    actions = []
    if reviews:
        actions.append(action("receive-worker", result_id=reviews[0].id, timeout=0))
    if workers:
        actions.append(action("receive-worker", result_id=workers[-1].id, timeout=0))
    if answers or stage in {"assigned", "checking"}:
        actions.append(action("agreement-template"))
    if stage in {"agreed", "autonomous"}:
        actions.extend(
            action("delegate", child=child) for child in plan["launchable_children"][:3]
        )
        identifiers = progression_ids(row)
        recent_run = (
            row.get("latest_progression_id", identifiers[-1]) if identifiers else None
        )
        if recent_run in identifiers:
            current = read_progression_state(state_path(session.store, recent_run))
            if current["status"] in {"running", "requested"}:
                output["review_in_progress"] = recent_run
                actions.append(action("receive-worker", run_id=recent_run, timeout=300))
        if not tasks and not pending_workers and "review_in_progress" not in output:
            actions.append(action("acceptance-template"))
        elif pending_workers and not workers:
            actions.append(action("receive-worker", timeout=300))
        if not actions:
            actions.append(action("reconcile"))
    output["next_actions"] = [*actions, action("status")]
    return output
