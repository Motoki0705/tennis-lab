"""Durable manual-parent notifications and receiver routing for progression events."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from board import parent_bells
from board.membership import reference
from board.parent_bells import delivery as delivery
from herdr_labels.coordination import owner_token
from lib.identity import PARENT_ENGINES
from lib.ops_review.progression import (
    BLOCKER_REASON,
    PRIOR_BLOCKER_REASON,
    TERMINAL_STATUSES,
    display_event,
    notification_acknowledged,
    read_progression_state,
)
from lib.review_settings import run_id
from parent import notification_owners
from parent.policy import digest, number
from parent.session_records import dispatcher_owned
from parent.state import Store

from . import blocker_resolution

KINDS = {
    "blocker",
    "blocker_objection",
    "parent_wait",
    "completed",
    "pr_withdrawn",
    "publication_warning",
}
# Controller reasons can include local exceptions or agent-written text. Only
# fixed reasons and the fixed part of structured diagnostics cross this boundary.
PUBLIC_REASONS = {
    "auto_merge_disabled",
    "archived_blocker_wait",
    "blocker_creator_missing",
    "blocker_decisions_required",
    "blocker_head_changed",
    "blocker_observation_failed",
    "blocker_recovery_required",
    "blocker_repair_failed",
    "blocker_repair_limit",
    "blocker_repair_unavailable",
    "blocker_reverification_required",
    "blocker_wait_already_consumed",
    "checkout_interrupted",
    "conflict",
    "creating_worker_changed",
    "draft",
    "issue_not_completed",
    "knowledge_validation_failed",
    "knowledge PR HEAD changed; confirm new evidence",
    "knowledge merge result changed",
    BLOCKER_REASON,
    "mergeability_unknown",
    "needs-human",
    "observation_failed",
    PRIOR_BLOCKER_REASON,
    "PR merged outside this progression",
    "PR is no longer open",
    "progression_held",
    "recovery_required",
    "repair_capacity_deferred",
    "repair_failed",
    "repair_limit",
    "repair_registry_busy",
    "repair_verification_resume_limit",
    "review result is saved; display publication failed",
    "review_capacity_deferred",
    "review_failed",
    "target_stopped",
}


def handles_event(event: dict[str, Any]) -> bool:
    return display_event(event)["kind"] in KINDS


def receipt_id(progression: str, event_id: int) -> str:
    return digest(["progression-receipt", progression, event_id])


def record(
    state: dict[str, Any], event: dict[str, Any], at: float | None
) -> dict[str, Any]:
    reason = display_event(event).get("reason")
    if reason is not None:
        code = reason.partition(":")[0] if isinstance(reason, str) else ""
        reason = code if code in PUBLIC_REASONS else "details_in_merge_status"
    engine = state["owner"].partition(":")[0]
    pr = event.get("pr")
    return {
        "progression_id": run_id(state["id"]),
        "event_id": number(event["id"]),
        "kind": event["kind"],
        "pr": None if pr is None else number(pr),
        "reason": reason,
        **(
            {"review_counts": event["review_counts"]}
            if "review_counts" in event
            else {}
        ),
        "parent_issue": number(state["request"]["parent_issue"]),
        "repo": state["request"]["repo"].casefold(),
        "owner": owner_token(state["owner"]),
        "generation": state["generation"],
        "created_at": at,
        "acknowledged": False,
        # A restart after this write cannot know whether the route accepted it.
        "delivery": delivery(
            "notification_uncertain", engine if engine in PARENT_ENGINES else None, at
        ),
    }


def deliver_bell(
    env: Mapping[str, str], store: Store, notice: dict[str, Any], owner: str
) -> str:
    parent, generation = notice["parent_issue"], notice["generation"]
    identifier, event_id = notice["progression_id"], notice["event_id"]
    pr = "" if notice["pr"] is None else f" PR #{notice['pr']}"
    shown = display_event(notice)
    reason = f" ({shown['reason']})" if shown["reason"] else ""
    counts = shown.get("review_counts")
    severity = (
        f" [blocker {counts['blockers']} / minor {counts['minors']} / 未確認 {counts['unchecked']}]"
        if counts is not None
        else ""
    )
    return parent_bells.deliver(
        env,
        store,
        repo=notice["repo"],
        parent=parent,
        owner=owner,
        generation=generation,
        idempotency_key=digest(
            ["merge-progression", identifier, event_id, owner, generation]
        ),
        message=(
            f"[merge-progression:{identifier}#{event_id}] parent #{parent}{pr}"
            f" {shown['kind']}{reason}{severity}。tl parent --parent {parent}"
            f" receive-worker --result-id {receipt_id(identifier, event_id)}"
        ),
        source="tennis-merge-progression",
    )


def _resolved(notice: dict[str, Any], state: dict[str, Any]) -> bool:
    kind, pr = display_event(notice)["kind"], notice["pr"]
    status: str = state["status"]
    if (
        notice["acknowledged"]
        or notification_acknowledged(state, notice["event_id"], pr)
        or status == "transferred"
    ):
        return True
    if kind == "blocker":
        return status in {"completed", "withdrawn"} or (
            state["review"]["stage"] != "parent_wait"
            and not blocker_resolution.active(state)
        )
    if kind == "completed":
        return status != "completed"
    if kind in {"parent_wait", "blocker_objection"}:
        stage: str | None = state["targets"].get(str(pr), {}).get("stage")
        return stage in {"transferred", "withdrawn"} or (
            stage != "parent_wait" and status != "parent_wait"
        )
    return False


def requires_parent(state: dict[str, Any], event: dict[str, Any]) -> bool:
    """Whether a saved event still describes a live decision for this run."""
    kind, pr = display_event(event)["kind"], event.get("pr")
    if kind not in {"blocker", "blocker_objection", "parent_wait"}:
        return False
    if state["status"] in TERMINAL_STATUSES:
        return False
    if kind == "blocker":
        return state["review"]["stage"] == "parent_wait"
    target = state["targets"].get(str(pr), {})
    if target.get("stage") in blocker_resolution.TERMINAL_STAGES:
        return False
    return target.get("stage") == "parent_wait" or (
        state["status"] == "parent_wait"
        and (pr is None or state["review"]["stage"] in {"requested", "running", "parent_wait"})
    )


def _notice_state(
    store: Store, states: dict[str, dict[str, Any]], identifier: str
) -> dict[str, Any]:
    if identifier not in states:
        try:
            states[identifier] = read_progression_state(
                store.directory / "progressions" / run_id(identifier) / "state.json"
            )
        except (OSError, ValueError):
            raise ValueError("progression notification state is unavailable") from None
    return states[identifier]


def matches_run(
    state: dict[str, Any],
    identifier: str,
    repo: str,
    parent: int,
    owners: Mapping[str, str],
) -> bool:
    return bool(
        state["id"] == identifier
        and state["request"]["repo"].casefold() == repo
        and state["request"]["parent_issue"] == parent
        and owners.get(str(state["generation"])) == owner_token(state["owner"])
    )


def notifications(
    store: Store,
    key: str,
    row: dict[str, Any],
    *,
    state: dict[str, Any] | None = None,
    decisions_only: bool = False,
) -> list[dict[str, Any]]:
    """Project current-owner notices and acknowledgements without writing state."""
    if row.get("status") != "active" or dispatcher_owned(row):
        return []
    repo, parent = reference(key)
    owners = notification_owners.sources(row)
    states = {} if state is None else {state["id"]: state}
    receipts = row.get("progression_notifications", {})
    matched = []
    for token, saved in receipts.items():
        legacy = "id" in saved and "owner" not in saved
        if legacy:
            identifier, _, serial = token.rpartition(":")
            event_id = number(saved["id"])
            if serial != str(event_id) or not handles_event(saved):
                continue
        else:
            if not notification_owners.matches(owners, saved) or (
                saved.get("repo"),
                saved.get("parent_issue"),
            ) != (repo, parent):
                continue
            identifier, event_id = saved["progression_id"], saved["event_id"]
            if token != f"{identifier}:{event_id}":
                continue
        identifier = run_id(identifier)
        if state is not None and identifier != state["id"]:
            continue
        current = _notice_state(store, states, identifier)
        if not matches_run(current, identifier, repo, parent, owners):
            continue
        events = current["events"]
        if not 1 <= event_id <= len(events):
            continue
        event = events[event_id - 1]
        if (
            event["id"] != event_id
            or any(event[field] != saved[field] for field in ("kind", "pr"))
            or (legacy and event.get("reason") != saved.get("reason"))
        ):
            continue
        if legacy:
            # Legacy dispatcher receipts only contain the event. The matched
            # progression state proves the source assignment.
            notice = record(current, event, None)
            notice["delivery"] = delivery(
                "legacy_controller_event", notice["delivery"]["engine"], None
            )
        else:
            notice = saved
        if not decisions_only or requires_parent(current, event):
            matched.append((notice, current))
    if len(owners) > 1:
        from .merge_gate_impl import progression_ids

        # A pinned controller can commit the event and lose ownership before
        # inserting its notification. The linked run remains the event source.
        for identifier in dict.fromkeys(progression_ids(row)):
            if state is not None and identifier != state["id"]:
                continue
            current = _notice_state(store, states, identifier)
            if not matches_run(current, identifier, repo, parent, owners):
                continue
            for event in current["events"]:
                if (
                    handles_event(event)
                    and (not decisions_only or requires_parent(current, event))
                    and f"{identifier}:{event['id']}" not in receipts
                ):
                    notice = record(current, event, None)
                    if not _resolved(notice, current):
                        matched.append((notice, current))
    if decisions_only:
        latest = {}
        for notice, current in matched:
            target = notice["progression_id"], notice["pr"]
            previous = latest.get(target)
            if previous is None or previous[0]["event_id"] < notice["event_id"]:
                latest[target] = (notice, current)
        matched = list(latest.values())
    return sorted(
        (
            {
                **{
                    field: value
                    for field, value in display_event(notice).items()
                    if field != "owner"
                },
                "generation": row["generation"],
                "acknowledged": (
                    receipt_id(notice["progression_id"], notice["event_id"])
                    in row.get("progression_receipts", {})
                    or _resolved(notice, current)
                ),
            }
            for notice, current in matched
        ),
        key=lambda item: (
            item["created_at"] or 0,
            item["progression_id"],
            item["event_id"],
        ),
    )
