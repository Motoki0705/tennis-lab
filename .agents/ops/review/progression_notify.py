"""Durable manual-parent notifications and receiver routing for progression events."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from board import parent_bells
from board.parent_bells import delivery as delivery
from herdr_labels.coordination import owner_token
from lib.identity import PARENT_ENGINES
from lib.ops_review.progression import read
from lib.review_settings import run_id
from parent.policy import digest, number
from parent.state import Store

KINDS = {"major", "parent_wait", "completed", "publication_warning"}
# Controller reasons can include local exceptions or agent-written text. Only
# fixed reasons and the fixed part of structured diagnostics cross this boundary.
PUBLIC_REASONS = {
    "auto_merge_disabled",
    "checkout_interrupted",
    "ci_timeout",
    "conflict",
    "creating_worker_changed",
    "draft",
    "issue_not_completed",
    "knowledge CI timeout",
    "knowledge PR HEAD changed; confirm new evidence",
    "knowledge merge result changed",
    "major findings require parent instruction",
    "mergeability_unknown",
    "needs-human",
    "observation_failed",
    "previous major findings require explicit continuation",
    "PR merged outside this progression",
    "PR is no longer open",
    "recovery_required",
    "repair_capacity_deferred",
    "repair_failed",
    "repair_limit",
    "review result is saved; display publication failed",
    "review_capacity_deferred",
    "review_failed",
    "target_stopped",
}


def record(state: dict[str, Any], event: dict[str, Any], at: float) -> dict[str, Any]:
    reason = event.get("reason")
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
    if notice["delivery"]["engine"] == "agy":
        return "awaiting_hook"
    parent, generation = notice["parent_issue"], notice["generation"]
    identifier, event_id = notice["progression_id"], notice["event_id"]
    pr = "" if notice["pr"] is None else f" PR #{notice['pr']}"
    reason = f" ({notice['reason']})" if notice["reason"] else ""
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
            f" {notice['kind']}{reason}: parent --parent {parent}"
            f" merge-status --run-id {identifier}"
        ),
        source="tennis-merge-progression",
    )


def _resolved(notice: dict[str, Any], state: dict[str, Any]) -> bool:
    kind, pr = notice["kind"], notice["pr"]
    status: str = state["status"]
    acknowledgements = state.get("notification_acknowledgements", {})
    if (
        notice["acknowledged"]
        or notice["event_id"]
        <= acknowledgements.get("run" if pr is None else str(pr), 0)
        or status == "transferred"
    ):
        return True
    if kind == "major":
        review_stage: str = state["review"]["stage"]
        return review_stage != "parent_wait"
    if kind == "completed":
        return status != "completed"
    if kind == "parent_wait":
        stage: str | None = state["targets"].get(str(pr), {}).get("stage")
        return stage == "transferred" or (
            stage != "parent_wait" and status != "parent_wait"
        )
    return False


def notifications(
    store: Store, row: dict[str, Any], *, state: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Project current-owner notices and acknowledgements without writing state."""
    if row.get("status") != "active" or row.get("dispatch"):
        return []
    owner, generation = owner_token(row["session"]), row["generation"]
    states = {} if state is None else {state["id"]: state}
    result = []
    for notice in row.get("progression_notifications", {}).values():
        if notice.get("owner") != owner or notice.get("generation") != generation:
            continue  # Includes legacy dispatcher events without a manual owner.
        identifier = notice["progression_id"]
        if state is not None and identifier != state["id"]:
            continue
        if identifier not in states:
            try:
                states[identifier] = read(
                    store.directory / "progressions" / run_id(identifier) / "state.json"
                )
            except (OSError, ValueError):
                raise ValueError(
                    "progression notification state is unavailable"
                ) from None
        current = states[identifier]
        if (
            current["id"] != identifier
            or current["owner"] != row["session"]
            or current["generation"] != generation
            or current["request"]["repo"].casefold() != notice["repo"]
            or current["request"]["parent_issue"] != notice["parent_issue"]
        ):
            continue
        events, event_id = current["events"], notice["event_id"]
        if 1 <= event_id <= len(events) and all(
            events[event_id - 1][field] == notice[key]
            for field, key in (("id", "event_id"), ("kind", "kind"), ("pr", "pr"))
        ):
            result.append({**notice, "acknowledged": _resolved(notice, current)})
    return sorted(
        result,
        key=lambda item: (item["created_at"], item["progression_id"], item["event_id"]),
    )
