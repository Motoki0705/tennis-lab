"""Project persisted review events into the parent inbox."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from parent import notification_owners
from parent.state import Store

from . import blocker_resolution, progression_notify
from .merge_gate_impl import progression_ids, state_path
from .progression import (
    display_event,
    notification_acknowledged,
    read_progression_state,
)

FIELD = "progression_receipts"


@dataclass(frozen=True)
class Receipt:
    id: str
    finished_at: float
    received: bool
    event: dict[str, Any]
    actions: list[dict[str, Any]]

    def payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "status": "already_received" if self.received else "received",
            "event": self.event,
            "next_actions": self.actions,
        }


def available(
    store: Store,
    key: str,
    row: dict[str, Any],
    *,
    child: int | None,
    worker: str | None,
    result_id: str | None,
    review_run: str | None,
) -> Iterator[Receipt]:
    if worker not in {None, "primary"}:
        return
    repo, _, number = key.rpartition("#")
    parent = int(number)
    identifiers = progression_ids(row)
    if review_run is not None:
        if review_run not in identifiers:
            raise ValueError(
                "progression is not registered with this parent assignment"
            )
        identifiers = [review_run]
    if not identifiers:
        return
    owners = notification_owners.sources(row)
    for run in dict.fromkeys(identifiers):
        state = read_progression_state(state_path(store, run))
        if not progression_notify.matches_run(state, run, repo, parent, owners):
            continue
        for saved in state["events"]:
            shown = display_event(saved)
            if shown["kind"] not in progression_notify.KINDS | {"blockers_resolved"}:
                continue
            pr = saved.get("pr")
            targets = (
                list(state["targets"].values())
                if pr is None
                else [state["targets"][str(pr)]]
            )
            retired = all(t["stage"] in {"transferred", "withdrawn"} for t in targets)
            if child is not None and not any(child in t["issues"] for t in targets):
                continue
            identifier = progression_notify.receipt_id(run, saved["id"])
            received = identifier in row.get(FIELD, {})
            if result_id is not None:
                if identifier != result_id:
                    continue
            elif (
                received
                or notification_acknowledged(state, saved["id"], pr)
                or retired
                and shown["kind"] in {"blocker", "blocker_objection", "parent_wait"}
            ):
                continue
            archived = shown["kind"] == "blocker"
            kind = "parent_wait" if archived else shown["kind"]
            table = saved.get("blocker_responses")
            if table is None and archived:
                table = blocker_resolution.table(state, pr)
            args = {"parent": parent, "run_id": run}
            actions = [{"command": "merge-status", "arguments": args}]
            reverify = shown.get("reason") in {
                "blocker_head_changed",
                blocker_resolution.REVERIFICATION_REQUIRED,
            }
            if not retired and (
                archived or saved.get("resume_stage") == "blocker_wait" or reverify
            ):
                pending = [
                    {"pr": item["pr"], "id": item["finding"]["id"]}
                    for item in table or []
                    if state["targets"][str(item["pr"])]["stage"]
                    not in {"transferred", "withdrawn"}
                    and (
                        (item["response"] or {}).get("status")
                        not in blocker_resolution.RESOLVED
                        or reverify
                        and (item["response"] or {}).get("status") == "fixed"
                    )
                ]
                if pending or reverify:
                    actions.insert(
                        0,
                        {
                            "command": "merge-continue",
                            "arguments": args,
                            "required_input": {
                                "option": "--blocker-decisions",
                                "findings": pending,
                            },
                        },
                    )
            event = {
                "kind": kind,
                "id": identifier,
                "run_id": run,
                "event_id": saved["id"],
                "pr": pr,
                "reason": shown.get("reason"),
                "blocker_responses": table or [],
            }
            if "repair_usage" in saved:
                event["repair_usage"] = saved["repair_usage"]
            if kind == "completed":
                event["merges"] = [
                    {
                        "pr": t["number"],
                        "head": t.get("merge_head"),
                        "merge_commit": t.get("merge_commit"),
                        "issues": t["issues"],
                    }
                    for t in targets
                    if t["stage"] == "completed"
                ]
            if repair_actions := saved.get("next_actions"):
                actions = [
                    *repair_actions,
                    {"command": "merge-status", "arguments": args},
                ]
            yield Receipt(
                identifier, float(saved.get("at", 0)), received, event, actions
            )
