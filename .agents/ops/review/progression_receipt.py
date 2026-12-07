"""Project persisted review events into the parent inbox."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from parent import notification_owners
from parent.guidance import action
from parent.state import Store

from . import blocker_resolution, progression_notify
from .merge_gate_impl import parked_operations, progression_ids, state_path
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
    decisions_only: bool = False,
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
    latest = row.get("latest_progression_id", identifiers[-1])
    ordered = list(
        dict.fromkeys(
            [*([latest] if latest in identifiers else []), *reversed(identifiers)]
        )
    )
    foreground = None
    owners = notification_owners.sources(row)
    for run in ordered:
        state = read_progression_state(state_path(store, run))
        if not progression_notify.matches_run(state, run, repo, parent, owners):
            continue
        if child is not None and not any(
            child in t["issues"] for t in state["targets"].values()
        ):
            continue
        if foreground is None and state["status"] != "withdrawn":
            foreground = run
        seen_decisions = set()
        for saved in reversed(state["events"]):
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
            live_decision = progression_notify.requires_parent(state, shown)
            acknowledged = notification_acknowledged(state, saved["id"], pr)
            if result_id is not None:
                if identifier != result_id:
                    continue
            elif live_decision and not acknowledged and pr not in seen_decisions:
                seen_decisions.add(pr)
                if received and not decisions_only:
                    continue
            elif not (
                not (decisions_only or received or acknowledged)
                and (
                    shown["kind"] == "completed"
                    and state["status"] == "completed"
                    and (review_run is not None or run == foreground)
                    or (shown["kind"] == "pr_withdrawn" and review_run is not None)
                    or (
                        shown["kind"] == "blockers_resolved"
                        and review_run is not None
                        and not retired
                        and state["status"] not in {"completed", "transferred"}
                    )
                )
            ):
                continue
            archived = shown["kind"] == "blocker"
            kind = "parent_wait" if archived else shown["kind"]
            table = saved.get("blocker_responses")
            if table is None and archived:
                table = blocker_resolution.table(state, pr)
            args = {"parent": parent, "run_id": run}
            actions = [action("merge-status", **args)]
            if kind == "blockers_resolved" and state["status"] in {"requested", "running"}:
                actions.insert(0, action("receive-worker", **args))
            reverify = shown.get("reason") in {
                "blocker_head_changed",
                blocker_resolution.REVERIFICATION_REQUIRED,
            }
            if (
                live_decision
                and not retired
                and (
                    archived
                    or any(t.get("resume_stage") == "blocker_wait" for t in targets)
                    or reverify
                )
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
                    decisions = [
                        {**item, "action": "", "reason": ""} for item in pending
                    ]
                    if reverify:
                        decisions = [
                            {
                                **item,
                                "action": "confirm_fix",
                                "reason": "",
                                "head_sha": "",
                                "verification": [],
                            }
                            for item in pending
                        ] or [
                            {
                                "pr": target["number"],
                                "action": "confirm_head",
                                "reason": "",
                                "head_sha": "",
                                "verification": [],
                            }
                            for target in targets
                            if target["stage"] == "parent_wait"
                        ]
                    actions.insert(
                        0,
                        {
                            "command": "merge-continue",
                            "arguments": args,
                            "required_input": {
                                "option": "--blocker-decisions",
                                "findings": pending,
                                "input": {
                                    "schema_version": 1,
                                    "decisions": decisions,
                                },
                                "fill": (
                                    "現在の完全なPR HEADと、そのHEADで成功した検証を記入する。"
                                    if reverify
                                    else "指摘ごとに withdraw または request_fix と、その理由を記入する。"
                                ),
                            },
                        },
                    )
            if live_decision and len(actions) == 1:
                reason = shown.get("reason") or ""
                operations = parked_operations(state, reason)
                first = operations[-1]
                if first == "merge-confirm":
                    actions.insert(
                        0,
                        action(
                            "merge-confirm",
                            prs=[t["number"] for t in targets],
                            parent=parent,
                        ),
                    )
                elif first == "merge-continue":
                    retry = next(
                        (
                            op
                            for op in operations
                            if op.startswith("merge-continue --retry-review ")
                        ),
                        None,
                    )
                    actions.append(
                        {
                            **action(
                                "merge-continue",
                                **args,
                                **(
                                    {"retry_review": state["review"]["round"]}
                                    if retry
                                    else {}
                                ),
                            ),
                            "required_input": {
                                "option": "--instruction-file",
                                "fill": "停止原因を解消した根拠と続行指示",
                            },
                        },
                    )
            if (
                live_decision
                and shown.get("reason") == "PR is no longer open"
                and pr is not None
            ):
                actions.insert(
                    0,
                    {
                        **action("merge-abandon", **args, pr=pr),
                        "required_input": {
                            "option": "--reason-file",
                            "fill": "PRをマージせずに閉じたことを確認し、取り下げ理由を記す。",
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
