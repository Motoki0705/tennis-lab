"""Per-PR responses to the findings of one saved formal review."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from parent.policy import nonempty, number, object_value
from parent.worker_result import HEAD, validate_successful_verification

LIMIT = 3
RESOLVED = {"fixed", "withdrawn"}
PARENT_REQUIRED = {"objected", "needs_parent"}


def findings(review: dict[str, Any], pr: int) -> list[dict[str, Any]]:
    round_number = review["round"]
    prefix = "B" if round_number == 1 else f"R{round_number}-B"
    return [
        {"id": f"{prefix}{i}", **finding}
        for i, finding in enumerate(review.get("result", {}).get("blockers", []), 1)
        if pr in finding["prs"]
    ]


def initialize(state: dict[str, Any], *, archived: bool = False) -> None:
    review = state["review"]
    review["stage"] = "accepted"
    for key, target in state["targets"].items():
        if not findings(review, target["number"]):
            continue
        target["blocker_resolution"] = {
            "round": review["round"],
            "head": review["result"]
            .get("reviewed_heads", {})
            .get(key, target["head_sha"]),
            "responses": {},
        }
        if archived:
            target.update(
                stage="parent_wait",
                resume_stage="blocker_wait",
                reason="archived_blocker_wait",
            )
        else:
            target.update(stage="blocker_wait", next_poll=0)


def table(state: dict[str, Any], pr: int | None = None) -> list[dict[str, Any]]:
    result = []
    for target in state["targets"].values():
        n = target["number"]
        if pr is not None and n != pr:
            continue
        resolution = target.get("blocker_resolution", {})
        responses = resolution.get("responses", {})
        result.extend(
            {
                "pr": n,
                "finding": finding,
                "response": responses.get(finding["id"]),
            }
            for finding in findings(state["review"], n)
        )
    return result


def pending(review: dict[str, Any], target: dict[str, Any]) -> list[dict[str, Any]]:
    responses = target["blocker_resolution"]["responses"]
    return [
        row
        for row in findings(review, target["number"])
        if responses.get(row["id"], {}).get("status") not in RESOLVED
    ]


def active(state: dict[str, Any]) -> bool:
    return any(
        pending(state["review"], t)
        for t in state["targets"].values()
        if "blocker_resolution" in t
    )


def head(value: Any) -> str:
    if not isinstance(value, str) or not HEAD.fullmatch(value):
        raise ValueError("blocker resolution requires a full commit SHA")
    return value


def validate(state: dict[str, Any]) -> None:
    review = state["review"]
    for target in state["targets"].values():
        ids = {row["id"] for row in findings(review, target["number"])}
        resolution = target.get("blocker_resolution")
        if resolution is None:
            if (
                review["stage"] == "accepted"
                and ids
                and not review.get("blocker_continuation")
            ):
                raise ValueError("blocker resolution is missing for an affected PR")
            continue
        if resolution["round"] != review["round"] or not ids:
            raise ValueError("blocker resolution differs from its review")
        head(resolution["head"])
        responses = object_value(resolution["responses"])
        if not responses.keys() <= ids:
            raise ValueError("blocker response has no matching finding")
        for item in responses.values():
            status = item["status"]
            if status == "fixed":
                head(item["commit"])
                validate_successful_verification(item["verification"])
            elif status in PARENT_REQUIRED | {"withdrawn", "fix_requested"}:
                nonempty(item["reason"], "blocker resolution reason")
            else:
                raise ValueError("invalid blocker response status")
        if pending(review, target) and target.get(
            "resume_stage", target["stage"]
        ) not in {"blocker_wait", "repair_pending"}:
            raise ValueError("unresolved blockers cannot enter merge verification")


def decide(
    state: dict[str, Any],
    value: dict[str, Any],
    current_head: Callable[[int], str],
) -> list[int]:
    if (
        set(value) != {"schema_version", "decisions"}
        or type(value["schema_version"]) is not int
        or value["schema_version"] != 1
        or not isinstance(value["decisions"], list)
        or not value["decisions"]
    ):
        raise ValueError(
            "blocker decisions require a nonempty version 1 decisions array"
        )
    seen = set()
    observed = {}
    for item in value["decisions"]:
        row = object_value(item)
        pr = number(row.get("pr"))
        identifier = nonempty(row.get("id"), "blocker ID")
        reason = nonempty(row.get("reason"), "blocker decision reason")
        action = row.get("action")
        target = state["targets"].get(str(pr), {})
        if (
            target.get("stage") != "parent_wait"
            or target.get("resume_stage") != "blocker_wait"
            or "blocker_resolution" not in target
            or identifier not in {f["id"] for f in pending(state["review"], target)}
            or (pr, identifier) in seen
        ):
            raise ValueError(
                f"PR #{pr} {identifier} is not an unresolved, paused blocker"
            )
        seen.add((pr, identifier))
        resolution = target["blocker_resolution"]
        fields = {"pr", "id", "action", "reason"}
        if action == "confirm_fix" and set(row) == fields | {
            "head_sha",
            "verification",
        }:
            commit = head(row["head_sha"])
            if pr not in observed:
                observed[pr] = current_head(pr)
            baseline = (
                state["review"]["result"]
                .get("reviewed_heads", {})
                .get(str(pr), target["head_sha"])
            )
            if commit != observed[pr] or commit == baseline:
                raise ValueError(f"PR #{pr}: manual fix must match a new live PR HEAD")
            verification = row["verification"]
            validate_successful_verification(verification)
            resolution["head"] = commit
            response = {
                "status": "fixed",
                "commit": commit,
                "verification": verification,
                "reason": reason,
                "source": "parent",
            }
        elif action in ("withdraw", "request_fix") and set(row) == fields:
            response = {
                "status": "withdrawn" if action == "withdraw" else "fix_requested",
                "reason": reason,
                "source": "parent",
            }
        else:
            raise ValueError("invalid blocker decision fields or action")
        resolution["responses"][identifier] = response
    return sorted({pr for pr, _ in seen})
