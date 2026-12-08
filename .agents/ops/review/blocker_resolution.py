"""Per-PR responses to the findings of one saved formal review."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from parent.policy import nonempty, number, object_value
from parent.worker_result import HEAD, validate_successful_verification

LIMIT = 3
RESOLVED = {"fixed", "withdrawn"}
PARENT_REQUIRED = {"objected", "needs_parent"}
TERMINAL_STAGES = {"completed", "transferred", "withdrawn"}
GATE_STAGES = {"gate_wait", "dependency_wait"}
REVERIFICATION_REQUIRED = "blocker_reverification_required"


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
        if target["stage"] == "withdrawn":
            withdrawal = target["withdrawal"]
            if not withdrawal["blocker_responses"]:
                withdrawal["blocker_responses"] = [
                    {
                        "pr": target["number"],
                        "finding": finding,
                        "response": {
                            "status": "pr_withdrawn",
                            "source": "parent",
                            "reason": withdrawal["reason"],
                        },
                    }
                    for finding in findings(review, target["number"])
                ]
            continue
        if target["stage"] in TERMINAL_STAGES or not findings(review, target["number"]):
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
        if target["stage"] == "withdrawn":
            result.extend(target["withdrawal"]["blocker_responses"])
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
        if t["stage"] not in TERMINAL_STAGES and "blocker_resolution" in t
    )


def previous_fixes(
    review: dict[str, Any], target: dict[str, Any]
) -> list[dict[str, Any]]:
    responses = target.get("blocker_resolution", {}).get("responses", {})
    return [
        {**finding, "previous_fix": response}
        for finding in findings(review, target["number"])
        if (response := responses.get(finding["id"], {})).get("status") == "fixed"
    ]


def stale_fixes(responses: dict[str, Any], observed_head: str) -> list[str]:
    return sorted(
        identifier
        for identifier, response in responses.items()
        if response["status"] == "fixed" and response["commit"] != observed_head
    )


def head_error(target: dict[str, Any], observed_head: str) -> str | None:
    resolution = target.get("blocker_resolution")
    if resolution is None:
        return None
    if observed_head != resolution["head"]:
        return "blocker_head_changed"
    if stale_fixes(resolution["responses"], observed_head):
        return REVERIFICATION_REQUIRED
    return None


def head(value: Any) -> str:
    if not isinstance(value, str) or not HEAD.fullmatch(value):
        raise ValueError("blocker resolution requires a full commit SHA")
    return value


def validate(state: dict[str, Any]) -> None:
    review = state["review"]
    for target in state["targets"].values():
        if target["stage"] in TERMINAL_STAGES:
            # Manual merge confirmation retains the original findings and
            # responses as history. They no longer gate the remaining PRs.
            continue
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
    seen: set[tuple[int, str | None]] = set()
    observed: dict[int, str] = {}
    updates: dict[int, dict[str, Any]] = {}
    for item in value["decisions"]:
        row = object_value(item)
        pr = number(row.get("pr"))
        reason = nonempty(row.get("reason"), "blocker decision reason")
        action = row.get("action")
        identifier = (
            None if action == "confirm_head" else nonempty(row.get("id"), "blocker ID")
        )
        target = state["targets"].get(str(pr), {})
        stage = target.get("resume_stage")
        if (
            target.get("stage") != "parent_wait"
            or stage not in GATE_STAGES | {"blocker_wait"}
            or "blocker_resolution" not in target
            or (pr, identifier) in seen
        ):
            raise ValueError(
                f"PR #{pr} has no paused blocker or merge gate for this decision"
            )
        seen.add((pr, identifier))
        resolution = target["blocker_resolution"]
        proposed = updates.setdefault(
            pr, {**resolution, "responses": resolution["responses"].copy()}
        )
        response = resolution["responses"].get(identifier, {})
        already_fixed = response.get("status") == "fixed"
        unresolved = stage == "blocker_wait" and any(
            f["id"] == identifier for f in pending(state["review"], target)
        )
        common = {"pr", "action", "reason"}
        fields = common if identifier is None else common | {"id"}
        if action in ("confirm_fix", "confirm_head") and set(row) == fields | {
            "head_sha",
            "verification",
        }:
            if action == "confirm_fix" and not (unresolved or already_fixed):
                raise ValueError(f"PR #{pr} {identifier}: no fix to confirm")
            if action == "confirm_head" and (
                stage not in GATE_STAGES
                or any(r["status"] == "fixed" for r in resolution["responses"].values())
            ):
                raise ValueError(
                    f"PR #{pr}: use confirm_fix for each previously fixed blocker"
                )
            commit = head(row["head_sha"])
            if pr not in observed:
                observed[pr] = current_head(pr)
            baseline = (
                state["review"]["result"]
                .get("reviewed_heads", {})
                .get(str(pr), target["head_sha"])
            )
            if commit != observed[pr] or (unresolved and commit == baseline):
                raise ValueError(
                    f"PR #{pr}: manual verification must match the live PR HEAD"
                )
            verification = row["verification"]
            validate_successful_verification(verification)
            proposed["head"] = commit
            if identifier is None:
                # The continuation's decision record retains verification for
                # a gate with only withdrawn findings.
                continue
            response = {
                "status": "fixed",
                "commit": commit,
                "verification": verification,
                "reason": reason,
                "source": "parent",
            }
        elif (
            unresolved and action in ("withdraw", "request_fix") and set(row) == fields
        ):
            response = {
                "status": "withdrawn" if action == "withdraw" else "fix_requested",
                "reason": reason,
                "source": "parent",
            }
        else:
            raise ValueError("invalid blocker decision fields or action")
        proposed["responses"][identifier] = response
    for pr, proposed in updates.items():
        if pr in observed and (
            missing := stale_fixes(proposed["responses"], proposed["head"])
        ):
            raise ValueError(
                f"PR #{pr}: confirm_fix requires verification at the new HEAD for {', '.join(missing)}"
            )
    for pr, proposed in updates.items():
        state["targets"][str(pr)]["blocker_resolution"] = proposed
    return sorted(updates)
