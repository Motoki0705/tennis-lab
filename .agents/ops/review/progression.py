"""Durable automatic progression. External effects are supplied by the backend.

Only the controller lock is held while running; this module never holds the
parent registry lock. An intent is durable before each non-repeatable effect.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Protocol

from issues.cli import GitHubHTTPError, GitHubTransportError, repo_name
from lib.d_capacity import CapacityError
from lib.ops_review.parent_review_policy import saved_result
from lib.review_settings import run_id, validate_selection
from lib.state_files import read_observed_text
from parent.execution import validate_authorization
from parent.github import GitHubWriteError
from parent.policy import nonempty, number, object_value
from parent.state import RegistryConflict, Store, unique_object

from . import blocker_resolution

POLL_SECONDS = 60
REPAIR_LIMIT = 3
VERIFICATION_RESUME_LIMIT = 6
MERGEABILITY_UNKNOWN = "mergeability_unknown"
MERGEABILITY_DELAYS = (5, 10, 15, 30, 30, 60)
GITHUB_RETRY_DELAYS = (10, 20, 40, 60, 60)
REPAIR_REGISTRY_DELAYS = (0.1, 0.2, 0.4)
REPAIR_NOT_RESERVED = "repair launch failed before its reservation; no runtime started"
# Older controllers serialized this pre-launch contention as a parent request.
LEGACY_REGISTRY_REFUSAL = "parent registry changed or could not be revalidated; retry the command in a new transaction"
REPAIR_LIMIT_REASONS = {
    "repair_limit",
    "blocker_repair_limit",
    "repair_verification_resume_limit",
}
TERMINAL_STATUSES = {"completed", "transferred", "withdrawn"}
# Knowledge PRs observe GitHub closing their issues after the merge.
ISSUE_CLOSE_TIMEOUT = 6 * 3600
KNOWLEDGE_MERGE = "knowledge_merge"
REBOUND_HEAD_CHANGED = "PR HEAD changed after rebind; use merge-rebind"
REBOUND_COMPARISON_CHANGED = (
    "PR comparison changed or is unavailable after rebind; use merge-rebind"
)
BLOCKER_REASON = "blocker findings require parent instruction"
PRIOR_BLOCKER_REASON = "previous blocker findings require explicit continuation"
INACTIVE_STAGES = {"parent_wait"} | blocker_resolution.TERMINAL_STAGES
ACTIVE_STAGES = {
    "blocker_wait",
    "gate_wait",
    "dependency_wait",
    "repair_pending",
    "merge_pending",
    "post_merge_wait",
}


def terminal_status(targets: Iterable[dict[str, Any]]) -> str | None:
    stages = {t["stage"] for t in targets}
    if not stages <= blocker_resolution.TERMINAL_STAGES:
        return None
    if "withdrawn" in stages and "completed" not in stages:
        return "withdrawn"
    return "completed"


def repair_unstarted(attempt: dict[str, Any]) -> bool:
    report = attempt.get("report", {})
    return (
        report.get("not_started") is True
        or (
            report.get("outcome") == "failed"
            and report.get("reason") == REPAIR_NOT_RESERVED
        )
        or (
            report.get("outcome") == "needs_parent"
            and report.get("parent_request") == LEGACY_REGISTRY_REFUSAL
        )
    )


def repair_usage(attempts: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts = dict(
        repairs=0, not_started=0, verification_waits=0, verification_resumes=0
    )
    for attempt in attempts:
        if repair_unstarted(attempt):
            counts["not_started"] += 1
        elif "wait_result" in attempt.get("details", {}):
            counts["verification_resumes"] += 1
        else:
            counts["repairs"] += 1
        if attempt.get("report", {}).get("wait"):
            counts["verification_waits"] += 1
    return counts


def repair_budget_key(round_number: int | None) -> str:
    return "gate" if round_number is None else str(round_number)


def repair_attempts(
    target: dict[str, Any], round_number: int | None, *, current_budget: bool = False
) -> list[dict[str, Any]]:
    start = (
        target.get("repair_budget_starts", {}).get(repair_budget_key(round_number), 0)
        if current_budget
        else 0
    )
    return [
        attempt
        for attempt in target["attempts"][start:]
        if attempt.get("details", {}).get("blocker_round") == round_number
    ]


def waiting_attempt(attempts: list[dict[str, Any]]) -> dict[str, Any] | None:
    latest = next((a for a in reversed(attempts) if not repair_unstarted(a)), {})
    if latest.get("report", {}).get("wait") and not latest.get("wait_rejected"):
        return latest
    return None


class RateWait(Exception):
    def __init__(self, resume_at: float, reason: str) -> None:
        super().__init__(reason)
        self.resume_at = resume_at


class RetryReviewPublication(Exception):
    """The saved review is ready and its GitHub display can be retried."""


class MergeHold(ValueError):
    def __init__(self, reason: str, *, retry: bool = False) -> None:
        super().__init__(reason)
        self.retry = retry


def is_transient_read(error: Exception) -> bool:
    return isinstance(error, (GitHubTransportError, RegistryConflict)) or (
        isinstance(error, GitHubHTTPError) and error.status in {500, 502, 503, 504}
    )


class Backend(Protocol):
    def local(self, state: dict[str, Any]) -> str | None: ...
    def review(self, state: dict[str, Any], directory: Path) -> dict[str, Any]: ...
    def pr(self, number: int) -> dict[str, Any]: ...
    def shape(self, target: dict[str, Any], pr: dict[str, Any]) -> str | None: ...
    def rebound_comparison_error(
        self, target: dict[str, Any], pr: dict[str, Any]
    ) -> str | None: ...
    def rebound_snapshot(
        self, target: dict[str, Any], pr: dict[str, Any], *, head: str
    ) -> dict[str, Any]: ...
    def human(self, state: dict[str, Any], target: dict[str, Any]) -> str | None: ...
    def dependency(self, target: dict[str, Any]) -> bool: ...
    def repair(
        self, state: dict[str, Any], target: dict[str, Any], attempt: dict[str, Any]
    ) -> dict[str, Any]: ...
    def recover_repair(
        self, state: dict[str, Any], target: dict[str, Any], attempt: dict[str, Any]
    ) -> dict[str, Any] | None: ...
    def repair_wait(
        self, target: dict[str, Any], attempt: dict[str, Any]
    ) -> dict[str, Any] | None: ...
    def merge(self, target: dict[str, Any], head: str) -> None: ...
    def issues_completed(self, target: dict[str, Any]) -> bool: ...
    def knowledge_verify(self, pr: dict[str, Any]) -> dict[str, Any]: ...
    def merge_knowledge(
        self,
        state: dict[str, Any],
        target: dict[str, Any],
        verification: dict[str, Any],
        record_intent: Callable[[str, str], None],
    ) -> None: ...
    def confirm_knowledge(self, target: dict[str, Any], pr: dict[str, Any]) -> None: ...
    def issue_states(self, issues: list[int]) -> dict[str, Any]: ...
    def changes(self, state: dict[str, Any]) -> dict[str, Any]: ...
    def notification_changes(
        self, state: dict[str, Any], pr: int | None
    ) -> dict[str, Any]: ...
    def notify(self, state: dict[str, Any], event: dict[str, Any]) -> None: ...
    def kick_runtime_update(self) -> dict[str, Any]: ...


def read(path: Path) -> dict[str, Any]:
    value = json.loads(read_observed_text(path), object_pairs_hook=unique_object)
    if not isinstance(value, dict):
        raise ValueError("progression state must be an object")
    return value


def read_progression_state(path: Path) -> dict[str, Any]:
    """Load v1 progression state and normalize archived stages and review results."""
    state = read(path)
    version = state.get("schema_version")
    request = state.get("request")
    targets = state.get("targets")
    if (
        type(version) is not int
        or version != 1
        or not isinstance(request, dict)
        or request.get("kind") == "post_merge_confirmation"
        or not isinstance(targets, dict)
    ):
        return state

    for target in targets.values():
        if not isinstance(target, dict):
            continue
        field = "resume_stage" if target.get("stage") == "parent_wait" else "stage"
        if target.get(field) == "ci_wait":
            # Preserve the CI observations as history. The current gate will
            # observe the PR again when the owning parent continues the run.
            target[field] = "gate_wait"
            target["stage_migration"] = {
                "field": field,
                "from": "ci_wait",
                "to": "gate_wait",
            }
    _decode_review(_object(state, "review"))
    review = state["review"]
    if (
        state.get("status") not in blocker_resolution.TERMINAL_STAGES
        and review["stage"] == "parent_wait"
        and review.get("result", {}).get("blockers")
    ):
        blocker_resolution.initialize(state, archived=True)
    if "review_history" in state:
        for previous in _list(state, "review_history"):
            _decode_review(object_value(previous))
    return state


def save(path: Path, value: dict[str, Any]) -> None:
    Store.write_json(path, value)


def display_event(event: dict[str, Any]) -> dict[str, Any]:
    # Keep archived event identities intact for matching notification receipts.
    if event["kind"] != "major":
        return event
    return {
        **event,
        "kind": "blocker",
        "reason": {
            "major findings require parent instruction": BLOCKER_REASON,
            "previous major findings require explicit continuation": PRIOR_BLOCKER_REASON,
        }.get(event.get("reason"), event.get("reason")),
    }


def notification_acknowledged(
    state: dict[str, Any], event_id: int, pr: int | None
) -> bool:
    cursor = state.get("notification_acknowledgements", {}).get(
        "run" if pr is None else str(pr), 0
    )
    return bool(event_id <= cursor)


def review_attempt(execution_path: Path) -> int:
    attempt = read(execution_path).get("attempt", 0)
    if type(attempt) is not int or attempt < 0:
        raise ValueError("invalid saved review launch attempt")
    return attempt


def review_launch_directory(review_dir: Path, attempt: int) -> Path:
    return review_dir / "launches" / str(attempt) if attempt else review_dir


def new_state(
    request: dict[str, Any], *, owner: str, generation: int
) -> dict[str, Any]:
    if request.get("schema_version") != 4 or not request.get("prs"):
        raise ValueError("automatic progression requires a nonempty version 4 request")
    knowledge = request.get("kind") == KNOWLEDGE_MERGE
    return {
        "schema_version": 1,
        "id": request["review_run_id"],
        "request": copy.deepcopy(request),
        "owner": owner,
        "generation": generation,
        "status": "requested",
        "review": {"stage": "not_required", "round": 0}
        if knowledge
        else {"stage": "requested", "round": 1},
        "targets": {
            str(p["number"]): {
                **copy.deepcopy(p),
                "stage": "gate_wait",
                "attempts": [],
                "next_poll": 0,
                "observed_head": None,
            }
            for p in request["prs"]
        },
        "decisions": [],
        "events": [],
    }


def _object(record: dict[str, Any], key: str) -> dict[str, Any]:
    value = record.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"progression {key} must be an object")
    return value


def _list(record: dict[str, Any], key: str) -> list[Any]:
    value = record.get(key)
    if not isinstance(value, list):
        raise ValueError(f"progression {key} must be a list")
    return value


def progression_subject(state: dict[str, Any]) -> tuple[str, int]:
    request = _object(state, "request")
    repo = repo_name(request.get("repo"))
    parent = number(request.get("parent_issue"))
    return repo, parent


def review_targets(
    state: dict[str, Any], *, include_withdrawn: bool = False
) -> list[dict[str, Any]]:
    prs = [
        pr
        for pr in state["request"]["prs"]
        if include_withdrawn
        or state["targets"][str(pr["number"])]["stage"] != "withdrawn"
    ]
    bound = state["review"].get("rebind_heads")
    return prs if bound is None else [p for p in prs if str(p["number"]) in bound]


def _decode_review(review: dict[str, Any]) -> None:
    if "result" in review:
        review["result"] = saved_result(_object(review, "result"))
    if "major_repaired" in review:
        if "blocker_continuation" in review:
            raise ValueError("duplicate review continuation evidence")
        review["blocker_continuation"] = review.pop("major_repaired")


def _validate_review(review: dict[str, Any]) -> None:
    if review.get("stage") not in (
        "requested", "running", "accepted", "parent_wait", "not_required",
    ):
        raise ValueError("unknown review stage")
    if type(review.get("round")) is not int or review["round"] < 0:
        raise ValueError("invalid review round")
    if "next_poll" in review and (
        type(review["next_poll"]) not in (int, float)
        or not math.isfinite(review["next_poll"])
    ):
        raise ValueError("invalid review next_poll")
    retries = review.get("publication_retries", 0)
    if type(retries) is not int or retries < 0:
        raise ValueError("invalid review publication retries")
    if review["stage"] == "accepted":
        _object(review, "result")
    if "blocker_continuation" in review:
        nonempty(review["blocker_continuation"], "blocker continuation")
    if "changes" in review:
        _object(review, "changes")
    if "rebind_heads" in review:
        for pr, sha in _object(review, "rebind_heads").items():
            number(int(pr))
            nonempty(sha, "rebound review head")


def validate_state(state: dict[str, Any]) -> bool:
    """Validate the fields used by the progression engine itself."""
    if type(state.get("schema_version")) is not int or state["schema_version"] != 1:
        raise ValueError("unknown progression state version")
    request = _object(state, "request")
    targets = _object(state, "targets")
    review = _object(state, "review")
    numbers = [number(object_value(pr).get("number")) for pr in _list(request, "prs")]
    if (
        not numbers
        or len(numbers) != len(set(numbers))
        or set(targets) != {str(n) for n in numbers}
    ):
        raise ValueError("progression targets differ from request")
    binding = state.get("review_basis_round", 1)
    if type(binding) is not int or binding < 1:
        raise ValueError("unknown review binding round")
    if "rebind_heads" in review and (
        not review["rebind_heads"]
        or not review["rebind_heads"].keys() <= targets.keys()
        or binding > review["round"]
    ):
        raise ValueError("rebound review targets differ from progression")
    if (
        state.get("status")
        not in {"requested", "running", "parent_wait"} | TERMINAL_STATUSES
    ):
        raise ValueError("unknown progression status")
    _validate_review(review)
    if "review_history" in state:
        for previous in _list(state, "review_history"):
            _validate_review(object_value(previous))
    for event in _list(state, "events"):
        event = object_value(event)
        number(event.get("id"))
        nonempty(event.get("kind"), "progression event kind")
        if type(event.get("delivered")) is not bool:
            raise ValueError("progression event delivery status must be a boolean")
    _list(state, "decisions")
    knowledge = request.get("kind") == KNOWLEDGE_MERGE
    confirmation = request.get("kind") == "post_merge_confirmation"
    for n, value in targets.items():
        target = object_value(value)
        stage = target.get("stage")
        if (
            str(number(target.get("number"))) != n
            or not isinstance(stage, str)
            or stage not in ACTIVE_STAGES | INACTIVE_STAGES
            or (
                stage == "transferred"
                and not (knowledge or target.get("transferred_to"))
            )
        ):
            raise ValueError("unknown progression target or stage")
        nonempty(target.get("head_sha"), "target head SHA")
        effective_stage = stage
        if stage == "parent_wait":
            effective_stage = target.get("resume_stage")
            if not isinstance(effective_stage, str) or effective_stage not in ACTIVE_STAGES:
                raise ValueError("invalid progression target resume_stage")
        for issue in _list(target, "issues"):
            number(issue)
        attempts = _list(target, "attempts")
        for start in object_value(target.get("repair_budget_starts", {})).values():
            if type(start) is not int or not 0 <= start <= len(attempts):
                raise ValueError("invalid repair budget start")
        if stage == "withdrawn":
            withdrawal = _object(target, "withdrawal")
            nonempty(withdrawal.get("reason"), "PR withdrawal reason")
            blocker_resolution.head(withdrawal.get("head"))
            _list(withdrawal, "blocker_responses")
        for attempt in attempts:
            nonempty(object_value(attempt).get("id"), "repair attempt ID")
            retries = attempt.get("registry_retries", 0)
            if type(retries) is not int or not 0 <= retries <= len(
                REPAIR_REGISTRY_DELAYS
            ):
                raise ValueError("invalid repair registry retry count")
        if effective_stage == "repair_pending" and not attempts:
            raise ValueError("pending repair is missing its attempt record")
        if effective_stage == "merge_pending":
            nonempty(target.get("merge_head"), "pending merge head")
        if "observed_head" in target and (
            target["observed_head"] is not None
            and not isinstance(target["observed_head"], str)
        ):
            raise ValueError("invalid progression target observed_head")
        stamp = target.get("next_poll")
        if type(stamp) not in (int, float) or not math.isfinite(stamp):
            raise ValueError("invalid progression target next_poll")
        if confirmation and effective_stage not in {"post_merge_wait", "completed"}:
            raise ValueError("confirmation cannot authorize review, repair or merge")
        if knowledge and (stage == "repair_pending" or target["attempts"]):
            raise ValueError("knowledge merge forbids repair runs")
    if (review["stage"] == "not_required") != (confirmation or knowledge):
        raise ValueError("unexpected review omission")
    if knowledge:
        nonempty(request.get("evidence"), "knowledge evidence")
    elif not confirmation:
        blocker_resolution.validate(state)
    return knowledge


def read_controller_state(path: Path) -> dict[str, Any]:
    """Read the persisted engine and backend inputs without opening any locks."""
    state = read_progression_state(path)
    validate_state(state)
    _, parent = progression_subject(state)
    request = state["request"]
    if request.get("schema_version") != 4:
        raise ValueError("unknown progression request version")
    identifier = run_id(state.get("id"))
    if request.get("review_run_id") != identifier or not identifier.startswith(f"parent-{parent}-"):
        raise ValueError("progression ID differs from request")
    nonempty(state.get("owner"), "progression owner")
    number(state.get("generation"))
    if not Path(nonempty(state.get("checkout"), "progression checkout")).is_absolute():
        raise ValueError("progression checkout must be absolute")
    options = _object(state, "options")
    timeout = options.get("agent_timeout", 1800)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("invalid progression agent_timeout")
    if options.get("agent_exec") is not None:
        nonempty(options["agent_exec"], "progression agent_exec")
    validate_authorization(request.get("authorization"))
    formal = request.get("kind") not in (KNOWLEDGE_MERGE, "post_merge_confirmation")
    if formal:
        selection = validate_selection(request.get("review_selection"))
        if selection["kind"] != "run":
            raise ValueError("formal progression requires a run review selection")
        nonempty(request.get("instruction"), "review instruction")
    for pr in request["prs"]:
        target = state["targets"][str(pr["number"])]
        for row in (pr, target):
            for key in ("branch", "base_ref", "head_sha"):
                nonempty(row.get(key), f"progression PR {key}")
            for issue in _list(row, "issues"):
                number(issue)
            for dependency in _list(row, "dependencies"):
                dependency = object_value(dependency)
                number(dependency.get("issue"))
                if formal:
                    for number_value in _list(dependency, "prs"):
                        number(number_value)
            if "worker" not in row:
                raise ValueError("missing progression PR worker")
            if row["worker"] is not None:
                worker = _object(row, "worker")
                if worker.get("kind") not in ("dispatcher", "manual"):
                    raise ValueError("invalid progression worker kind")
                number(worker.get("child"))
                nonempty(worker.get("delegation_id"), "progression worker delegation ID")
                if worker["kind"] == "dispatcher":
                    nonempty(worker.get("progression_id"), "worker progression ID")
                    nonempty(options.get("dispatcher_state_dir"), "dispatcher_state_dir")
    return state


class Engine:
    def __init__(
        self,
        path: Path,
        backend: Backend,
        *,
        state: dict[str, Any] | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.path, self.backend, self.clock, self.sleep = path, backend, clock, sleep
        self.state = read_progression_state(path) if state is None else state
        self.knowledge = validate_state(self.state)

    def save(self) -> None:
        save(self.path, self.state)

    def emit(
        self,
        kind: str,
        *,
        pr: int | None = None,
        reason: str | None = None,
        next_actions: list[dict[str, Any]] | None = None,
    ) -> None:
        self._record_event(
            kind,
            pr,
            reason,
            self.backend.notification_changes(self.state, pr),
            next_actions=next_actions,
        )
        self.save()
        self.deliver()

    def _record_event(
        self,
        kind: str,
        pr: int | None,
        reason: str | None,
        changes: dict[str, Any],
        *,
        next_actions: list[dict[str, Any]] | None = None,
        delivered: bool = False,
    ) -> None:
        event = {
            "id": len(self.state["events"]) + 1,
            "kind": kind,
            "pr": pr,
            "reason": reason,
            "delivered": delivered,
            "changes": changes,
            "at": self.clock(),
        }
        if next_actions:
            event["next_actions"] = next_actions
        if kind in {
            "blocker_objection",
            "blockers_resolved",
            "parent_wait",
            "completed",
            "pr_withdrawn",
        } and (table := blocker_resolution.table(self.state, pr)):
            event["blocker_responses"] = table
        if kind in {"parent_wait", "blocker_objection"} and pr is not None:
            event["resume_stage"] = self.state["targets"][str(pr)].get("resume_stage")
            if reason in REPAIR_LIMIT_REASONS:
                event["repair_usage"] = self.state["targets"][str(pr)][
                    "repair_usage_at_limit"
                ]
        self.state["events"].append(event)

    def deliver(self) -> None:
        for event in self.state["events"]:
            if not event["delivered"]:
                # Backend delivery is keyed by (progression ID, event ID).
                if not notification_acknowledged(
                    self.state, event["id"], event.get("pr")
                ):
                    self.backend.notify(self.state, event)
                event["delivered"] = True
                self.save()

    def pause(
        self,
        target: dict[str, Any],
        reason: str,
        *,
        resume: str | None = None,
        kind: str = "parent_wait",
        next_actions: list[dict[str, Any]] | None = None,
    ) -> None:
        target.update(
            resume_stage=resume or target["stage"], stage="parent_wait", reason=reason
        )
        if all(t["stage"] in INACTIVE_STAGES for t in self.state["targets"].values()):
            self.state["status"] = "parent_wait"
        self.emit(kind, pr=target["number"], reason=reason, next_actions=next_actions)

    def block_start(self, pr: int | None, reason: str) -> None:
        if self.state["status"] in TERMINAL_STATUSES:
            return
        # No step ran. Preserve each active stage for an explicit continuation
        # and leave already-paused peers and completed targets as they were.
        self._park_active_targets(reason)
        self.emit("parent_wait", pr=pr, reason=reason)

    def withdraw(
        self, target: dict[str, Any], reason: str, head: str, generation: int
    ) -> None:
        pr = target["number"]
        responses = blocker_resolution.table(self.state, pr)
        for row in responses:
            if (row["response"] or {}).get("status") not in blocker_resolution.RESOLVED:
                row["response"] = {
                    "status": "pr_withdrawn",
                    "source": "parent",
                    "reason": reason,
                }
        target.pop("resume_stage", None)
        target.update(
            stage="withdrawn",
            observed_head=head,
            reason="PR withdrawn",
            withdrawal={
                "reason": reason,
                "head": head,
                "generation": generation,
                "blocker_responses": responses,
            },
        )
        self.state["status"] = (
            terminal_status(self.state["targets"].values()) or "parent_wait"
        )
        # Acknowledge earlier notices for this PR. The withdrawal itself can be
        # read from merge-status or received as a new event.
        self.state.setdefault("notification_acknowledgements", {})[str(pr)] = len(
            self.state["events"]
        )
        self._record_event("pr_withdrawn", pr, reason, {}, delivered=True)
        if self.state["status"] == "completed":
            self._record_event("completed", None, None, {}, delivered=True)
        self.save()

    def _park_active_targets(self, reason: str) -> None:
        for target in self.state["targets"].values():
            if target["stage"] not in INACTIVE_STAGES:
                target.update(
                    resume_stage=target["stage"], stage="parent_wait", reason=reason
                )
        self.state["status"] = "parent_wait"

    def _wait(self, delay: float) -> None:
        self.sleep(min(POLL_SECONDS, delay))

    def continue_run(
        self,
        evidence: str,
        *,
        prs: list[int] | None = None,
        prepare: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if not evidence.strip():
            raise ValueError("continuation requires the parent's instruction")
        if self.state["status"] == "transferred":
            raise ValueError("knowledge merge targets transferred to formal review")
        if self.state["status"] == "withdrawn":
            raise ValueError(
                "all remaining PRs were withdrawn; inspect the saved run with merge-status"
            )
        if prs is not None:
            selected = {str(n) for n in prs}
            if (
                not selected
                or len(selected) != len(prs)
                or not selected <= self.state["targets"].keys()
                or any(
                    self.state["targets"][n]["stage"] != "parent_wait" for n in selected
                )
            ):
                raise ValueError("--prs must select unique PRs awaiting the parent")
        reason = self.backend.local(self.state)
        if reason:
            raise ValueError(reason)
        if prepare is not None:
            prepare(self.state)
        self.state["decisions"].append(
            {
                "instruction": evidence,
                "prs": prs,
                "changes": self.backend.changes(self.state),
            }
        )
        review = self.state["review"]
        if review["stage"] == "parent_wait":
            # A normal continuation re-enters the same round. A retry has
            # already reserved a new round in prepare().
            review.update(stage="running")
            review.pop("publication_retries", None)
        # Advance the notice cursors in the same write as the continuation.
        # A partial continuation leaves other PRs' notices unacknowledged.
        events = self.state["events"]
        seen = events[-1]["id"] if events else 0
        acknowledgements = self.state.setdefault("notification_acknowledgements", {})
        acknowledgements["run"] = seen
        for target in self.state["targets"].values():
            if prs is not None and target["number"] not in prs:
                continue
            acknowledgements[str(target["number"])] = seen
            if target["stage"] == "parent_wait":
                target["stage"] = target.pop("resume_stage")
                reason = target.pop("reason", None)
                if reason in REPAIR_LIMIT_REASONS:
                    round_number = (
                        target["blocker_resolution"]["round"]
                        if target["stage"] == "blocker_wait"
                        else target["attempts"][-1]["details"].get("blocker_round")
                        if target["stage"] == "repair_pending"
                        else None
                    )
                    target.setdefault("repair_budget_starts", {})[
                        repair_budget_key(round_number)
                    ] = len(target["attempts"])
                if reason == MERGEABILITY_UNKNOWN:
                    target.pop("mergeability_retries", None)
                elif reason == "observation_failed":
                    target.pop("transient_error", None)
                target["next_poll"] = 0
        self.state["status"] = "running"
        self.state.pop("checkout_interrupted", None)
        self.save()

    def run(self) -> dict[str, Any]:
        if self.state["status"] in {"transferred", "withdrawn"}:
            return self.state
        self.deliver()
        # checkout_interrupted was persisted by pre-tl controllers; it waits
        # for the parent's continuation like before.
        if self.state["status"] == "completed" or self.state.get(
            "checkout_interrupted"
        ):
            return self.state
        review = self.state["review"]
        if review["stage"] in {"requested", "running"} and self.state.get(
            "review_history"
        ):
            directory = self.path.parent / f"review-{review['round']}"
            if not (directory / "execution.json").exists():
                prior = self.state["review_history"][-1]
                if prior["round"] >= self.state.get(
                    "review_basis_round", 1
                ) and prior.get("result", {}).get("blockers"):
                    review = self.state["review"] = copy.deepcopy(prior)
                    self.state["status"] = "parent_wait"
                    if review["stage"] == "parent_wait":
                        blocker_resolution.initialize(self.state, archived=True)
                    self.emit("parent_wait", reason="archived_blocker_wait")
                    return self.state
        while review["stage"] in {"requested", "running"}:
            if (delay := review.get("next_poll", 0) - self.clock()) > 0:
                self._wait(delay)
                continue
            try:
                reason = self.backend.local(self.state)
                if reason:
                    self.state["status"] = "parent_wait"
                    self.emit("parent_wait", reason=reason)
                    return self.state
                for entry in review_targets(self.state):
                    target = self.state["targets"][str(entry["number"])]
                    reason = self.backend.human(self.state, target)
                    if reason:
                        self.state["status"] = "parent_wait"
                        self.emit("parent_wait", pr=target["number"], reason=reason)
                        return self.state
                review.pop("transient_error", None)
                review.pop("next_poll", None)
                review["stage"] = "running"
                self.state["status"] = "running"
                self.save()
                # Re-entry can launch again only after a proven pre-CLI refusal.
                result = self.backend.review(self.state, self.path.parent)
                review.pop("error", None)
                review.pop("publication_retries", None)
                review["result"] = result
                blocker_resolution.initialize(self.state)
                self.save()
                if result.get("publication_errors"):
                    self.emit(
                        "publication_warning",
                        reason="review result is saved; display publication failed",
                    )
            except RateWait as exc:
                self.wait_rate(exc, review)
            except RetryReviewPublication:
                retries = review.get("publication_retries", 0)
                review["publication_retries"] = retries + 1
                self.later(review, GITHUB_RETRY_DELAYS[retries])
            except Exception as exc:
                if review["stage"] == "requested" and self.retry_transient_read(
                    review, exc
                ):
                    continue
                review.update(stage="parent_wait", error=str(exc))
                self.state["status"] = "parent_wait"
                reason = (
                    "review_capacity_deferred"
                    if isinstance(exc, CapacityError)
                    else "review_failed"
                )
                self.emit("parent_wait", reason=f"{reason}: {exc}")
                return self.state
        if review["stage"] == "parent_wait":
            return self.state
        self.state["status"] = "running"
        self.save()
        while True:
            for target in self.state["targets"].values():
                if not self.can_step(target) or target["next_poll"] > self.clock():
                    continue
                # Commit the reset together with any successful step's state.
                transient_error = target.pop("transient_error", None)
                try:
                    target.pop("rate_limit", None)
                    self.step(target)
                except Exception as exc:
                    if transient_error is not None:
                        target["transient_error"] = transient_error
                    stage = target["stage"]
                    if isinstance(exc, CapacityError):
                        self.pause(target, f"repair_capacity_deferred: {exc}")
                        continue
                    if stage == "repair_pending" and isinstance(exc, RegistryConflict):
                        self.retry_repair_registry(target)
                        continue
                    if stage == "repair_pending" and self.blocker_attempt(target):
                        reason = f"blocker_recovery_required: {exc}"
                    elif stage in {"merge_pending", "repair_pending"}:
                        reason = "recovery_required"
                    elif isinstance(exc, RateWait):
                        target.update(
                            next_poll=exc.resume_at,
                            rate_limit={"resume_at": exc.resume_at, "reason": str(exc)},
                        )
                        self.save()
                        continue
                    elif stage in {
                        "blocker_wait",
                        "gate_wait",
                        "dependency_wait",
                        "post_merge_wait",
                    } and self.retry_transient_read(target, exc):
                        continue
                    else:
                        reason = (
                            f"blocker_observation_failed: {exc}"
                            if stage == "blocker_wait"
                            else "observation_failed"
                        )
                    target["error"] = str(exc)
                    self.pause(target, reason)
            active = [t for t in self.state["targets"].values() if self.can_step(t)]
            if not active:
                final = terminal_status(self.state["targets"].values())
                self.state["status"] = final or "parent_wait"
                if final == "completed":
                    self.emit("completed")
                else:
                    self.save()
                return self.state
            delay = min(t["next_poll"] for t in active) - self.clock()
            if delay > 0:
                self._wait(delay)

    @staticmethod
    def blocker_attempt(target: dict[str, Any]) -> bool:
        attempts = target["attempts"]
        return bool(attempts and attempts[-1].get("details", {}).get("blockers"))

    def can_step(self, target: dict[str, Any]) -> bool:
        stage = target["stage"]
        # A multi-PR finding must be resolved on every affected PR before any
        # target moves through the merge gate.
        return stage not in INACTIVE_STAGES and (
            stage == "blocker_wait"
            or stage == "repair_pending"
            and self.blocker_attempt(target)
            or not blocker_resolution.active(self.state)
        )

    def wait_rate(self, error: RateWait, target: dict[str, Any]) -> None:
        target["rate_limit"] = {"resume_at": error.resume_at, "reason": str(error)}
        self.save()
        while (delay := error.resume_at - self.clock()) > 0:
            self._wait(delay)
        target.pop("rate_limit", None)
        self.save()

    def later(self, target: dict[str, Any], delay: float = POLL_SECONDS) -> None:
        target["next_poll"] = self.clock() + delay
        self.save()

    def retry_transient_read(
        self, observation: dict[str, Any], error: Exception
    ) -> bool:
        if not is_transient_read(error):
            return False
        retries = observation.get("transient_error", {}).get("retries", 0)
        if retries >= len(GITHUB_RETRY_DELAYS):
            return False
        observation["transient_error"] = {"retries": retries + 1, "reason": str(error)}
        self.later(observation, GITHUB_RETRY_DELAYS[retries])
        return True

    def wait_mergeability(self, target: dict[str, Any], retries: int) -> None:
        if retries >= len(MERGEABILITY_DELAYS):
            target["mergeability_retries"] = retries
            self.pause(target, MERGEABILITY_UNKNOWN, resume="gate_wait")
            return
        target.update(stage="gate_wait", mergeability_retries=retries + 1)
        self.later(target, MERGEABILITY_DELAYS[retries])

    def retry_repair_registry(self, target: dict[str, Any]) -> None:
        attempt = target["attempts"][-1]
        retries = attempt.get("registry_retries", 0)
        if reason := self.backend.local(self.state):
            self.pause(target, reason)
        elif retries < len(REPAIR_REGISTRY_DELAYS):
            attempt["registry_retries"] = retries + 1
            self.later(target, REPAIR_REGISTRY_DELAYS[retries])
        else:
            self.pause(
                target,
                f"repair_registry_busy: parent registry conflicts continued after {retries} retries. "
                "Let the pending updates finish, then continue the saved repair.",
                next_actions=[
                    {
                        "command": "merge-continue",
                        "arguments": {
                            "parent": self.state["request"]["parent_issue"],
                            "run_id": self.state["id"],
                            "prs": [target["number"]],
                        },
                        "required_input": {
                            "option": "--instruction-file",
                            "fill": "台帳の競合が解消したことを確認し、保存済みの修正依頼の続行を指示する。",
                        },
                    }
                ],
            )

    def step(self, target: dict[str, Any]) -> None:
        stage = target["stage"]
        if stage == "blocker_wait":
            self.step_blockers(target)
            return
        if stage in {"merge_pending", "repair_pending", "post_merge_wait"}:
            blocked = self.backend.local(self.state) or self.backend.human(
                self.state, target
            )
            if blocked:
                self.pause(target, blocked)
                return
        if stage == "merge_pending":
            self.confirm_merge(target)
            return
        if stage == "repair_pending":
            attempt = target["attempts"][-1]
            if attempt.get("report", {}).get("wait"):
                self.resume_waiting_repair(target, attempt)
                return
            report = self.backend.recover_repair(self.state, target, attempt)
            retry_unreserved = attempt.get("registry_retries") and report == {
                "outcome": "failed",
                "reason": REPAIR_NOT_RESERVED,
            }
            if report is None:
                self.pause(
                    target,
                    "blocker_recovery_required"
                    if self.blocker_attempt(target)
                    else "recovery_required",
                )
            elif report.get("outcome") == "reserved" or retry_unreserved:
                # Reuse the repair ID only after recovery proves there is no running turn.
                if attempt.get("registry_retries"):
                    pr = self.backend.pr(target["number"])
                    if (
                        pr.get("merged")
                        or pr["head"]["sha"] != attempt["details"]["head"]
                    ):
                        blocker = self.blocker_attempt(target)
                        self.pause(
                            target,
                            "blocker_head_changed" if blocker else "repair_head_changed",
                            resume="blocker_wait" if blocker else "gate_wait",
                        )
                        return
                report = self.backend.repair(self.state, target, attempt)
                if report.get("outcome") == "running":
                    self.later(target)
                else:
                    self.repaired(target, report)
            elif report.get("outcome") == "running":
                self.later(target)
            else:
                self.repaired(target, report)
            return
        if stage == "post_merge_wait":
            self.post_merge(target)
            return
        if self.knowledge:
            self.step_knowledge(target)
            return
        reason = self.backend.local(self.state)
        if reason:
            self.pause(target, reason)
            return
        pr = self.backend.pr(target["number"])
        if pr.get("merged"):
            self.pause(target, "PR merged outside this progression")
            return
        if target.get("rebound_head") and (
            reason := self.backend.rebound_comparison_error(target, pr)
        ):
            self.pause(target, reason, resume="gate_wait")
            return
        head = pr["head"]["sha"]
        target["observed_head"] = head
        if reason := blocker_resolution.head_error(target, head):
            self.pause(target, reason)
            return
        reason = self.backend.shape(target, pr)
        retries = target.pop("mergeability_retries", 0)
        if reason == MERGEABILITY_UNKNOWN:
            self.wait_mergeability(target, retries)
            return
        if reason in {REBOUND_HEAD_CHANGED, REBOUND_COMPARISON_CHANGED}:
            self.pause(target, reason, resume="gate_wait")
            return
        if reason:
            self.start_repair(target, reason)
            return
        reason = self.backend.human(self.state, target)
        if reason:
            self.pause(target, reason)
            return
        if not self.backend.dependency(target):
            target["stage"] = "dependency_wait"
            self.later(target)
            return
        blocked = self.backend.local(self.state)
        if blocked:
            self.pause(target, blocked, resume="gate_wait")
            return
        target.update(stage="merge_pending", merge_head=head)
        self.save()
        try:
            self.backend.merge(target, head)
        except MergeHold as exc:
            target.pop("merge_head")
            target["stage"] = "gate_wait"
            if exc.retry:
                self.later(target)
            else:
                self.pause(target, str(exc))
            return
        except (GitHubHTTPError, GitHubTransportError, GitHubWriteError):
            raise
        except Exception as exc:
            target["merge_error"] = str(exc)
            self.save()
        self.confirm_merge(target)

    def step_knowledge(self, target: dict[str, Any]) -> None:
        reason = self.backend.local(self.state) or self.backend.human(
            self.state, target
        )
        if reason:
            self.pause(target, reason)
            return
        pr = self.backend.pr(target["number"])
        reason = self.backend.shape(target, pr)
        # Keep the previous count through the final, authoritative shape check.
        retries = target.pop("mergeability_retries", 0)
        if reason == MERGEABILITY_UNKNOWN:
            self.wait_mergeability(target, retries)
            return
        if reason:
            self.pause(target, reason, resume="gate_wait")
            return
        head = pr["head"]["sha"]
        target["observed_head"] = head
        if head != target.get("evidence_head", target["head_sha"]):
            self.pause(
                target,
                "knowledge PR HEAD changed; confirm new evidence",
                resume="gate_wait",
            )
            return
        verification = self.backend.knowledge_verify(pr)
        target["knowledge_verification"] = verification
        if verification["status"] == "failure":
            self.pause(
                target,
                "knowledge_validation_failed: " + "; ".join(verification["reasons"]),
                resume="gate_wait",
            )
            return
        if verification["status"] != "success":
            raise ValueError("unknown knowledge verification observation")
        if not self.backend.dependency(target):
            target["stage"] = "dependency_wait"
            self.later(target)
            return

        def record_intent(current_main: str, verified_base: str) -> None:
            target.update(
                stage="merge_pending",
                merge_head=head,
                merge_base=current_main,
                verified_base=verified_base,
            )
            self.save()

        try:
            self.backend.merge_knowledge(
                self.state, target, verification, record_intent
            )
        except MergeHold as exc:
            if exc.retry and str(exc) == MERGEABILITY_UNKNOWN:
                self.wait_mergeability(target, retries)
            elif exc.retry:
                target["stage"] = "gate_wait"
                self.later(target)
            else:
                self.pause(target, str(exc), resume="gate_wait")
            return
        except (RateWait, GitHubHTTPError, GitHubTransportError, GitHubWriteError):
            raise
        except Exception as exc:
            if target["stage"] != "merge_pending":
                raise
            target["merge_error"] = str(exc)
            self.save()
        self.confirm_merge(target)

    def step_blockers(self, target: dict[str, Any]) -> None:
        resolution = target["blocker_resolution"]
        findings = blocker_resolution.pending(self.state["review"], target)
        if not findings:
            target.update(stage="gate_wait", next_poll=0)
            self.save()
            return
        if blocked := self.backend.local(self.state) or self.backend.human(
            self.state, target
        ):
            self.pause(target, blocked)
            return
        responses = resolution["responses"]
        findings = [
            finding
            for finding in findings
            if responses.get(finding["id"], {}).get("status")
            not in blocker_resolution.PARENT_REQUIRED
        ]
        if not findings:
            self.pause(target, "blocker_decisions_required", kind="blocker_objection")
            return
        if not target.get("worker"):
            self.pause(target, "blocker_creator_missing")
            return
        round_number = resolution["round"]
        previous_wait = waiting_attempt(repair_attempts(target, round_number))
        if self.repair_limit(
            target,
            round_number,
            resuming=previous_wait is not None,
            resume="blocker_wait",
        ):
            return
        if any(
            t["stage"] == "repair_pending" and self.blocker_attempt(t)
            for t in self.state["targets"].values()
        ):
            self.later(target)
            return
        pr = self.backend.pr(target["number"])
        observed = pr["head"]["sha"]
        target["observed_head"] = observed
        if pr.get("state") == "closed" and pr.get("merged") is False:
            self.pause(target, "PR is no longer open")
            return
        if pr.get("merged") or observed != resolution["head"]:
            self.pause(target, "blocker_head_changed")
            return
        for finding in findings:
            if responses.get(finding["id"], {}).get("status") == "fix_requested":
                finding["parent_reason"] = responses[finding["id"]]["reason"]
        details = {
            "reason": "resolve formal review blockers",
            "head": observed,
            "blocker_round": resolution["round"],
            "blockers": [
                *findings,
                *blocker_resolution.previous_fixes(self.state["review"], target),
            ],
        }
        if previous_wait is not None:
            result = self.backend.repair_wait(target, previous_wait)
            if result is None:
                self.later(target)
                return
            details["wait_result"] = result
        self.launch_repair(target, details)

    def start_repair(self, target: dict[str, Any], reason: str) -> None:
        # Human controls are checked even when the cheap gate short-circuited.
        blocked = self.backend.local(self.state) or self.backend.human(
            self.state, target
        )
        if blocked:
            self.pause(target, blocked, resume="gate_wait")
            return
        details = {
            "reason": reason,
            "head": target.get("observed_head") or target["head_sha"],
        }
        previous_wait = waiting_attempt(repair_attempts(target, None))
        if previous_wait and (
            previous_wait["details"]["reason"] != reason
            or previous_wait["details"]["head"] != details["head"]
        ):
            previous_wait = None
        if self.repair_limit(
            target, None, resuming=previous_wait is not None, resume="gate_wait"
        ):
            return
        if previous_wait is not None:
            result = self.backend.repair_wait(target, previous_wait)
            if result is None:
                self.later(target)
                return
            details["wait_result"] = result
        if fixes := blocker_resolution.previous_fixes(self.state["review"], target):
            details["blockers"] = fixes
        self.launch_repair(target, details)

    def repair_limit(
        self,
        target: dict[str, Any],
        round_number: int | None,
        *,
        resuming: bool,
        resume: str,
    ) -> bool:
        current = repair_usage(
            repair_attempts(target, round_number, current_budget=True)
        )
        reason = "repair_limit" if round_number is None else "blocker_repair_limit"
        limit = REPAIR_LIMIT if round_number is None else blocker_resolution.LIMIT
        if resuming:
            if current["verification_resumes"] < VERIFICATION_RESUME_LIMIT:
                return False
            reason = "repair_verification_resume_limit"
        elif current["repairs"] < limit:
            return False
        target["repair_usage_at_limit"] = {
            "current_budget": current,
            "total": repair_usage(repair_attempts(target, round_number)),
            "repair_limit": limit,
            "verification_resume_limit": VERIFICATION_RESUME_LIMIT,
        }
        action = None
        if resume != "blocker_wait":
            action = [
                {
                    "command": "merge-continue",
                    "arguments": {
                        "parent": self.state["request"]["parent_issue"],
                        "run_id": self.state["id"],
                        "prs": [target["number"]],
                    },
                    "required_input": {
                        "option": "--instruction-file",
                        "fill": "保存済みの修正を続行する判断理由を記す。",
                    },
                }
            ]
        self.pause(target, reason, resume=resume, next_actions=action)
        return True

    def resume_waiting_repair(
        self, target: dict[str, Any], attempt: dict[str, Any]
    ) -> None:
        details = attempt["details"]
        if self.repair_limit(
            target, details.get("blocker_round"), resuming=True, resume="repair_pending"
        ):
            return
        if (result := self.backend.repair_wait(target, attempt)) is None:
            self.later(target)
            return
        pr = self.backend.pr(target["number"])
        target["observed_head"] = pr["head"]["sha"]
        if pr.get("merged") or target["observed_head"] != details["head"]:
            self.pause(
                target,
                "blocker_head_changed",
                resume="blocker_wait" if "blocker_round" in details else "gate_wait",
            )
            return
        self.launch_repair(target, {**details, "wait_result": result})

    def launch_repair(self, target: dict[str, Any], details: dict[str, Any]) -> None:
        attempt = {"id": uuid.uuid4().hex, "details": details}
        target["attempts"].append(attempt)
        target["stage"] = "repair_pending"
        self.save()
        report = self.backend.repair(self.state, target, attempt)
        if report.get("outcome") == "running":
            self.later(target)
        else:
            self.repaired(target, report)

    def repaired(self, target: dict[str, Any], report: dict[str, Any]) -> None:
        target["attempts"][-1]["report"] = report
        if self.blocker_attempt(target):
            self.blocker_repaired(target, report)
            return
        if report["outcome"] == "needs_parent":
            self.pause(
                target,
                report["parent_request"],
                resume="gate_wait",
                next_actions=report.get("next_actions"),
            )
        elif report["outcome"] == "repaired":
            resolution = target.get("blocker_resolution")
            if resolution and blocker_resolution.stale_fixes(
                resolution["responses"], report["head_sha"]
            ):
                self.pause(
                    target,
                    blocker_resolution.REVERIFICATION_REQUIRED,
                    resume="gate_wait",
                )
                return
            if target.get("rebound_head") is not None:
                try:
                    comparison = self.backend.rebound_snapshot(
                        target,
                        self.backend.pr(target["number"]),
                        head=report["head_sha"],
                    )
                except MergeHold as exc:
                    self.pause(target, str(exc), resume="gate_wait")
                    return
                target.update(comparison)
            if resolution:
                resolution["head"] = report["head_sha"]
            target.update(stage="gate_wait", next_poll=0)
            self.save()
        elif report["outcome"] == "failed":
            # The attempt stays counted. Continuing re-reads the current HEAD.
            self.pause(target, f"repair_failed: {report['reason']}", resume="gate_wait")
        else:
            raise ValueError("unknown repair outcome")

    def blocker_repaired(self, target: dict[str, Any], report: dict[str, Any]) -> None:
        attempt = target["attempts"][-1]
        stage = "blocker_wait" if "blocker_round" in attempt["details"] else "gate_wait"
        if report["outcome"] != "reported":
            detail = report.get("reason") or report["parent_request"]
            code = (
                "blocker_repair_unavailable"
                if report["outcome"] == "needs_parent"
                else "blocker_repair_failed"
            )
            self.pause(
                target,
                f"{code}: {detail}",
                resume=stage,
                next_actions=report.get("next_actions"),
            )
            return
        if wait := report["wait"]:
            prior_jobs = {
                job
                for attempt in target["attempts"][:-1]
                for job in (attempt.get("report", {}).get("wait") or {}).get(
                    "job_ids", []
                )
            }
            if prior_jobs.intersection(wait["job_ids"]):
                target["attempts"][-1]["wait_rejected"] = True
                self.pause(target, "blocker_wait_already_consumed", resume=stage)
                return
            target["next_poll"] = 0
            self.save()
            return
        resolution = target["blocker_resolution"]
        head = report["head_sha"]
        responses = {
            **resolution["responses"],
            **{
                row["id"]: {
                    **{key: val for key, val in row.items() if key != "id"},
                    **({"commit": head} if row["status"] == "fixed" else {}),
                    "source": "worker",
                }
                for row in report["responses"]
            },
        }
        if blocker_resolution.stale_fixes(responses, head):
            self.pause(target, blocker_resolution.REVERIFICATION_REQUIRED, resume=stage)
            return
        if target.get("rebound_head") and head != resolution["head"]:
            try:
                target.update(
                    self.backend.rebound_snapshot(
                        target, self.backend.pr(target["number"]), head=head
                    )
                )
            except MergeHold as exc:
                self.pause(target, str(exc), resume=stage)
                return
        resolution.update(head=head, responses=responses)
        target["observed_head"] = head
        if blocker_resolution.pending(self.state["review"], target):
            self.pause(
                target,
                "blocker_decisions_required",
                resume="blocker_wait",
                kind="blocker_objection",
            )
        else:
            target.update(stage="gate_wait", next_poll=0)
            self.emit("blockers_resolved", pr=target["number"])

    def confirm_merge(self, target: dict[str, Any]) -> None:
        pr = self.backend.pr(target["number"])
        if (
            pr.get("merged") is not True
            or not pr.get("merge_commit_sha")
            or pr["head"]["sha"] != target["merge_head"]
        ):
            self.pause(target, "recovery_required")
            return
        if self.knowledge:
            self.backend.confirm_knowledge(target, pr)
        target.update(
            stage="post_merge_wait",
            merge_commit=pr["merge_commit_sha"],
            merged_at=self.clock(),
            next_poll=0,
        )
        self.save()
        # The merge result is saved first: a failed request only delays the
        # runtime's adoption of the merge until its next timer cycle.
        kick = self.backend.kick_runtime_update()
        target["runtime_update"] = {**kick, "at": self.clock()}
        if kick["status"] == "failed":
            print(
                f"PR #{target['number']}: runtime update request failed: {kick['detail']}",
                file=sys.stderr,
            )
        self.save()

    def post_merge(self, target: dict[str, Any]) -> None:
        # Completion confirms the merge and its issues; main CI is not awaited.
        if target.get("merged_at") is None:
            target["merged_at"] = self.clock()
            self.save()
        if self.knowledge or (
            self.state["request"].get("kind") == "post_merge_confirmation"
            and target.get("implementation_pr")
        ):
            states = self.backend.issue_states(target["related_issues"])
            target["issue_states"] = states
            if not all(
                states[str(n)] == {"state": "closed", "state_reason": "completed"}
                for n in target["issues"]
            ):
                if self.clock() - target["merged_at"] >= ISSUE_CLOSE_TIMEOUT:
                    self.pause(target, "issue_not_completed")
                else:
                    self.later(target)
                return
            pr = self.backend.pr(target["number"])
            if (
                pr.get("merged") is not True
                or pr.get("merge_commit_sha") != target["merge_commit"]
                or pr["head"]["sha"] != target["merge_head"]
            ):
                self.pause(target, "knowledge merge result changed")
                return
            self.backend.confirm_knowledge(target, pr)
        elif not self.backend.issues_completed(target):
            self.pause(target, "issue_not_completed")
            return
        target.update(stage="completed", issues_confirmed=bool(target["issues"]))
        self.save()
