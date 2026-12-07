"""Automatic merge contracts through the persisted controller, with fake external I/O.

GitHub, reviewer/repair agent and clock are injected. State writes and restarts
are real; no live GitHub, agent, GPU or timed waits are used.
"""

from __future__ import annotations

import copy
import importlib
import json
import sys
from pathlib import Path
from typing import Any, TypeVar, cast

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / ".agents/ops"))
module: Any = importlib.import_module("lib.ops_review.progression")
github = importlib.import_module("issues.cli")
Engine, RateWait, new_state, read, save = (
    module.Engine,
    module.RateWait,
    module.new_state,
    module.read,
    module.save,
)
T = TypeVar("T")


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        assert 0 < seconds <= 60
        self.sleeps.append(seconds)
        self.now += seconds


class Backend:
    def __init__(self, numbers: tuple[int, ...] = (11,)) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.heads = {n: str(n % 10) * 40 for n in numbers}
        self.gates: dict[int, list[str | None]] = {n: [None] for n in numbers}
        self.stops: set[int] = set()
        self.merged: set[int] = set()
        self.reports: list[str] = ["repaired"]
        self.review_output: dict[str, Any] = {
            "summary": "Reviewed",
            "blockers": [],
            "minors": [],
            "unchecked": [],
        }
        self.dependencies: list[bool] = [True]
        self.mergeable: dict[int, bool | None] = dict.fromkeys(numbers, True)
        self.closed = True
        self.local_error: str | None = None
        self.rate_once = False
        self.lose_merge = False
        self.merge_took_effect = True
        self.lose_repair = False
        self.recovered: dict[str, Any] | None = None
        self.blocker_status: dict[str, str] = {}
        self.wait_once = False
        self.parent_hold = False
        self.unrelated_issues = 0
        self.review_count = 0
        self.repair_count: dict[int, int] = dict.fromkeys(numbers, 0)
        self.kick: dict[str, Any] = {"status": "requested", "unit": "fake.service"}
        self.kicks: list[dict[str, Any]] = []

    @staticmethod
    def next(values: list[T]) -> T:
        return values.pop(0) if len(values) > 1 else values[0]

    def local(self, state: dict[str, Any]) -> str | None:
        self.calls.append(("local",))
        return "progression_held" if self.parent_hold else self.local_error

    def review(self, state: dict[str, Any], directory: Path) -> dict[str, Any]:
        self.calls.append(("review",))
        self.review_count += 1
        return copy.deepcopy(self.review_output)

    def pr(self, number: int) -> dict[str, Any]:
        self.calls.append(("pr", number))
        if self.rate_once:
            self.rate_once = False
            raise RateWait(1180.0, "primary")
        return {
            "number": number,
            "head": {"sha": self.heads[number]},
            "merged": number in self.merged,
            "merge_commit_sha": "a" * 40 if number in self.merged else None,
            "mergeable": self.mergeable[number],
        }

    def shape(self, target: dict[str, Any], pr: dict[str, Any]) -> str | None:
        self.calls.append(("shape", target["number"]))
        return self.next(self.gates[target["number"]])

    def human(self, state: dict[str, Any], target: dict[str, Any]) -> str | None:
        self.calls.append(("human", target["number"]))
        return "needs-human" if target["number"] in self.stops else None

    def dependency(self, target: dict[str, Any]) -> bool:
        self.calls.append(("dependencies", target["number"]))
        return self.next(self.dependencies)

    def repair(
        self, state: dict[str, Any], target: dict[str, Any], attempt: dict[str, Any]
    ) -> dict[str, Any]:
        self.calls.append(
            ("repair", target["number"], attempt["id"], attempt["details"])
        )
        self.repair_count[target["number"]] += 1
        if self.lose_repair:
            raise OSError("worker launch response lost")
        outcome = self.next(self.reports)
        if outcome == "failed":
            # The turn ended without a report and pushed nothing.
            return {"outcome": "failed", "reason": "repair runtime ended with cli_error"}
        if findings := attempt["details"].get("blockers"):
            if outcome == "needs_parent":
                return {"outcome": outcome, "parent_request": "session cannot resume"}
            if self.wait_once:
                self.wait_once = False
                return {
                    "outcome": "reported",
                    "head_sha": self.heads[target["number"]],
                    "responses": [],
                    "wait": {
                        "kind": "local",
                        "job_ids": ["20261207T000000Z_0123456789ab_prepush"],
                    },
                }
            responses = []
            for finding in findings:
                identifier = finding["id"]
                status = self.blocker_status.get(identifier, "fixed")
                row: dict[str, Any] = {"id": identifier, "status": status}
                if status == "fixed":
                    row["verification"] = [
                        {"status": "passed", "summary": "regression passed"}
                    ]
                else:
                    row["reason"] = "The required scope differs"
                responses.append(row)
            if any(row["status"] == "fixed" for row in responses):
                self.heads[target["number"]] = format(
                    self.repair_count[target["number"]] + 10, "040x"
                )
            return {
                "outcome": "reported",
                "head_sha": self.heads[target["number"]],
                "responses": responses,
                "wait": None,
            }
        self.heads[target["number"]] = format(
            self.repair_count[target["number"]] + 10, "040x"
        )
        # The repair push resolves a conflict with main.
        self.mergeable[target["number"]] = True
        return {
            "outcome": outcome,
            "head_sha": self.heads[target["number"]],
            "parent_request": "inspect requirements",
        }

    def recover_repair(
        self, state: dict[str, Any], target: dict[str, Any], attempt: dict[str, Any]
    ) -> dict[str, Any] | None:
        self.calls.append(("recover_repair", target["number"]))
        return self.recovered

    def kick_runtime_update(self) -> dict[str, Any]:
        self.kicks.append(self.kick)
        return self.kick

    def repair_wait(
        self, target: dict[str, Any], attempt: dict[str, Any]
    ) -> dict[str, Any]:
        return {"kind": "local", "jobs": [{"state": "succeeded", "exit_code": 0}]}

    def merge(self, target: dict[str, Any], head: str) -> None:
        self.calls.append(("merge", target["number"], head))
        if self.merge_took_effect:
            self.merged.add(target["number"])
        if self.lose_merge:
            raise OSError("merge response lost")

    def issues_completed(self, target: dict[str, Any]) -> bool:
        self.calls.append(("issues_completed", target["number"]))
        return self.closed

    def changes(self, state: dict[str, Any]) -> dict[str, Any]:
        return {
            str(n): {"files": 2, "additions": 5, "deletions": 1} for n in self.heads
        }

    def notification_changes(
        self, state: dict[str, Any], pr: int | None
    ) -> dict[str, Any]:
        return self.changes(state)

    def notify(self, state: dict[str, Any], event: dict[str, Any]) -> None:
        self.calls.append(("notify", event["kind"]))


def setup(
    tmp_path: Path, numbers: tuple[int, ...] = (11,)
) -> tuple[Path, Backend, Clock]:
    path = tmp_path / "progression.json"
    request = {
        "schema_version": 4,
        "repo": "o/r",
        "parent_issue": 1,
        "review_run_id": "parent-1-" + "1" * 32,
        "prs": [
            {"number": n, "head_sha": str(n % 10) * 40, "issues": [n + 100]}
            for n in numbers
        ],
    }
    save(path, new_state(request, owner="codex:test", generation=1))
    return path, Backend(numbers), Clock()


def run(path: Path, backend: Backend, clock: Clock) -> dict[str, Any]:
    return cast(
        dict[str, Any], Engine(path, backend, clock=clock, sleep=clock.sleep).run()
    )


def test_request_runs_to_post_merge_notification_without_parent(tmp_path: Path) -> None:
    path, backend, clock = setup(tmp_path)
    result = run(path, backend, clock)
    assert result["status"] == "completed"
    assert backend.review_count == 1
    assert backend.repair_count[11] == 0
    assert clock.sleeps == []
    assert ("merge", 11, "1" * 40) in backend.calls
    assert ("issues_completed", 11) in backend.calls
    assert "main_ci" not in result["targets"]["11"]
    assert backend.calls[-1] == ("notify", "completed")
    assert read(path)["events"][-1]["delivered"] is True


def test_conflict_and_gate_repairs_change_head_without_rereview_or_resolve(
    tmp_path: Path,
) -> None:
    path, backend, clock = setup(tmp_path)
    head = backend.heads[11]
    backend.gates[11] = ["draft", "conflict", None]
    assert run(path, backend, clock)["status"] == "completed"
    assert backend.review_count == 1
    assert backend.repair_count[11] == 2
    repairs = [c for c in backend.calls if c[0] == "repair"]
    assert repairs[0][3] == {"reason": "draft", "head": head}
    assert repairs[1][3]["reason"] == "conflict"
    assert repairs[1][3]["head"] != head
    assert [c for c in backend.calls if c[0] == "merge"] == [
        ("merge", 11, backend.heads[11])
    ]


def test_three_repairs_per_pr_other_pr_continues(tmp_path: Path) -> None:
    path, backend, clock = setup(tmp_path, (11, 12))
    backend.gates[11] = ["conflict", "draft", "conflict", "conflict"]
    result = run(path, backend, clock)
    assert result["targets"]["11"]["reason"] == "repair_limit"
    assert backend.repair_count == {11: 3, 12: 0}
    assert backend.merged == {12}


@pytest.mark.parametrize(
    "reason", ["needs-human", "auto_merge_disabled", "owner_changed"]
)
def test_human_controls_do_not_launch_worker(tmp_path: Path, reason: str) -> None:
    path, backend, clock = setup(tmp_path)
    if reason == "needs-human":
        backend.gates[11] = ["conflict"]
        backend.stops.add(11)
    else:
        backend.local_error = reason
    assert run(path, backend, clock)["status"] == "parent_wait"
    assert backend.repair_count[11] == 0
    assert not any(c[0] in {"dependencies", "merge"} for c in backend.calls)


def test_gate_short_circuits_and_dependency_wait_does_not_start_agent(
    tmp_path: Path,
) -> None:
    path, backend, clock = setup(tmp_path)
    backend.dependencies = [False, True]
    assert run(path, backend, clock)["status"] == "completed"
    review_index = next(i for i, c in enumerate(backend.calls) if c[0] == "review")
    ordered = [
        c[0]
        for c in backend.calls[review_index + 1 :]
        if c[0] not in {"pr", "notify"}
    ]
    assert ordered[:4] == ["local", "shape", "human", "dependencies"]
    assert backend.repair_count[11] == 0
    assert clock.sleeps == [60]


def continue_run(path: Path, backend: Backend, clock: Clock) -> dict[str, Any]:
    engine = Engine(path, backend, clock=clock, sleep=clock.sleep)
    engine.continue_run("Continue after inspecting the repair attempt")
    return cast(dict[str, Any], engine.run())


def test_failed_repair_turn_returns_to_parent_then_reads_the_current_head(
    tmp_path: Path,
) -> None:
    path, backend, clock = setup(tmp_path)
    backend.gates[11] = ["conflict", None]
    backend.reports = ["failed"]
    result = run(path, backend, clock)
    target = result["targets"]["11"]
    assert result["status"] == "parent_wait"
    assert target["reason"] == "repair_failed: repair runtime ended with cli_error"
    assert target["resume_stage"] == "gate_wait"
    assert target["attempts"][-1]["report"]["outcome"] == "failed"
    # The parent pushes a fix; continuing observes that HEAD and merges.
    fixed = "f" * 40
    backend.heads[11] = fixed
    result = continue_run(path, backend, clock)
    assert result["status"] == "completed"
    assert backend.repair_count[11] == 1
    assert [c for c in backend.calls if c[0] == "merge"] == [("merge", 11, fixed)]


def test_failed_repair_turns_count_toward_the_repair_limit(tmp_path: Path) -> None:
    path, backend, clock = setup(tmp_path)
    backend.gates[11] = ["conflict"]
    backend.reports = ["failed"]
    reasons = []
    result = run(path, backend, clock)
    for _ in range(3):
        reasons.append(result["targets"]["11"]["reason"])
        result = continue_run(path, backend, clock)
    assert reasons == ["repair_failed: repair runtime ended with cli_error"] * 3
    assert result["targets"]["11"]["reason"] == "repair_limit"
    assert backend.repair_count[11] == 3
    assert len(result["targets"]["11"]["attempts"]) == 3


def test_parked_repair_whose_runtime_failed_leaves_recovery_for_the_parent(
    tmp_path: Path,
) -> None:
    # #2875: a repair attempt that failed after its launch used to re-enter
    # recovery_required on every continuation, even after a manual fix.
    path, backend, clock = setup(tmp_path)
    backend.gates[11] = ["conflict", None]
    backend.lose_repair = True
    result = run(path, backend, clock)
    target = result["targets"]["11"]
    assert (target["reason"], target["resume_stage"]) == (
        "recovery_required",
        "repair_pending",
    )
    backend.recovered = {"outcome": "failed", "reason": "repair runtime ended with x"}
    fixed = "f" * 40
    backend.heads[11] = fixed
    result = continue_run(path, backend, clock)
    target = result["targets"]["11"]
    assert target["reason"] == "repair_failed: repair runtime ended with x"
    assert target["attempts"][-1]["report"] == backend.recovered
    result = continue_run(path, backend, clock)
    assert result["status"] == "completed"
    assert backend.repair_count[11] == 1
    assert [c for c in backend.calls if c[0] == "merge"] == [("merge", 11, fixed)]


def test_worker_can_return_parent_request(tmp_path: Path) -> None:
    path, backend, clock = setup(tmp_path)
    backend.gates[11] = ["draft"]
    backend.reports = ["needs_parent"]
    result = run(path, backend, clock)
    assert result["targets"]["11"]["reason"] == "inspect requirements"
    assert not backend.merged


@pytest.mark.parametrize("gate_outcome", [None, "conflict"])
def test_blocker_fixes_reach_gate_without_parent_or_another_review(
    tmp_path: Path, gate_outcome: str | None
) -> None:
    path, backend, clock = setup(tmp_path)
    backend.review_output["blockers"] = [
        {
            "prs": [11],
            "title": "Incorrect result",
            "detail": "The saved score is reversed.",
        },
        {"prs": [11], "title": "Bad range", "detail": "The first score is omitted."},
    ]
    state = read(path)
    state["targets"]["11"]["worker"] = {"kind": "manual"}
    save(path, state)
    backend.gates[11] = [gate_outcome, None]
    done = run(path, backend, clock)
    assert done["status"] == "completed"
    assert backend.review_count == 1
    assert not done["decisions"]
    repaired, *_, completed = done["events"]
    assert repaired["kind"] == "blockers_resolved" and completed["kind"] == "completed"
    table = completed["blocker_responses"]
    assert [item["finding"]["id"] for item in table] == ["B1", "B2"]
    fixed_head = repaired["blocker_responses"][0]["response"]["commit"]
    assert all(
        row["response"]["verification"][0]["status"] == "passed"
        and row["response"]["commit"] == backend.heads[11]
        for row in table
    )
    effects = [c for c in backend.calls if c[0] in {"repair", "merge"}]
    first, *effects = effects
    assert [row["id"] for row in first[3]["blockers"]] == ["B1", "B2"]
    if gate_outcome == "conflict":
        effect, pr, _, details = effects[0]
        assert (effect, pr, details["reason"], details["head"]) == (
            "repair",
            11,
            "conflict",
            fixed_head,
        )
        assert [row["id"] for row in details["blockers"]] == ["B1", "B2"]
        assert all(
            row["previous_fix"]["commit"] == fixed_head for row in details["blockers"]
        )
        assert backend.heads[11] != fixed_head
        assert effects[1:] == [("merge", 11, backend.heads[11])]
    else:
        assert effects == [("merge", 11, fixed_head)]


@pytest.mark.parametrize(
    ("outcome", "creator", "reason"),
    [
        ("failed", True, "blocker_repair_failed: repair runtime ended with cli_error"),
        ("needs_parent", True, "blocker_repair_unavailable: session cannot resume"),
        ("repaired", False, "blocker_creator_missing"),
    ],
)
def test_unavailable_blocker_fix_stays_parked(
    tmp_path: Path, outcome: str, creator: bool, reason: str
) -> None:
    path, backend, clock = setup(tmp_path)
    state = read(path)
    if creator:
        state["targets"]["11"]["worker"] = {"kind": "manual"}
    save(path, state)
    backend.review_output["blockers"] = [
        {"prs": [11], "title": "Failure", "detail": "Test failed."}
    ]
    backend.reports = [outcome]
    for _ in range(2):
        result = run(path, backend, clock)
        assert result["status"] == "parent_wait"
        assert result["events"][-1]["reason"] == reason
        assert result["events"][-1]["blocker_responses"][0]["response"] is None
    assert backend.repair_count[11] == int(creator)
    assert not any(call[0] in {"shape", "merge"} for call in backend.calls)


def test_repair_registry_retry_exhaustion_continues_the_saved_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, backend, clock = setup(tmp_path)
    state = read(path)
    state["targets"]["11"]["worker"] = {"kind": "manual"}
    save(path, state)
    backend.review_output["blockers"] = [
        {"prs": [11], "title": "Behavior", "detail": "Fix the regression."},
    ]
    send = backend.repair
    requested_ids: list[str] = []

    def conflicting_send(state: Any, target: Any, attempt: Any) -> Any:
        requested_ids.append(attempt["id"])
        raise module.RegistryConflict("registry changed during GitHub retrieval")

    backend.recovered = {"outcome": "failed", "reason": module.REPAIR_NOT_RESERVED}
    monkeypatch.setattr(backend, "repair", conflicting_send)
    paused = run(path, backend, clock)
    target = paused["targets"]["11"]
    (attempt,) = target["attempts"]
    assert requested_ids == [attempt["id"]] * 4
    assert (
        target["stage"] == "parent_wait" and target["resume_stage"] == "repair_pending"
    )
    (event,) = paused["events"]
    assert event["reason"].startswith("repair_registry_busy:")
    (action,) = event["next_actions"]
    assert action["command"] == "merge-continue"
    assert action["arguments"]["run_id"] == paused["id"]

    monkeypatch.setattr(backend, "repair", send)
    engine = Engine(path, backend, clock=clock, sleep=clock.sleep)
    engine.continue_run(
        "The concurrent receipts have finished.", prs=action["arguments"]["prs"]
    )
    finished = engine.run()
    assert finished["status"] == "completed"
    (accepted,) = finished["targets"]["11"]["attempts"]
    assert accepted["id"] == attempt["id"] and backend.repair_count[11] == 1


@pytest.mark.parametrize("change", ["ownership", "head", "ended"])
def test_conflicting_repair_checks_for_changes_and_existing_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    path, backend, clock = setup(tmp_path)
    state = read(path)
    state["targets"]["11"]["worker"] = {"kind": "manual"}
    save(path, state)
    backend.review_output["blockers"] = [
        {"prs": [11], "title": "Behavior", "detail": "Fix the regression."},
    ]
    backend.recovered = {"outcome": "failed", "reason": module.REPAIR_NOT_RESERVED}
    send = backend.repair
    deliveries: list[str] = []

    def conflicting_send(state: Any, target: Any, attempt: Any) -> Any:
        deliveries.append(attempt["id"])
        if change == "ownership":
            backend.local_error = "owner_changed"
        elif change == "head":
            backend.heads[11] = "f" * 40
        else:
            backend.recovered = send(state, target, attempt)
        raise module.RegistryConflict("registry changed during GitHub retrieval")

    monkeypatch.setattr(backend, "repair", conflicting_send)
    result = run(path, backend, clock)
    (attempt,) = result["targets"]["11"]["attempts"]
    assert deliveries == [attempt["id"]]
    if change == "ended":
        assert (
            result["status"] == "completed"
            and attempt["report"]["outcome"] == "reported"
        )
    else:
        assert result["status"] == "parent_wait"
        assert result["events"][-1]["reason"] == (
            "owner_changed" if change == "ownership" else "blocker_head_changed"
        )


@pytest.mark.parametrize("objection", ["objected", "needs_parent"])
def test_shared_blocker_holds_both_prs_until_the_parent_decides(
    tmp_path: Path, objection: str
) -> None:
    path, backend, clock = setup(tmp_path, (11, 12))
    state = read(path)
    for target in state["targets"].values():
        target["worker"] = {"kind": "manual"}
    save(path, state)
    backend.review_output["blockers"] = [
        {
            "prs": [11, 12],
            "title": "Shared failure",
            "detail": "Both PRs exhibit the failure.",
        },
        {"prs": [12], "title": "Scope question", "detail": "Change the matching rule."},
    ]
    backend.blocker_status["B2"] = objection
    first = run(path, backend, clock)
    assert first["status"] == "parent_wait"
    assert not any(call[0] in {"shape", "merge"} for call in backend.calls)
    event = first["events"][-1]
    assert event["kind"] == "blocker_objection"
    assert [item["response"]["status"] for item in event["blocker_responses"]] == [
        "fixed",
        objection,
    ]
    engine = Engine(path, backend, clock=clock, sleep=clock.sleep)
    selected = module.blocker_resolution.decide(
        engine.state,
        {
            "schema_version": 1,
            "decisions": [
                {
                    "pr": 12,
                    "id": "B2",
                    "action": "request_fix",
                    "reason": "Keep the agreed matching behavior",
                },
            ],
        },
        lambda pr: backend.heads[pr],
    )
    del backend.blocker_status["B2"]
    engine.continue_run("Parent asked for the correction", prs=selected)
    assert engine.run()["status"] == "completed"
    last_repair = [call for call in backend.calls if call[0] == "repair"][-1]
    assert last_repair[1] == 12
    assert [row["id"] for row in last_repair[3]["blockers"]] == ["B2", "B1"]
    assert backend.review_count == 1 and backend.merged == {11, 12}


@pytest.mark.parametrize("gate", [False, True], ids=["second-blocker", "conflict"])
def test_older_repair_without_rechecking_previous_fix_cannot_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gate: bool
) -> None:
    path, backend, clock = setup(tmp_path)
    state = read(path)
    state["targets"]["11"]["worker"] = {"kind": "manual"}
    save(path, state)
    backend.review_output["blockers"] = [
        {"prs": [11], "title": "Invalid score", "detail": "Score should be rejected"},
        {"prs": [11], "title": "Bad range", "detail": "Check the initial range"},
    ]
    if gate:
        backend.gates[11] = ["conflict", None]
    else:
        backend.blocker_status["B2"] = "objected"
    original = backend.repair

    def legacy_report(
        value: dict[str, Any], target: dict[str, Any], attempt: dict[str, Any]
    ) -> dict[str, Any]:
        report = original(value, target, attempt)
        if backend.repair_count[11] == 1:
            return report
        if gate:
            # A gate repair requested by the previous controller had no
            # per-finding requirements.
            attempt["details"].pop("blockers", None)
            return {
                "outcome": "repaired",
                "head_sha": backend.heads[11],
                "verification": [],
            }
        return {
            **report,
            "responses": [row for row in report["responses"] if row["id"] == "B2"],
        }

    monkeypatch.setattr(backend, "repair", legacy_report)
    result = run(path, backend, clock)
    if not gate:
        engine = Engine(path, backend, clock=clock, sleep=clock.sleep)
        spec = {
            "schema_version": 1,
            "decisions": [
                {
                    "pr": 11,
                    "id": "B2",
                    "action": "request_fix",
                    "reason": "Reproduced in contract",
                }
            ],
        }
        selected = module.blocker_resolution.decide(
            engine.state, spec, lambda n: backend.heads[n]
        )
        del backend.blocker_status["B2"]
        engine.continue_run("Apply B2", prs=selected)
        result = engine.run()
    target = result["targets"]["11"]
    assert result["status"] == "parent_wait"
    assert target["reason"] == "blocker_reverification_required"
    assert target["blocker_resolution"]["head"] != backend.heads[11]
    assert backend.review_count == 1 and not backend.merged


@pytest.mark.parametrize(
    "gate", [True, False], ids=["manual-conflict", "manual-second-blocker"]
)
def test_manual_head_change_rechecks_every_fix(tmp_path: Path, gate: bool) -> None:
    path, backend, clock = setup(tmp_path)
    state = read(path)
    state["targets"]["11"]["worker"] = {"kind": "manual"}
    save(path, state)
    backend.review_output["blockers"] = [
        {"prs": [11], "title": "Bad score", "detail": "Reject negative scores"},
        {"prs": [11], "title": "Bad player", "detail": "Accept exactly two players"},
    ]
    if gate:
        backend.gates[11] = ["conflict", None]
        backend.reports = ["repaired", "failed"]
    else:
        backend.blocker_status["B2"] = "objected"
    stopped = run(path, backend, clock)
    assert stopped["targets"]["11"]["resume_stage"] == (
        "gate_wait" if gate else "blocker_wait"
    )
    new_head = backend.heads[11] = "d" * 40
    spec: dict[str, Any] = {
        "schema_version": 1,
        "decisions": [
            {
                "pr": 11,
                "id": "B2",
                "action": "confirm_fix",
                "reason": "Conflicts resolved",
                "head_sha": new_head,
                "verification": [{"status": "passed", "summary": "Player regression"}],
            }
        ],
    }
    engine = Engine(path, backend, clock=clock, sleep=clock.sleep)
    with pytest.raises(ValueError, match="B1"):
        module.blocker_resolution.decide(engine.state, spec, lambda n: backend.heads[n])
    spec["decisions"].append(
        {
            **spec["decisions"][0],
            "id": "B1",
            "verification": [{"status": "passed", "summary": "Score regression"}],
        }
    )
    selected = module.blocker_resolution.decide(
        engine.state, spec, lambda n: backend.heads[n]
    )
    engine.continue_run("Conflicts resolved and fixes revalidated", prs=selected)
    result = engine.run()
    assert result["status"] == "completed"
    assert result["targets"]["11"]["merge_head"] == new_head
    assert backend.review_count == 1 and backend.repair_count[11] == (2 if gate else 1)


def test_manual_gate_head_can_be_confirmed_when_all_blockers_were_withdrawn(
    tmp_path: Path,
) -> None:
    path, backend, clock = setup(tmp_path)
    backend.review_output["blockers"] = [
        {"prs": [11], "title": "Wrong score", "detail": "Only an unrelated format"},
    ]
    assert (
        run(path, backend, clock)["targets"]["11"]["reason"]
        == "blocker_creator_missing"
    )
    engine = Engine(path, backend, clock=clock, sleep=clock.sleep)
    selected = module.blocker_resolution.decide(
        engine.state,
        {
            "schema_version": 1,
            "decisions": [
                {
                    "pr": 11,
                    "id": "B1",
                    "action": "withdraw",
                    "reason": "Input out of scope",
                },
            ],
        },
        lambda n: backend.heads[n],
    )
    backend.gates[11] = ["conflict", None]
    backend.reports = ["failed"]
    engine.continue_run("Withdraw the finding", prs=selected)
    assert engine.run()["targets"]["11"]["resume_stage"] == "gate_wait"
    new_head = backend.heads[11] = "d" * 40
    selected = module.blocker_resolution.decide(
        engine.state,
        {
            "schema_version": 1,
            "decisions": [
                {
                    "pr": 11,
                    "action": "confirm_head",
                    "head_sha": new_head,
                    "reason": "Resolved the conflict",
                    "verification": [
                        {"status": "passed", "summary": "Regression tests"},
                    ],
                },
            ],
        },
        lambda n: backend.heads[n],
    )
    engine.continue_run("Verified the updated HEAD", prs=selected)
    assert engine.run()["targets"]["11"]["merge_head"] == new_head
    assert backend.review_count == 1


def test_blocker_repair_can_resume_after_prepush_wait(tmp_path: Path) -> None:
    path, backend, clock = setup(tmp_path)
    state = read(path)
    state["targets"]["11"]["worker"] = {"kind": "manual"}
    save(path, state)
    backend.review_output["blockers"] = [
        {"prs": [11], "title": "Failure", "detail": "Test failed."}
    ]
    backend.wait_once = True
    assert run(path, backend, clock)["status"] == "completed"
    repairs = [call for call in backend.calls if call[0] == "repair"]
    assert len(repairs) == 2
    assert repairs[1][3]["wait_result"]["jobs"][0]["exit_code"] == 0
    assert repairs[0][2] != repairs[1][2]


def test_legacy_repair_limit_resumes_last_verification_on_same_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, backend, clock = setup(tmp_path)
    state = read(path)
    target = state["targets"]["11"]
    target["worker"] = {"kind": "manual", "delegation_id": "creator"}
    finding = {"prs": [11], "title": "Failure", "detail": "Test failed."}
    state["review"]["result"] = {**backend.review_output, "blockers": [finding]}
    module.blocker_resolution.initialize(state)
    details = {
        "blocker_round": 1,
        "head": target["head_sha"],
        "blockers": [{"id": "B1", **finding}],
    }
    waiting = {"outcome": "reported", "head_sha": target["head_sha"], "responses": []}
    target["attempts"] = [
        {
            "id": "refused",
            "details": details,
            "report": {
                "outcome": "needs_parent",
                "parent_request": module.LEGACY_REGISTRY_REFUSAL,
            },
        },
        {
            "id": "waiting-1",
            "details": details,
            "report": {**waiting, "wait": {"kind": "local", "job_ids": ["job-1"]}},
        },
        {
            "id": "waiting-2",
            "details": {**details, "wait_result": {"kind": "local", "jobs": []}},
            "report": {**waiting, "wait": {"kind": "local", "job_ids": ["job-2"]}},
        },
        # The resumed launcher may also have been refused after the second
        # wait. The last turn that ran is still waiting for its job result.
        {
            "id": "refused-resume",
            "details": {**details, "wait_result": {"kind": "local", "jobs": []}},
            "report": {
                "outcome": "needs_parent",
                "parent_request": "busy",
                "not_started": True,
            },
        },
    ]
    state["status"] = "parent_wait"
    target.update(
        stage="parent_wait", resume_stage="blocker_wait", reason="blocker_repair_limit"
    )
    save(path, state)
    observed = []
    result = {"kind": "local", "jobs": [{"job_id": "job-2", "exit_code": 0}]}

    def wait(same_target: dict[str, Any], attempt: dict[str, Any]) -> dict[str, Any]:
        assert same_target["worker"] == target["worker"]
        observed.append(attempt["id"])
        return result

    monkeypatch.setattr(backend, "repair_wait", wait)
    assert module.repair_usage(target["attempts"]) == {
        "repairs": 1,
        "not_started": 2,
        "verification_waits": 2,
        "verification_resumes": 1,
    }
    finished = continue_run(path, backend, clock)
    assert finished["status"] == "completed" and backend.review_count == 0
    assert observed == ["waiting-2"]
    (repair,) = [call for call in backend.calls if call[0] == "repair"]
    assert repair[3]["wait_result"] == result


def test_third_repair_resumes_verification_until_the_separate_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, backend, clock = setup(tmp_path)
    state = read(path)
    state["targets"]["11"]["worker"] = {"kind": "manual"}
    save(path, state)
    backend.review_output["blockers"] = [
        {"prs": [11], "title": "Failure", "detail": "Test failed."}
    ]
    backend.reports = ["failed", "failed", "repaired"]
    monkeypatch.setattr(module, "VERIFICATION_RESUME_LIMIT", 1)
    original = backend.repair

    def repair(
        state: dict[str, Any], target: dict[str, Any], attempt: dict[str, Any]
    ) -> dict[str, Any]:
        sequence = backend.repair_count[11]
        backend.wait_once = sequence in {2, 3}
        report = original(state, target, attempt)
        if wait := report.get("wait"):
            wait["job_ids"] = [f"job-{sequence}"]
        return report

    monkeypatch.setattr(backend, "repair", repair)
    assert run(path, backend, clock)["status"] == "parent_wait"
    assert continue_run(path, backend, clock)["status"] == "parent_wait"
    paused = continue_run(path, backend, clock)
    event = paused["events"][-1]
    assert event["reason"] == "repair_verification_resume_limit"
    assert event["repair_usage"]["total"] == {
        "repairs": 3,
        "not_started": 0,
        "verification_waits": 2,
        "verification_resumes": 1,
    }
    assert paused["targets"]["11"]["resume_stage"] == "repair_pending"
    assert continue_run(path, backend, clock)["status"] == "completed"
    assert backend.repair_count[11] == 5 and backend.review_count == 1


def test_conflict_reverification_waits_for_its_final_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, backend, clock = setup(tmp_path)
    state = read(path)
    state["targets"]["11"]["worker"] = {"kind": "manual"}
    save(path, state)
    backend.review_output["blockers"] = [
        {"prs": [11], "title": "Wrong score", "detail": "Reject out-of-range scores"},
    ]
    backend.gates[11] = ["conflict", None]
    repair = backend.repair
    observed = []

    def wait_in_conflict(
        value: dict[str, Any], target: dict[str, Any], attempt: dict[str, Any]
    ) -> dict[str, Any]:
        if (
            attempt["details"]["reason"] == "conflict"
            and "wait_result" not in attempt["details"]
        ):
            backend.wait_once = True
        return repair(value, target, attempt)

    def observe_wait(target: dict[str, Any], attempt: dict[str, Any]) -> dict[str, Any]:
        assert not backend.merged
        observed.append(attempt["id"])
        return {"kind": "local", "jobs": [{"state": "succeeded", "exit_code": 0}]}

    monkeypatch.setattr(backend, "repair", wait_in_conflict)
    monkeypatch.setattr(backend, "repair_wait", observe_wait)
    result = run(path, backend, clock)
    assert result["status"] == "completed"
    initial, waiting, resumed = result["targets"]["11"]["attempts"]
    assert observed == [waiting["id"]]
    assert (
        resumed["details"]["blockers"][0]["previous_fix"]["commit"]
        == initial["report"]["head_sha"]
    )
    assert (
        result["events"][-1]["blocker_responses"][0]["response"]["commit"]
        == backend.heads[11]
    )


def test_manual_hold_after_review_prevents_the_creating_worker_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, backend, clock = setup(tmp_path)
    state = read(path)
    state["targets"]["11"]["worker"] = {"kind": "manual"}
    save(path, state)
    backend.review_output["blockers"] = [
        {"prs": [11], "title": "Failure", "detail": "Test failed."},
    ]
    review = backend.review

    def hold_after_review(value: dict[str, Any], directory: Path) -> dict[str, Any]:
        result = review(value, directory)
        backend.parent_hold = True
        return result

    monkeypatch.setattr(backend, "review", hold_after_review)
    result = run(path, backend, clock)
    assert result["events"][-1]["reason"] == "progression_held"
    assert not any(call[0] in {"repair", "merge"} for call in backend.calls)
    backend.parent_hold = False
    engine = Engine(path, backend, clock=clock, sleep=clock.sleep)
    engine.continue_run("Resume under the same agreement.")
    assert engine.run()["status"] == "completed"
    assert backend.review_count == 1


def test_blocker_retry_limit_keeps_the_unresolved_finding(tmp_path: Path) -> None:
    path, backend, clock = setup(tmp_path)
    state = read(path)
    state["targets"]["11"]["worker"] = {"kind": "manual"}
    save(path, state)
    backend.review_output["blockers"] = [
        {"prs": [11], "title": "Failure", "detail": "Test failed."},
    ]
    backend.blocker_status["B1"] = "objected"
    assert run(path, backend, clock)["events"][-1]["kind"] == "blocker_objection"
    for _ in range(3):
        engine = Engine(path, backend, clock=clock, sleep=clock.sleep)
        selected = module.blocker_resolution.decide(
            engine.state,
            {
                "schema_version": 1,
                "decisions": [
                    {
                        "pr": 11,
                        "id": "B1",
                        "action": "request_fix",
                        "reason": "Still reproducible.",
                    },
                ],
            },
            lambda pr: backend.heads[pr],
        )
        engine.continue_run("Parent requested the fix", prs=selected)
        result = engine.run()
    assert result["events"][-1]["reason"] == "blocker_repair_limit"
    assert result["events"][-1]["repair_usage"]["total"]["repairs"] == 3
    assert backend.repair_count[11] == 3
    assert not backend.merged
    engine = Engine(path, backend, clock=clock, sleep=clock.sleep)
    selected = module.blocker_resolution.decide(
        engine.state,
        {
            "schema_version": 1,
            "decisions": [
                {
                    "pr": 11,
                    "id": "B1",
                    "action": "request_fix",
                    "reason": "Continue after the limit.",
                }
            ],
        },
        lambda pr: backend.heads[pr],
    )
    backend.blocker_status.clear()
    engine.continue_run(
        "Parent approved another repair after inspecting the attempts.", prs=selected
    )
    assert engine.run()["status"] == "completed"
    assert backend.repair_count[11] == 4 and backend.review_count == 1


@pytest.mark.parametrize("completed", [False, True])
def test_archived_blocking_review_preserves_gate_and_continuation(
    tmp_path: Path, completed: bool
) -> None:
    path, backend, clock = setup(tmp_path)
    findings = [{"prs": [11], "title": "Old defect", "detail": "Observed the wrong player."}]
    state = read(path)
    state.update(
        status="completed" if completed else "parent_wait",
        review={
            "stage": "accepted" if completed else "parent_wait",
            "round": 1,
            "result": {"verdict": "major", "summary": "Old review", "major": findings},
        },
        review_history=[
            {
                "stage": "accepted",
                "round": 1,
                "result": {"verdict": "approve", "summary": "Old clean review", "major": []},
            },
        ],
    )
    if completed:
        state["review"]["major_repaired"] = "Prior continuation"
        state["targets"]["11"]["stage"] = "completed"
    save(path, state)
    before = path.read_bytes()
    engine = Engine(path, backend, clock=clock, sleep=clock.sleep)
    assert engine.state["review"]["result"] == {
        "summary": "Old review", "blockers": findings, "minors": [], "unchecked": [],
    }
    assert engine.state["review_history"][0]["result"]["blockers"] == []
    assert path.read_bytes() == before

    assert engine.run()["status"] == state["status"]
    assert not backend.merged
    if completed:
        assert engine.state["review"]["blocker_continuation"] == "Prior continuation"
    else:
        selected = module.blocker_resolution.decide(
            engine.state,
            {
                "schema_version": 1,
                "decisions": [
                    {
                        "pr": 11,
                        "id": "B1",
                        "action": "withdraw",
                        "reason": "Fixture proves counterexample",
                    },
                ],
            },
            lambda pr: backend.heads[pr],
        )
        engine.continue_run("Parent withdrew the archived finding", prs=selected)
        assert engine.run()["status"] == "completed"
        assert backend.merged == {11}
    assert backend.review_count == 0


def test_open_issue_after_merge_notifies_parent(tmp_path: Path) -> None:
    path, backend, clock = setup(tmp_path)
    backend.closed = False
    result = run(path, backend, clock)
    assert result["status"] == "parent_wait"
    assert result["targets"]["11"]["reason"] == "issue_not_completed"
    assert result["targets"]["11"]["resume_stage"] == "post_merge_wait"
    assert clock.sleeps == []
    assert backend.merged == {11}
    assert backend.repair_count[11] == 0


def test_conditional_rate_limit_wait(tmp_path: Path) -> None:
    path, backend, clock = setup(tmp_path)
    backend.rate_once = True
    assert run(path, backend, clock)["status"] == "completed"
    assert sum(clock.sleeps) == 180
    assert backend.review_count == 1 and backend.repair_count[11] == 0


def test_observation_retries_reset_after_a_successful_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, backend, clock = setup(tmp_path)
    backend.dependencies = [False, True]
    outcomes = iter(
        [
            github.GitHubHTTPError("pr", 502, "bad gateway"),
            github.GitHubHTTPError("pr", 503, "unavailable"),
            github.GitHubTransportError("pr", 1, "disconnect", "connection reset"),
            "ok",
            github.GitHubHTTPError("pr", 500, "internal error"),
            github.GitHubHTTPError("pr", 504, "gateway timeout"),
            "ok",
            "ok",
        ]
    )
    original_pr = backend.pr

    def pr(number: int) -> dict[str, Any]:
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return original_pr(number)

    monkeypatch.setattr(backend, "pr", pr)
    assert run(path, backend, clock)["status"] == "completed"
    assert clock.sleeps == [10, 20, 40, 60, 10, 20]
    assert "transient_error" not in read(path)["targets"]["11"]
    assert backend.repair_count[11] == 0


@pytest.mark.parametrize("stage", ["gate_wait", "dependency_wait", "post_merge_wait"])
def test_observation_retains_retry_budget_across_restart_and_pauses_at_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    path, backend, clock = setup(tmp_path)
    state = read(path)
    state["targets"]["11"]["stage"] = stage
    if stage == "post_merge_wait":
        state["targets"]["11"].update(merge_commit="a" * 40, merged_at=clock())
    save(path, state)
    error = github.GitHubHTTPError("observation", 503, "unavailable")

    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise error

    observation = {
        "gate_wait": "pr",
        "dependency_wait": "dependency",
        "post_merge_wait": "issues_completed",
    }[stage]
    monkeypatch.setattr(backend, observation, unavailable)

    def interrupt_poll(delay: float) -> None:
        target = read(path)["targets"]["11"]
        assert target["transient_error"]["retries"] == 1
        assert target["next_poll"] == clock() + 10
        clock.sleep(delay)
        raise InterruptedError("restart during backoff")

    with pytest.raises(InterruptedError, match="restart during backoff"):
        Engine(path, backend, clock=clock, sleep=interrupt_poll).run()
    result = run(path, backend, clock)
    target = read(path)["targets"]["11"]
    assert target["reason"] == "observation_failed"
    assert target["resume_stage"] == stage
    assert target["error"] == str(error)
    assert clock.sleeps == [10, 20, 40, 60, 60]
    assert result["events"][-1]["reason"] == "observation_failed"
    assert not backend.merged and backend.repair_count[11] == 0


@pytest.mark.parametrize(
    ("stage", "reason"),
    [
        ("gate_wait", "observation_failed"),
        ("merge_pending", "recovery_required"),
        ("repair_pending", "recovery_required"),
    ],
)
def test_permanent_read_and_pending_effect_failures_pause_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, reason: str
) -> None:
    path, backend, clock = setup(tmp_path)
    state = read(path)
    target = state["targets"]["11"]
    target["stage"] = stage
    if stage == "merge_pending":
        target["merge_head"] = backend.heads[11]
    elif stage == "repair_pending":
        target["attempts"] = [{"id": "saved-intent"}]
    save(path, state)
    error = github.GitHubHTTPError(
        "observation", 404 if stage == "gate_wait" else 502, "unavailable"
    )
    observations = []

    def unavailable(*args: Any) -> Any:
        observations.append(clock())
        raise error

    method = "recover_repair" if stage == "repair_pending" else "pr"
    monkeypatch.setattr(backend, method, unavailable)
    for _ in range(2):
        result = run(path, backend, clock)
        assert result["targets"]["11"]["reason"] == reason
        assert result["targets"]["11"]["error"] == str(error)
    assert observations == [1000]
    assert clock.sleeps == []
    assert not backend.merged and backend.repair_count[11] == 0


@pytest.mark.parametrize("when", ["before_review", "during_review", "during_merge"])
def test_transient_failure_only_retries_before_external_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    path, backend, clock = setup(tmp_path)
    effect = {
        "before_review": "human",
        "during_review": "review",
        "during_merge": "merge",
    }[when]
    original = getattr(backend, effect)
    failed = False

    def once(*args: Any) -> Any:
        nonlocal failed
        if not failed:
            failed = True
            if when == "during_merge":
                original(*args)  # The server applied the write before the error.
            raise github.GitHubHTTPError(effect, 502, "bad gateway")
        return original(*args)

    monkeypatch.setattr(backend, effect, once)
    result = run(path, backend, clock)
    if when == "before_review":
        assert result["status"] == "completed"
        assert backend.review_count == 1
        assert clock.sleeps == [10]
    else:
        assert result["status"] == "parent_wait"
        assert clock.sleeps == []
        if when == "during_review":
            assert result["events"][-1]["reason"].startswith("review_failed:")
        else:
            assert result["targets"]["11"]["reason"] == "recovery_required"
            assert [call[0] for call in backend.calls].count("merge") == 1
            assert not any(call[0] == "issues_completed" for call in backend.calls)


@pytest.mark.parametrize("effect", [False, True])
def test_lost_merge_response_never_resends(tmp_path: Path, effect: bool) -> None:
    path, backend, clock = setup(tmp_path)
    backend.lose_merge = True
    backend.merge_took_effect = effect
    result = run(path, backend, clock)
    assert result["status"] == ("completed" if effect else "parent_wait")
    if not effect:
        assert result["targets"]["11"]["reason"] == "recovery_required"
    run(path, backend, clock)
    assert len([c for c in backend.calls if c[0] == "merge"]) == 1


def test_interruption_at_worker_intent_requires_recovery_not_relaunch(
    tmp_path: Path,
) -> None:
    path, backend, clock = setup(tmp_path)
    backend.gates[11] = ["conflict"]
    backend.lose_repair = True
    result = run(path, backend, clock)
    assert result["targets"]["11"]["reason"] == "recovery_required"
    run(path, backend, clock)
    assert backend.repair_count[11] == 1


def test_restart_saved_gate_stage_without_reviewer(tmp_path: Path) -> None:
    path, backend, clock = setup(tmp_path)
    backend.dependencies = [False, True]

    def interrupted_sleep(seconds: float) -> None:
        assert read(path)["targets"]["11"]["stage"] == "dependency_wait"
        assert not list(tmp_path.glob("**/registry.lock"))
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        Engine(path, backend, clock=clock, sleep=interrupted_sleep).run()
    clock.now += 60
    assert run(path, backend, clock)["status"] == "completed"
    assert backend.review_count == 1


def test_merge_confirmation_requests_runtime_update_after_saving_the_merge(
    tmp_path: Path,
) -> None:
    path, backend, clock = setup(tmp_path, (11, 12))
    saved_stages: list[str] = []

    def kick() -> dict[str, Any]:
        # The merge is durable before the request; a crash here loses nothing.
        saved_stages.append(read(path)["targets"][str(len(saved_stages) + 11)]["stage"])
        return {"status": "requested", "unit": "fake.service"}

    backend.kick_runtime_update = kick  # type: ignore[method-assign]
    result = run(path, backend, clock)
    assert result["status"] == "completed"
    assert saved_stages == ["post_merge_wait", "post_merge_wait"]
    for number in ("11", "12"):
        assert result["targets"][number]["runtime_update"] == {
            "status": "requested",
            "unit": "fake.service",
            "at": clock.now,
        }


def test_failed_runtime_update_request_is_recorded_without_changing_the_merge(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, backend, clock = setup(tmp_path)
    backend.kick = {"status": "failed", "detail": "exit 5: Unit not found"}
    result = run(path, backend, clock)
    target = result["targets"]["11"]
    assert result["status"] == "completed" and backend.merged == {11}
    assert (target["stage"], target["merge_commit"]) == ("completed", "a" * 40)
    assert target["runtime_update"]["status"] == "failed"
    assert "runtime update request failed: exit 5" in capsys.readouterr().err
    assert len(backend.kicks) == 1


def test_persisted_checkout_interruption_waits_for_the_parent(tmp_path: Path) -> None:
    # Controllers that ran from the checkout before tl persisted this flag.
    path, backend, clock = setup(tmp_path)
    state = read(path)
    state["checkout_interrupted"] = True
    save(path, state)
    gate = importlib.import_module("lib.ops_review.merge_gate_impl")
    assert gate.wait(path, after=0)["status"] == state["status"]
    assert run(path, backend, clock).get("checkout_interrupted") is True
    assert not backend.merged and not backend.kicks
    resumed = Engine(path, backend, clock=clock, sleep=clock.sleep)
    resumed.continue_run("Resume the saved progression under tl")
    result = resumed.run()
    assert result["status"] == "completed" and "checkout_interrupted" not in result
    assert backend.merged == {11}


def test_get_scope_ignores_unrelated_issues(tmp_path: Path) -> None:
    traces = []
    for count in (0, 2000):
        path, backend, clock = setup(tmp_path, (11, 12, 13))
        backend.unrelated_issues = count
        run(path, backend, clock)
        traces.append(
            copy.deepcopy(
                [
                    c
                    for c in backend.calls
                    if c[0]
                    in {
                        "pr",
                        "human",
                        "dependencies",
                        "issues_completed",
                    }
                ]
            )
        )
    assert traces[0] == traces[1]
    assert json.loads(path.read_text())["status"] == "completed"


@pytest.mark.parametrize(
    "stage", ["requested", "merge_pending", "repair_pending", "post_merge_wait"]
)
def test_human_control_pauses_saved_stages_before_further_effects(
    tmp_path: Path, stage: str
) -> None:
    path, backend, clock = setup(tmp_path)
    saved = read(path)
    if stage != "requested":
        saved["review"].update(stage="accepted", result=backend.review_output)
        target = saved["targets"]["11"]
        target["stage"] = stage
        if stage == "repair_pending":
            target["attempts"] = [{"id": "saved-intent", "details": {"reason": "conflict"}}]
        elif stage in {"merge_pending", "post_merge_wait"}:
            target["merge_head"] = target["head_sha"]
            if stage == "post_merge_wait":
                target["merge_commit"] = "a" * 40
    save(path, saved)
    backend.stops.add(11)
    result = run(path, backend, clock)
    assert result["status"] == "parent_wait"
    assert backend.review_count == 0 and backend.repair_count[11] == 0
    assert not any(
        c[0] in {"merge", "recover_repair", "issues_completed"}
        for c in backend.calls
    )


def test_dependency_wait_preserves_independent_progress_and_merge_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, backend, clock = setup(tmp_path, (11, 12, 13))

    def dependencies(target: dict[str, Any]) -> bool:
        backend.calls.append(("dependencies", target["number"]))
        return target["number"] != 11 or 12 in backend.merged

    monkeypatch.setattr(backend, "dependency", dependencies)
    assert run(path, backend, clock)["status"] == "completed"
    assert [c[1] for c in backend.calls if c[0] == "merge"] == [12, 13, 11]
    assert backend.review_count == 1 and not any(backend.repair_count.values())
    assert clock.sleeps == [60]


class KnowledgeBackend(Backend):
    def __init__(self, numbers: tuple[int, ...] = (11,)) -> None:
        super().__init__(numbers)
        self.verifications: dict[int, list[str]] = {n: ["success"] for n in numbers}

    def knowledge_verify(self, pr: dict[str, Any]) -> dict[str, Any]:
        status = self.next(self.verifications[11])
        return {
            "status": status,
            "head": pr["head"]["sha"],
            "base_sha": "b" * 40,
            "merge_sha": "c" * 40,
            "reasons": [] if status == "success" else ["kg_validate failed (exit 1)"],
        }

    def merge_knowledge(
        self,
        state: dict[str, Any],
        target: dict[str, Any],
        verification: dict[str, Any],
        record_intent: Any,
    ) -> None:
        record_intent(verification["base_sha"], verification["base_sha"])
        self.merge(target, verification["head"])

    def confirm_knowledge(self, target: dict[str, Any], pr: dict[str, Any]) -> None:
        self.calls.append(("confirm_knowledge", target["number"]))

    def issue_states(self, issues: list[int]) -> dict[str, Any]:
        state = (
            {"state": "closed", "state_reason": "completed"}
            if self.closed
            else {"state": "open", "state_reason": None}
        )
        return {str(n): dict(state) for n in issues}


def knowledge_setup(tmp_path: Path) -> tuple[Path, KnowledgeBackend, Clock]:
    path, _, clock = setup(tmp_path)
    request = read(path)["request"]
    request.update(kind="knowledge_merge", evidence="受入と実行結果を照合済み")
    request["prs"][0]["related_issues"] = [111]
    save(path, new_state(request, owner="codex:test", generation=1))
    return path, KnowledgeBackend(), clock


@pytest.mark.parametrize("point", ["regular", "knowledge", "knowledge_final"])
@pytest.mark.parametrize("resolves", [False, True])
def test_unknown_mergeability_retries_without_starting_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point: str, resolves: bool
) -> None:
    path, backend, clock = (
        setup(tmp_path) if point == "regular" else knowledge_setup(tmp_path)
    )
    unknown = "mergeability_unknown"
    if point == "knowledge_final":
        assert isinstance(backend, KnowledgeBackend)
        merge = backend.merge_knowledge
        reasons: list[str | None] = [unknown, None] if resolves else [unknown]

        def final_check(*args: Any) -> None:
            if backend.next(reasons) == unknown:
                raise module.MergeHold(unknown, retry=True)
            merge(*args)

        monkeypatch.setattr(backend, "merge_knowledge", final_check)
    else:
        backend.gates[11] = [unknown, None] if resolves else [unknown]
    result = run(path, backend, clock)
    target = read(path)["targets"]["11"]
    assert backend.repair_count[11] == 0 and target["attempts"] == []
    if resolves:
        assert result["status"] == "completed"
        assert clock.sleeps == [5]
        assert "mergeability_retries" not in target
    else:
        assert target["reason"] == unknown and target["resume_stage"] == "gate_wait"
        assert result["events"][-1]["reason"] == unknown
        assert clock.sleeps == [5, 10, 15, 30, 30, 60]
        assert target["mergeability_retries"] == 6
        assert not backend.merged


def test_mergeability_retry_survives_restart_and_resets_for_a_new_unknown(
    tmp_path: Path,
) -> None:
    path, backend, clock = setup(tmp_path)
    backend.gates[11] = ["mergeability_unknown", None, "mergeability_unknown", None]
    backend.dependencies = [False, True]

    def interrupt(delay: float) -> None:
        target = read(path)["targets"]["11"]
        assert target["stage"] == "gate_wait" and target["mergeability_retries"] == 1
        assert target["next_poll"] == clock() + 5
        clock.sleep(delay)
        raise InterruptedError("restart during mergeability calculation")

    with pytest.raises(
        InterruptedError, match="restart during mergeability calculation"
    ):
        Engine(path, backend, clock=clock, sleep=interrupt).run()
    assert run(path, backend, clock)["status"] == "completed"
    assert clock.sleeps == [5, 60, 5]
    assert backend.repair_count[11] == 0


def test_unsuccessful_knowledge_verification_does_not_merge_or_repair(
    tmp_path: Path,
) -> None:
    path, backend, clock = knowledge_setup(tmp_path)
    backend.verifications[11] = ["failure"]
    engine = Engine(path, backend, clock=clock, sleep=clock.sleep)
    engine.step(engine.state["targets"]["11"])
    target = read(path)["targets"]["11"]
    assert target["stage"] == "parent_wait"
    assert target["resume_stage"] == "gate_wait"
    assert target["reason"] == "knowledge_validation_failed: kg_validate failed (exit 1)"
    assert target["knowledge_verification"]["reasons"] == ["kg_validate failed (exit 1)"]
    assert not backend.merged and backend.repair_count[11] == 0


def test_knowledge_merge_waits_for_issue_close_without_another_submission(
    tmp_path: Path,
) -> None:
    path, backend, clock = knowledge_setup(tmp_path)
    backend.closed = False

    def interrupted(delay: float) -> None:
        clock.sleep(delay)
        raise InterruptedError("controller interrupted while waiting")

    with pytest.raises(InterruptedError):
        Engine(path, backend, clock=clock, sleep=interrupted).run()
    saved = read(path)["targets"]["11"]
    assert saved["stage"] == "post_merge_wait"
    assert saved["issue_states"]["111"]["state"] == "open"
    assert not saved.get("issues_confirmed")
    backend.closed = True
    verified = Engine(path, backend, clock=clock, sleep=clock.sleep).run()
    target = verified["targets"]["11"]
    assert verified["status"] == "completed"
    assert target["issues_confirmed"] is True and "main_ci" not in target
    assert [c[0] for c in backend.calls].count("merge") == 1
    assert [c[0] for c in backend.calls].count("confirm_knowledge") == 2
    assert backend.review_count == 0


def test_knowledge_issue_close_wait_pauses_at_its_deadline(tmp_path: Path) -> None:
    path, backend, clock = knowledge_setup(tmp_path)
    backend.closed = False
    result = run(path, backend, clock)
    target = result["targets"]["11"]
    assert target["reason"] == "issue_not_completed"
    assert target["resume_stage"] == "post_merge_wait"
    assert sum(clock.sleeps) == module.ISSUE_CLOSE_TIMEOUT
    assert [c[0] for c in backend.calls].count("merge") == 1
