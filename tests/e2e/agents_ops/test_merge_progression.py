"""Automatic merge contracts through the persisted controller, with fake external I/O.

GitHub, reviewer/repair agent and clock are injected. State writes and restarts
are real; no live GitHub, agent, GPU or timed waits are used.
"""

from __future__ import annotations

import copy
import fcntl
import importlib
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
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
        self.checks: dict[int, list[str]] = {n: ["success"] for n in numbers}
        self.gates: dict[int, list[str | None]] = {n: [None] for n in numbers}
        self.stops: set[int] = set()
        self.merged: set[int] = set()
        self.reports: list[str] = ["repaired"]
        self.reviews: list[str] = ["approve"]
        self.dependencies: list[bool] = [True]
        self.mergeable: dict[int, bool | None] = dict.fromkeys(numbers, True)
        self.closed = True
        self.local_error: str | None = None
        self.rate_once = False
        self.lose_merge = False
        self.merge_took_effect = True
        self.lose_repair = False
        self.recovered: dict[str, Any] | None = None
        self.unrelated_issues = 0
        self.review_count = 0
        self.repair_count: dict[int, int] = dict.fromkeys(numbers, 0)

    @staticmethod
    def next(values: list[T]) -> T:
        return values.pop(0) if len(values) > 1 else values[0]

    def local(self, state: dict[str, Any]) -> str | None:
        self.calls.append(("local",))
        return self.local_error

    def review(self, state: dict[str, Any], directory: Path) -> dict[str, Any]:
        self.calls.append(("review",))
        self.review_count += 1
        verdict = self.next(self.reviews)
        return {
            "verdict": verdict,
            "major": []
            if verdict == "approve"
            else [{"prs": [11], "description": "incorrect result"}],
        }

    def pr(self, number: int) -> dict[str, Any]:
        self.calls.append(("pr", number))
        return {
            "number": number,
            "head": {"sha": self.heads[number]},
            "merged": number in self.merged,
            "merge_commit_sha": "a" * 40 if number in self.merged else None,
            "mergeable": self.mergeable[number],
        }

    def ci(self, number: int, head: str) -> dict[str, Any]:
        self.calls.append(("ci", number, head))
        if self.rate_once:
            self.rate_once = False
            raise RateWait(1180.0, "primary")
        # "missing" is a HEAD whose pull_request workflow never started.
        observed = self.next(self.checks[number])
        status, reasons = {
            "success": ("success", []),
            "failure": ("failure", ["ci_python_failure"]),
            "pending": ("pending", ["ci_python_pending"]),
            "missing": ("pending", ["ci_python_missing"]),
        }[observed]
        return {"status": status, "head": head, "checks": [], "reasons": reasons}

    def shape(self, target: dict[str, Any], pr: dict[str, Any]) -> str | None:
        self.calls.append(("shape", target["number"]))
        return self.next(self.gates[target["number"]])

    def human(self, state: dict[str, Any], target: dict[str, Any]) -> str | None:
        self.calls.append(("human", target["number"]))
        return "needs-human" if target["number"] in self.stops else None

    def dependency(self, target: dict[str, Any]) -> bool:
        self.calls.append(("dependencies", target["number"]))
        return self.next(self.dependencies)

    def failure(self, target: dict[str, Any], ci: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("failure_logs", target["number"]))
        return {"failed_jobs": [{"name": "tests", "log": "assertion failed"}]}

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
    # Only the PR HEAD's CI is observed; the merge commit's main CI is not awaited.
    assert [c for c in backend.calls if c[0] == "ci"] == [("ci", 11, "1" * 40)]
    assert clock.sleeps == []
    assert ("issues_completed", 11) in backend.calls
    assert "main_ci" not in result["targets"]["11"]
    assert backend.calls[-1] == ("notify", "completed")
    assert read(path)["events"][-1]["delivered"] is True


def test_ci_and_conflict_repairs_change_head_without_rereview_or_resolve(
    tmp_path: Path,
) -> None:
    path, backend, clock = setup(tmp_path)
    head = backend.heads[11]
    backend.checks[11] = ["pending", "failure", "success"]
    backend.gates[11] = ["conflict", None]
    assert run(path, backend, clock)["status"] == "completed"
    assert backend.review_count == 1
    assert backend.repair_count[11] == 2
    relevant = [c for c in backend.calls if c[0] in {"review", "ci", "repair"}]
    assert relevant[:3] == [("review",), ("ci", 11, head), ("ci", 11, head)]
    repairs = [c for c in backend.calls if c[0] == "repair"]
    assert repairs[0][3]["reason"] == "ci_failure" and repairs[0][3]["head"] == head
    assert repairs[0][3]["failed_jobs"][0]["log"] == "assertion failed"
    assert repairs[1][3]["reason"] == "conflict"
    assert [c for c in backend.calls if c[0] == "merge"] == [
        ("merge", 11, backend.heads[11])
    ]


def test_conflict_without_started_ci_repairs_then_waits_for_new_head_ci(
    tmp_path: Path,
) -> None:
    # GitHub starts no pull_request workflow for a conflicting HEAD. The
    # controller must not wait for the CI timeout on a check that never runs.
    path, backend, clock = setup(tmp_path)
    head = backend.heads[11]
    backend.checks[11] = ["missing", "pending", "success"]
    backend.mergeable[11] = False
    result = run(path, backend, clock)
    assert result["status"] == "completed"
    repairs = [c for c in backend.calls if c[0] == "repair"]
    assert len(repairs) == 1
    assert repairs[0][3] == {"reason": "conflict", "head": head}
    fixed = backend.heads[11]
    assert [c for c in backend.calls if c[0] == "ci"] == [
        ("ci", 11, head),
        ("ci", 11, fixed),
        ("ci", 11, fixed),
    ]
    assert [c for c in backend.calls if c[0] == "merge"] == [("merge", 11, fixed)]
    assert clock.sleeps == [60]
    assert backend.review_count == 1


@pytest.mark.parametrize("mergeable", [True, None])
def test_missing_ci_without_a_known_conflict_keeps_waiting(
    tmp_path: Path, mergeable: bool | None
) -> None:
    path, backend, clock = setup(tmp_path)
    backend.checks[11] = ["missing", "missing", "success"]
    backend.mergeable[11] = mergeable
    if mergeable is None:
        # GitHub's mergeability calculation finishes before the merge check.
        backend.gates[11] = [None]
    result = run(path, backend, clock)
    assert result["status"] == "completed"
    assert backend.repair_count[11] == 0
    assert clock.sleeps == [60, 60]
    assert [c for c in backend.calls if c[0] == "merge"] == [
        ("merge", 11, backend.heads[11])
    ]


def test_running_ci_on_a_conflicting_head_finishes_before_conflict_repair(
    tmp_path: Path,
) -> None:
    # A started check still reports a result; the conflict is repaired after it.
    path, backend, clock = setup(tmp_path)
    head = backend.heads[11]
    backend.checks[11] = ["pending", "success"]
    backend.mergeable[11] = False
    backend.gates[11] = ["conflict", None]
    assert run(path, backend, clock)["status"] == "completed"
    repairs = [c for c in backend.calls if c[0] == "repair"]
    assert [r[3] for r in repairs] == [{"reason": "conflict", "head": head}]
    assert clock.sleeps == [60]


def test_three_repairs_per_pr_other_pr_continues(tmp_path: Path) -> None:
    path, backend, clock = setup(tmp_path, (11, 12))
    backend.checks[11] = ["failure", "success", "failure", "failure"]
    backend.gates[11] = ["draft"]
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
        backend.checks[11] = ["failure"]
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
    backend.checks[11] = ["pending", "success"]
    backend.dependencies = [False, True]
    assert run(path, backend, clock)["status"] == "completed"
    first_ci = next(i for i, c in enumerate(backend.calls) if c[0] == "ci")
    assert backend.calls[first_ci + 1][0] == "local"
    ordered = [
        c[0] for c in backend.calls[first_ci + 1 :] if c[0] not in {"pr", "notify"}
    ]
    assert ordered[:5] == ["local", "ci", "shape", "human", "dependencies"]
    assert backend.repair_count[11] == 0
    assert clock.sleeps == [60, 60]


def continue_run(path: Path, backend: Backend, clock: Clock) -> dict[str, Any]:
    engine = Engine(path, backend, clock=clock, sleep=clock.sleep)
    engine.continue_run("Continue after inspecting the repair attempt")
    return cast(dict[str, Any], engine.run())


def test_failed_repair_turn_returns_to_parent_then_reads_the_current_head(
    tmp_path: Path,
) -> None:
    path, backend, clock = setup(tmp_path)
    backend.checks[11] = ["failure", "success"]
    backend.reports = ["failed"]
    result = run(path, backend, clock)
    target = result["targets"]["11"]
    assert result["status"] == "parent_wait"
    assert target["reason"] == "repair_failed: repair runtime ended with cli_error"
    assert target["resume_stage"] == "ci_wait"
    assert target["attempts"][-1]["report"]["outcome"] == "failed"
    # The parent pushes a fix; continuing observes that HEAD's CI and merges.
    fixed = "f" * 40
    backend.heads[11] = fixed
    result = continue_run(path, backend, clock)
    assert result["status"] == "completed"
    assert backend.repair_count[11] == 1
    assert [c for c in backend.calls if c[0] == "merge"] == [("merge", 11, fixed)]


def test_failed_repair_turns_count_toward_the_repair_limit(tmp_path: Path) -> None:
    path, backend, clock = setup(tmp_path)
    backend.checks[11] = ["failure"]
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
    backend.checks[11] = ["failure", "success"]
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


@pytest.mark.parametrize("ci_outcome", ["success", "failure"])
def test_major_requires_explicit_continue_without_restarting_review(
    tmp_path: Path, ci_outcome: str
) -> None:
    path, backend, clock = setup(tmp_path)
    backend.reviews = ["major", "approve"]
    assert run(path, backend, clock)["status"] == "parent_wait"
    assert not backend.merged
    assert run(path, backend, clock)["status"] == "parent_wait"
    assert not any(c[0] == "ci" for c in backend.calls)
    fixed_head = "b" * 40
    backend.heads[11] = fixed_head
    backend.checks[11] = ["pending", ci_outcome, "success"]
    engine = Engine(path, backend, clock=clock, sleep=clock.sleep)
    engine.continue_run("major repaired")
    assert engine.run()["status"] == "completed"
    assert backend.review_count == 1
    ci_and_effects = [c for c in backend.calls if c[0] in {"ci", "repair", "merge"}]
    assert ci_and_effects[:2] == [("ci", 11, fixed_head), ("ci", 11, fixed_head)]
    if ci_outcome == "failure":
        effect, pr, _, details = ci_and_effects[2]
        assert (effect, pr, details["reason"], details["head"]) == (
            "repair",
            11,
            "ci_failure",
            fixed_head,
        )
        assert backend.heads[11] != fixed_head
        assert ci_and_effects[3:] == [
            ("ci", 11, backend.heads[11]),
            ("merge", 11, backend.heads[11]),
        ]
    else:
        assert ci_and_effects[2:] == [("merge", 11, fixed_head)]
    assert read(path)["decisions"][-1]["changes"]["11"]["files"] == 2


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


def test_conditional_rate_limit_wait_and_ci_timeout(tmp_path: Path) -> None:
    path, backend, clock = setup(tmp_path)
    backend.rate_once = True
    assert run(path, backend, clock)["status"] == "completed"
    assert sum(clock.sleeps) == 180
    path, backend, clock = setup(tmp_path)
    backend.checks[11] = ["pending"]
    result = run(path, backend, clock)
    assert result["targets"]["11"]["reason"] == "ci_timeout"
    assert sum(clock.sleeps) == 6 * 3600
    assert backend.review_count == 1 and backend.repair_count[11] == 0


def test_observation_retries_reset_after_a_successful_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, backend, clock = setup(tmp_path)
    outcomes = iter(
        [
            github.GitHubHTTPError("checks", 502, "bad gateway"),
            github.GitHubHTTPError("checks", 503, "unavailable"),
            github.GitHubTransportError("checks", 1, "disconnect", "connection reset"),
            "pending",
            github.GitHubHTTPError("checks", 500, "internal error"),
            github.GitHubHTTPError("checks", 504, "gateway timeout"),
            "success",
        ]
    )

    def ci(number: int, head: str) -> dict[str, Any]:
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        reasons = ["ci_python_pending"] if outcome == "pending" else []
        return {"status": outcome, "head": head, "checks": [], "reasons": reasons}

    monkeypatch.setattr(backend, "ci", ci)
    assert run(path, backend, clock)["status"] == "completed"
    assert clock.sleeps == [10, 20, 40, 60, 10, 20]
    assert "transient_error" not in read(path)["targets"]["11"]
    assert backend.repair_count[11] == 0


@pytest.mark.parametrize("stage", ["ci_wait", "dependency_wait", "post_merge_wait"])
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
        "ci_wait": "ci",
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
        ("ci_wait", "observation_failed"),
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
        "observation", 404 if stage == "ci_wait" else 502, "unavailable"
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
    backend.checks[11] = ["failure"]
    backend.lose_repair = True
    result = run(path, backend, clock)
    assert result["targets"]["11"]["reason"] == "recovery_required"
    run(path, backend, clock)
    assert backend.repair_count[11] == 1


@pytest.fixture
def guarded_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = tmp_path / "main-checkout"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Checkout Test",
            "-c",
            "user.email=checkout@example.invalid",
            "commit",
            "--quiet",
            "--allow-empty",
            "-m",
            "baseline",
        ],
        check=True,
    )
    checkout = importlib.import_module("lib.checkout_lock")
    monkeypatch.setattr(checkout, "code_root", lambda: root)
    checkout.guard_interactive_cli()
    try:
        yield root / ".git/ops-code.lock"
    finally:
        checkout._release_cli_lock()


def test_restart_saved_ci_stage_without_reviewer_and_releases_checkout_while_waiting(
    tmp_path: Path, guarded_checkout: Path
) -> None:
    path, backend, clock = setup(tmp_path)
    backend.checks[11] = ["pending", "success"]

    def interrupted_sleep(seconds: float) -> None:
        assert read(path)["targets"]["11"]["stage"] == "ci_wait"
        assert not list(tmp_path.glob("**/registry.lock"))
        with guarded_checkout.open("a") as updater:
            fcntl.flock(updater, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        Engine(path, backend, clock=clock, sleep=interrupted_sleep).run()
    with guarded_checkout.open("a") as updater, pytest.raises(BlockingIOError):
        fcntl.flock(updater, fcntl.LOCK_EX | fcntl.LOCK_NB)
    clock.now += 60
    assert run(path, backend, clock)["status"] == "completed"
    assert backend.review_count == 1


def test_wait_merge_releases_checkout_until_the_next_event(
    tmp_path: Path, guarded_checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _, _ = setup(tmp_path)
    gate = importlib.import_module("lib.ops_review.merge_gate_impl")

    def pause(_: float) -> None:
        with guarded_checkout.open("a") as updater:
            fcntl.flock(updater, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state = read(path)
            state["events"].append({"id": 2, "kind": "completed"})
            save(path, state)

    monkeypatch.setattr(gate, "time", SimpleNamespace(sleep=pause))
    assert gate.wait(path, after=1)["events"] == [{"id": 2, "kind": "completed"}]


def test_checkout_update_during_ci_wait_notifies_and_resumes_same_progression(
    tmp_path: Path, guarded_checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    initial, backend, clock = setup(tmp_path)
    state = read(initial)
    settings = importlib.import_module("lib.review_settings")
    state.update(checkout=str(guarded_checkout.parents[1]), options={})
    state["request"].update(
        instruction="Review the saved CI progression",
        review_selection=settings.choose(settings.load_policy()),
        authorization={
            "generation": 1,
            "execution_basis_sha256": "1" * 64,
            "execution_basis_kind": "human_agreement",
        },
    )
    for pr in (state["request"]["prs"][0], state["targets"]["11"]):
        pr.update(branch="feature", base_ref="main", dependencies=[], worker=None)
    path = tmp_path / "progressions" / state["id"] / "state.json"
    save(path, state)
    backend.checks[11] = ["pending"]
    gate = importlib.import_module("lib.ops_review.merge_gate_impl")
    live = importlib.import_module("lib.ops_review.progression_backend")

    def update(seconds: float) -> None:
        with guarded_checkout.open("a") as updater:
            fcntl.flock(updater, fcntl.LOCK_EX | fcntl.LOCK_NB)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(guarded_checkout.parents[1]),
                    "-c",
                    "user.name=Checkout Test",
                    "-c",
                    "user.email=checkout@example.invalid",
                    "commit",
                    "--quiet",
                    "--allow-empty",
                    "-m",
                    "git-sync update",
                ],
                check=True,
            )
        clock.sleep(seconds)

    def deliver(command: list[str], *, timeout: int, check: bool) -> None:
        assert timeout == 60 and check
        assert command[-1] == "--deliver-checkout-interruption"
        paused = read(path)
        assert paused["status"] == "parent_wait"
        assert paused["events"][-1]["delivered"] is False
        assert not [call for call in backend.calls if call[0] == "notify"]
        # Exercise the delivery-only entry after the old controller released its lock.
        with monkeypatch.context() as child:
            child.setattr(sys, "argv", command[1:])
            assert gate.main() == 0

    monkeypatch.setattr(live, "LiveBackend", lambda *_: backend)
    monkeypatch.setattr(
        gate,
        "Engine",
        lambda path, backend, state: Engine(
            path, backend, state=state, clock=clock, sleep=update
        ),
    )
    monkeypatch.setattr(
        gate,
        "subprocess",
        SimpleNamespace(run=deliver, SubprocessError=subprocess.SubprocessError),
    )
    monkeypatch.setattr(sys, "argv", ["merge_gate.py", "--state", str(path)])
    assert gate.main() == 75
    paused = read(path)
    target = paused["targets"]["11"]
    assert (target["stage"], target["resume_stage"]) == ("parent_wait", "ci_wait")
    assert target["ci"]["status"] == "pending"
    assert not backend.merged
    (notice,) = paused["events"]
    assert notice["kind"] == "parent_wait" and notice["delivered"] is True
    assert "checkout HEAD changed during wait" in notice["reason"]
    assert gate.wait(path, after=notice["id"])["status"] == "parent_wait"
    assert [call for call in backend.calls if call[0] == "notify"] == [
        ("notify", "parent_wait"),
    ]
    assert run(path, backend, clock)["status"] == "parent_wait"

    backend.checks[11] = ["success"]
    resumed = Engine(path, backend, clock=clock, sleep=clock.sleep)
    resumed.continue_run("Resume the saved CI wait from the new checkout")
    assert resumed.run()["status"] == "completed"
    assert backend.review_count == 1
    assert [call for call in backend.calls if call[0] == "merge"] == [
        ("merge", 11, backend.heads[11]),
    ]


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
                        "ci",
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
        saved["review"].update(
            stage="accepted", result={"verdict": "approve", "major": []}
        )
        target = saved["targets"]["11"]
        target["stage"] = stage
        if stage == "repair_pending":
            target["attempts"] = [{"id": "saved-intent", "details": {"reason": "ci_failure"}}]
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
    def knowledge_ci(self, pr: dict[str, Any]) -> dict[str, Any]:
        return {
            "status": self.next(self.checks[11]),
            "head": pr["head"]["sha"],
            "base_sha": "b" * 40,
            "reasons": ["Knowledge library result unavailable"],
        }

    def merge_knowledge(
        self,
        state: dict[str, Any],
        target: dict[str, Any],
        ci: dict[str, Any],
        record_intent: Any,
    ) -> None:
        record_intent(ci["base_sha"], ci["base_sha"])
        self.merge(target, ci["head"])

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
        assert target["reason"] == unknown and target["resume_stage"] == "ci_wait"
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
        assert target["stage"] == "ci_wait" and target["mergeability_retries"] == 1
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


@pytest.mark.parametrize(
    ("status", "stage"), [("pending", "ci_wait"), ("failure", "parent_wait")]
)
def test_unsuccessful_knowledge_ci_does_not_merge_or_repair(
    tmp_path: Path, status: str, stage: str
) -> None:
    path, backend, clock = knowledge_setup(tmp_path)
    backend.checks[11] = [status]
    engine = Engine(path, backend, clock=clock, sleep=clock.sleep)
    engine.step(engine.state["targets"]["11"])
    target = read(path)["targets"]["11"]
    assert target["stage"] == stage
    assert target["ci"]["reasons"] == ["Knowledge library result unavailable"]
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
