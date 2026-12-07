"""The progression consumes #2175's actual manual resume and dispatcher notices."""

from __future__ import annotations

import fcntl
import importlib
import json
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from types import SimpleNamespace
from typing import Any, cast

import pytest

from tests.e2e.agents_ops.test_manual_worker_runs import latest, run, store, task
from tests.e2e.agents_ops.test_manual_worker_runs import reserved as reserved
from tests.e2e.agents_ops.test_merge_progression import Backend, Clock
from tests.e2e.agents_ops.test_parent_session import ParentEnv
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.e2e.agents_ops.test_repair_workers import creating_worker
from tests.support.agents_ops.runtime_dev import use_repository
from tests.support.time_limit import time_limit


def live_adapter(p: ParentEnv, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A progression state whose PR 42 is owned by p's creating manual worker."""
    authorization = importlib.import_module("parent.execution").authorization
    GitHub = importlib.import_module("parent.github").GitHub
    ParentSession = importlib.import_module("parent.session").ParentSession
    progression = importlib.import_module("lib.ops_review.progression")
    new_state, save = progression.new_state, progression.save
    LiveBackend = importlib.import_module(
        "lib.ops_review.progression_backend"
    ).LiveBackend

    first = creating_worker(p)
    before = json.loads((first / "result.json").read_text())
    for key, value in p.env.items():
        monkeypatch.setenv(key, value)
    use_repository(monkeypatch, p.repo)
    monkeypatch.setenv("AGENT_AUTO_MERGE", "1")
    api = importlib.import_module("parent.manual_workers")
    monkeypatch.setattr(api, "RUNNER", p.root / "fake-runner")
    registry = store(p)
    monkeypatch.setenv("MANUAL_STATE_DIR", str(registry.directory))
    monkeypatch.setenv("MANUAL_RUNNER_CALLS", str(p.root / "runner-calls.jsonl"))
    monkeypatch.setenv("MANUAL_RUNNER_PROMPTS", str(p.root / "runner-prompts.jsonl"))
    identity = "claude:" + p.env["CLAUDE_CODE_SESSION_ID"]
    with registry.locked():
        session = ParentSession(GitHub("o/r", store=registry), registry, 1, identity)
        auth = authorization(session)
    request = {
        "schema_version": 4,
        "review_run_id": "parent-1-" + "1" * 32,
        "repo": "o/r",
        "parent_issue": 1,
        "authorization": auth,
        "prs": [
            {
                "number": 42,
                "issues": [10],
                "worker": {
                    "kind": "manual",
                    "child": 10,
                    "delegation_id": task(p)["delegation_id"],
                },
            }
        ],
    }
    state = new_state(request, owner=identity, generation=auth["generation"])
    state.update(checkout=str(p.repo), options={})
    path = registry.directory / "progressions" / state["id"] / "state.json"
    path.parent.mkdir(parents=True)
    save(path, state)
    return SimpleNamespace(
        api=api,
        backend=LiveBackend(state, registry),
        before=before,
        state=state,
        target=state["targets"]["42"],
    )


@pytest.mark.parametrize("outcome", ["repaired", "needs_parent", "launcher_timeout"])
def test_live_adapter_resumes_creating_session_and_consumes_strict_report(
    reserved: ParentEnv, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    p = reserved
    live = live_adapter(p, monkeypatch)
    api, backend, before, state = live.api, live.backend, live.before, live.state
    head = p.state()["prs"][0]["head"]["sha"]
    report = {
        "schema_version": 1,
        "repair_id": "repair-1",
        "pr": 42,
        "outcome": outcome,
        "head_sha": head,
        "summary": "Fixed test import" if outcome == "repaired" else "Needs a decision",
        "verification": ["pytest passed"],
        "parent_request": None
        if outcome == "repaired"
        else "Which behavior is intended?",
    }
    monkeypatch.setenv("MANUAL_PLANNING_FINAL", json.dumps(report))
    attempt = {
        "id": "repair-1",
        "details": {"reason": "merge_conflict", "pr": 42},
    }
    before_reads = len(p.calls())
    if outcome == "launcher_timeout":
        runtime = importlib.import_module("parent.improvement_runtime")
        monkeypatch.setattr(api, "MANUAL_REPAIR_TIMEOUT", 0.6)
        monkeypatch.setattr(runtime, "REPAIR_LAUNCHER_OVERHEAD", 0.4)
        monkeypatch.setattr(runtime, "REPAIR_TERMINATE_GRACE", 0.2)
        # The runner holds this lock until it is killed: SIGTERM is ignored.
        lock = p.root / "repair-runner.lock"
        ready = p.root / "held-repair-lock"
        original = api.RUNNER.with_name("ordinary-runner")
        api.RUNNER.rename(original)
        api.RUNNER.write_text(
            f"#!{sys.executable}\n"
            "import fcntl, os, pathlib, signal, sys\n"
            "if '--repair-id' not in sys.argv:\n"
            f"    os.execv({str(original)!r}, [{str(original)!r}, *sys.argv[1:]])\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            f"with open({str(lock)!r}, 'a') as handle:\n"
            "    fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)\n"
            f"    pathlib.Path({str(ready)!r}).touch()\n"
            "    signal.pause()\n"
        )
        api.RUNNER.chmod(0o700)
        with pytest.raises(ValueError, match="manual repair launcher exceeded 1.0s"):
            backend.repair(state, state["targets"]["42"], attempt)
        assert ready.is_file()
        with lock.open("a") as updater:
            fcntl.flock(updater, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = task(p)
        assert current["repair_attempts"]["repair-1"]["launch_state"] == "starting"
        assert "worker_ended" not in current
        runtime_api = importlib.import_module("dispatcher.runtime")
        monkeypatch.setattr(
            runtime_api.Runtime,
            "inspect",
            lambda *_, **__: {
                "record": {"result": "running"},
                "summary": {"runner_alive": False},
            },
        )
        assert backend.recover_repair(state, state["targets"]["42"], attempt) is None
        return

    returned = backend.repair(state, state["targets"]["42"], attempt)
    assert returned == report
    assert backend.recover_repair(state, state["targets"]["42"], attempt) == report
    after = json.loads((latest(p) / "result.json").read_text())
    assert after["runtime"]["session_id"] == before["runtime"]["session_id"]
    assert (
        after["contract"]["settings"]["selected"]["model"]
        == before["contract"]["settings"]["selected"]["model"]
    )
    assert after["contract"]["settings"]["selected"]["effort"] == "high"
    first_call, repair_call = [
        json.loads(line)
        for line in (p.root / "runner-calls.jsonl").read_text().splitlines()
    ]
    assert "--timeout" not in first_call
    assert repair_call[repair_call.index("--timeout") + 1] == "1800"
    assert not any(
        arg.partition("?")[0] in {"repos/o/r/issues", "repos/o/r/pulls"}
        for call in p.calls()[before_reads:]
        for arg in call
    )


@pytest.mark.parametrize(
    "failure", ["runtime_failed", "prompt_too_large", "startup_failed"]
)
def test_live_adapter_concludes_a_repair_turn_that_did_not_complete(
    reserved: ParentEnv, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    # #2875: the turn failed (e.g. Codex input_too_large) or would fail. Both
    # end the attempt with an explicit outcome instead of a recovery loop.
    p = reserved
    live = live_adapter(p, monkeypatch)
    limit = importlib.import_module("parent.worker_instruction").CODEX_INPUT_LIMIT
    details = {"reason": "merge_conflict"}
    if failure == "runtime_failed":
        monkeypatch.setenv("MANUAL_RUNNER_EXIT", "7")
    elif failure == "startup_failed":
        monkeypatch.setenv("MANUAL_STARTUP_FAILED", "1")
    else:
        details["log"] = "x" * limit
    attempt = {"id": "repair-1", "details": details}
    calls = p.root / "runner-calls.jsonl"
    launched = len(calls.read_text().splitlines())

    report = live.backend.repair(live.state, live.target, attempt)

    assert report["outcome"] == "failed"
    saved = task(p).get("repair_attempts", {}).get("repair-1")
    if failure != "prompt_too_large":
        expected = "startup_failed" if failure == "startup_failed" else "cli_error"
        assert report["reason"] == f"repair runtime ended with {expected}"
        assert saved["launch_state"] == "ended"
        assert len(calls.read_text().splitlines()) == launched + 1
    else:
        assert report["reason"].startswith(
            "repair prompt rejected before launch: worker instruction has"
        )
        assert str(limit) in report["reason"]
        assert saved is None
        assert len(calls.read_text().splitlines()) == launched
    # Recovering the same attempt reaches the same conclusion without raising.
    recovered = live.backend.recover_repair(live.state, live.target, attempt)
    assert recovered["outcome"] == "failed"
    if failure != "prompt_too_large":
        assert recovered == report
        progression = importlib.import_module("lib.ops_review.progression")
        for attempt_details in ({}, {"wait_result": {"kind": "local"}}):
            counts = progression.repair_usage(
                [{**attempt, "details": attempt_details, "report": report}]
            )
            if failure == "startup_failed":
                assert counts["not_started"] == 1
                assert counts["repairs"] == counts["verification_resumes"] == 0
            else:
                assert counts["not_started"] == 0
    else:
        assert recovered["reason"] == (
            "repair launch failed before its reservation; no runtime started"
        )


def test_direct_repair_reports_conflicting_open_prs_before_launch(
    reserved: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = reserved
    live = live_adapter(p, monkeypatch)
    remote = p.state()
    remote["prs"].append(p.pr(43, 10, branch="codex/unrelated"))
    p.save(remote)

    report = live.backend.repair(
        live.state,
        live.target,
        {
            "id": "repair-1",
            "details": {"reason": "merge_conflict"},
        },
    )

    assert report["outcome"] == "needs_parent"
    assert "Open PR conflict for Issue #10 (#42, #43)" in report["parent_request"]
    assert "codex/worker" in report["parent_request"]
    (action,) = report["next_actions"]
    assert action["command"] == "review-inspect"
    assert action["arguments"] == {"repo": "o/r", "prs": [42, 43]}
    assert not task(p).get("repair_attempts")


def test_review_continuation_recovers_unclaimed_manual_repair(
    reserved: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = reserved
    live = live_adapter(p, monkeypatch)
    first = latest(p)
    target = live.target
    target["branch"] = live.before["contract"]["branch"]
    session_contract = importlib.import_module("lib.agent_settings").session_contract
    target["worker"]["source"] = {
        "session_id": live.before["runtime"]["session_id"],
        "contract": session_contract(live.before["contract"]),
    }
    run(
        p,
        "--resume",
        "--repair-id",
        "legacy-unclaimed",
        "--repair-pr",
        "42",
        ok=False,
        MANUAL_ADMISSION_FAILURE="1",
    )
    rejected = latest(p)
    assert rejected != first and not rejected.exists()
    target["attempts"] = [{"id": "legacy-unclaimed"}]
    target.update(stage="parent_wait", resume_stage="blocker_wait")
    refresh = importlib.import_module("lib.ops_review.progression_workers").refresh
    with live.backend.store.operation("o/r#1"):
        refresh(live.backend, live.state, None)
    assert (
        task(p)["repair_attempts"]["legacy-unclaimed"]["launch_state"]
        == "cancelled_unstarted"
    )
    assert latest(p) == first
    assert live.backend.recover_repair(
        live.state, target, {"id": "legacy-unclaimed"}
    ) == {
        "outcome": "reserved",
        "not_started": True,
    }
    previous = target["worker"]["source"]["session_id"]
    monkeypatch.setenv(
        "MANUAL_PLANNING_FINAL",
        json.dumps(
            {
                "schema_version": 1,
                "repair_id": "retry",
                "pr": 42,
                "outcome": "repaired",
                "head_sha": p.state()["prs"][0]["head"]["sha"],
                "summary": "Verified fixture.",
                "verification": ["Passed."],
                "parent_request": None,
            }
        ),
    )
    report = live.backend.repair(
        live.state,
        target,
        {"id": "retry", "details": {"reason": "Continue after refusal"}},
    )
    assert report["outcome"] == "repaired"
    actual = json.loads((latest(p) / "result.json").read_text())
    assert actual["runtime"]["session_id"] == previous
    assert actual["previous_run"] == str(first)


def test_blockers_reach_creator_during_two_concurrent_receipt_waits(
    reserved: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = reserved
    siblings = [
        json.loads(p.child(key).stdout)["child"] for key in ("pending-a", "pending-b")
    ]
    live = live_adapter(p, monkeypatch)
    registry = live.backend.store
    coexisting_writer = store(p)
    progression = importlib.import_module("lib.ops_review.progression")
    receive = importlib.import_module("parent.worker_receipt").receive
    runtime = importlib.import_module("parent.improvement_runtime")
    session_contract = importlib.import_module("lib.agent_settings").session_contract
    state, target = live.state, live.target
    target["head_sha"] = p.state()["prs"][0]["head"]["sha"]
    target["worker"]["source"] = {
        "session_id": live.before["runtime"]["session_id"],
        "contract": session_contract(live.before["contract"]),
    }
    head = "b" * 40
    backend, clock = Backend((42,)), Clock()
    backend.heads[42] = target["head_sha"]
    backend.review_output["blockers"] = [
        {"prs": [42], "title": f"Finding {n}", "detail": "Fix the regression."}
        for n in range(1, 6)
    ]
    monkeypatch.setenv(
        "MANUAL_PR_UPDATES_SEQUENCE",
        json.dumps(
            {
                "2": {
                    "number": 42,
                    "head": {**p.state()["prs"][0]["head"], "sha": head},
                },
            }
        ),
    )
    monkeypatch.setenv(
        "MANUAL_BLOCKER_REPORT",
        json.dumps(
            {
                "schema_version": 2,
                "pr": 42,
                "head_sha": head,
                "wait": None,
                "responses": [
                    {
                        "id": f"B{n}",
                        "status": "fixed",
                        "verification": [
                            {"status": "passed", "summary": "Regression passed"}
                        ],
                    }
                    for n in range(1, 6)
                ],
            }
        ),
    )

    def repair(*args: Any) -> dict[str, Any]:
        outcome = cast(dict[str, Any], live.backend.repair(*args))
        if outcome["outcome"] == "reported":
            backend.heads[42] = outcome["head_sha"]
        return outcome

    monkeypatch.setattr(backend, "repair", repair)
    monkeypatch.setattr(backend, "recover_repair", live.backend.recover_repair)
    waits = [Event(), Event()]
    release = Event()
    original_read = registry.unlocked_read
    final_labels = runtime.require_repair_labels
    reading_labels = False
    conflicts: list[str] = []

    def check_labels(*args: Any) -> None:
        nonlocal reading_labels
        reading_labels = True
        try:
            final_labels(*args)
        finally:
            reading_labels = False

    @contextmanager
    def concurrent_update() -> Iterator[None]:
        boundary = "before_popen" if reading_labels else "before_reservation"
        try:
            with original_read():
                yield
                if boundary not in conflicts:
                    assert all(wait.is_set() for wait in waits) and not release.is_set()
                    with coexisting_writer.locked():
                        row = coexisting_writer.parents["o/r#1"]
                        assert (row["session"], row["generation"]) == (
                            state["owner"],
                            state["generation"],
                        )
                        row.setdefault("progression_receipts", {})[
                            str(len(conflicts)) * 64
                        ] = True
                        coexisting_writer.save()
        except progression.RegistryConflict:
            conflicts.append(boundary)
            raise

    def wait_for_result(child: int, waiting: Event) -> int:
        def sleep(_: float) -> None:
            waiting.set()
            assert release.wait(30)

        return cast(
            int,
            receive(
                store(p),
                "o/r",
                1,
                state["owner"],
                lambda _: None,
                child=child,
                timeout=1,
                sleep=sleep,
                clock=lambda: 2.0 if release.is_set() else 0.0,
            ),
        )

    monkeypatch.setattr(registry, "unlocked_read", concurrent_update)
    monkeypatch.setattr(runtime, "require_repair_labels", check_labels)
    path = registry.directory / "progressions" / state["id"] / "state.json"
    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = [
            pool.submit(wait_for_result, n, ready)
            for n, ready in zip(siblings, waits, strict=True)
        ]
        try:
            assert all(wait.wait(5) for wait in waits)
            with time_limit(25):
                result = progression.Engine(
                    path, backend, state=state, clock=clock, sleep=clock.sleep
                ).run()
        finally:
            release.set()
        assert [pending.result(timeout=5) for pending in receipts] == [124, 124]

    assert conflicts == ["before_reservation", "before_popen"]
    assert result["status"] == "completed" and all(
        e["kind"] != "parent_wait" for e in result["events"]
    )
    (attempt,) = target["attempts"]
    assert attempt["registry_retries"] == 2 and len(attempt["report"]["responses"]) == 5
    assert list(task(p)["repair_attempts"]) == [attempt["id"]]
    assert len((p.root / "runner-calls.jsonl").read_text().splitlines()) == 2
    assert (
        json.loads((latest(p) / "result.json").read_text())["runtime"]["session_id"]
        == live.before["runtime"]["session_id"]
    )
