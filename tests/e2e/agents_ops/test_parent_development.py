"""Managed development with offline CLIs, disposable worktrees and fake GitHub."""

from __future__ import annotations

import copy
import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import pytest

from tests.e2e.agents_ops.test_dispatcher_supervisor import (
    DispatchGitHub,
    DispatchHarness,
    FixtureRuntime,
    fixture_runtime,
    wait_until,
)
from tests.e2e.agents_ops.test_dispatcher_supervisor import d as d
from tests.e2e.agents_ops.test_merge_gate import GateEnv, GateSeed, make_gate_env
from tests.e2e.agents_ops.test_merge_gate import gate_env as gate_env
from tests.e2e.agents_ops.test_parent_session import (
    ParentEnv,
)
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.support.agents_ops.improvements import finish_for
from tests.support.agents_ops.model_pins import (
    WORKER_ALTERNATE_MODEL,
    WORKER_DEFAULT_MODEL,
)
from tests.support.agents_ops.runtime_dev import use_repository
from tests.support.agents_ops.worker_preflight import completed_implementation


def workflow(
    d: DispatchHarness,
    monkeypatch: pytest.MonkeyPatch,
    *,
    family: bool = False,
    dependencies: dict[int, list[int]] | None = None,
) -> tuple[Any, Any, dict[str, str]]:
    """Real bootstrap/claims, with an offline parent held alive for child actions."""
    if family:
        d.prepare_family(10, 11, 12, dependencies=dependencies)
    else:
        d.prepare()
    d.control.assign()
    fixture_runtime(d, monkeypatch)
    env = d.accepted()
    parent_runtime = str(Path(d.job()["directory"]) / "runtime")
    runtime_class = importlib.import_module("dispatcher.runtime").Runtime

    class MixedRuntime(runtime_class):  # type: ignore[misc,valid-type]
        def inspect(self, directory: Path, *, stop: bool = False) -> dict[str, Any]:
            if str(directory) == parent_runtime:
                return dict(FixtureRuntime(self.runner).inspect(directory, stop=stop))
            return dict(super().inspect(directory, stop=stop))

    monkeypatch.setattr(d.mod, "Runtime", MixedRuntime)
    use_repository(monkeypatch, d.h.work)
    for name in ("claude", "codex"):
        path = d.h.root / "bin" / name
        shutil.copyfile(Path(__file__).with_name("fake_dispatch_cli.py"), path)
        path.chmod(0o700)
    monkeypatch.setenv("FAKE_DISPATCH_CALLS", str(d.h.root / "runtime-calls.jsonl"))
    monkeypatch.setenv("CODEX_HOME", str(d.h.root / "codex-home"))
    mod = importlib.import_module("parent.development")
    session = importlib.import_module("parent.session").ParentSession(
        d.h.gh,
        d.h.store,
        1,
        "claude:fixture-session",
    )
    return mod, session, env


def child_tree(d: DispatchHarness, name: str = "parser") -> Path:
    tree = Path(d.h.work) / ".claude/worktrees" / name
    d.h.git("worktree", "add", "-b", "codex/" + name, str(tree))
    return tree


def decide_plan(
    session: Any,
    child: int,
    action: str = "approve",
    answer: str = "提案どおり進める。",
) -> dict[str, Any]:
    preflight = importlib.import_module("parent.worker_preflight")
    with session.store.locked():
        return cast(dict[str, Any], preflight.decide(session, child, action, answer))


def drain(d: DispatchHarness, job_id: str, *, timeout: float = 12) -> dict[str, Any]:
    def done() -> bool:
        d.control.reconcile()
        return bool(d.row()["dispatch"]["jobs"][job_id]["phase"] == "ended")

    wait_until(done, timeout=timeout)
    return cast(dict[str, Any], d.row()["dispatch"]["jobs"][job_id])


def launch(d: DispatchHarness, monkeypatch: pytest.MonkeyPatch) -> None:
    d.publish_github(monkeypatch)
    d.control.launch_reserved()


def public_managed_cli(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, env: dict[str, str]
) -> tuple[Any, list[str]]:
    cli = importlib.import_module("parent.cli_impl")
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    def github(repo: str, *, store: Any) -> Any:
        client = copy.copy(d.h.gh)
        client._store = store
        return client

    monkeypatch.setattr(cli, "GitHub", github)
    return cli, [
        "--repo",
        "o/r",
        "--parent",
        "1",
        "--state-dir",
        str(d.h.store.directory),
        "--dispatcher-state-dir",
        str(d.schedule.directory),
    ]


@pytest.mark.parametrize("conflict", [False, True])
def test_managed_continuation_replays_startup_after_worker_ends(
    d: DispatchHarness,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    conflict: bool,
) -> None:
    _, _, env = workflow(d, monkeypatch)
    cli, args = public_managed_cli(d, monkeypatch, env)
    tree = child_tree(d)
    delegation = importlib.import_module("parent.delegation")
    preflight = importlib.import_module("parent.worker_preflight")
    original_find = delegation._managed_job
    launched: list[str] = []

    def start_reserved(store: Any, request: dict[str, Any], launch_id: str) -> Any:
        job = original_find(store, request, launch_id)
        if job is not None and job["id"] not in launched:
            launched.append(job["id"])
            launch(d, monkeypatch)
        return job

    monkeypatch.setattr(delegation, "_managed_job", start_reserved)
    monkeypatch.setenv(
        "FAKE_PLANNING_FINAL",
        '完了。\nPARENT_RESULT {"schema_version":1,"state":"done","wait":null}',
    )
    try:
        assert (
            cli.main(
                [
                    *args,
                    "delegate",
                    "--child",
                    "1",
                    "--branch",
                    "codex/parser",
                    "--worktree",
                    str(tree),
                ]
            )
            == 0
        )
        first = json.loads(capsys.readouterr().out)
        drain(d, first["job_id"])
        assert cli.main([*args, "receive-worker", "--timeout", "0"]) == 0
        origin = json.loads(capsys.readouterr().out)["event"]
        original_commit = preflight.commit_turn
        saved_during_conflict: list[str] = []

        def race_at_turn_commit(task: Any, prepared: Any, *extra: Any) -> Any:
            if conflict and not saved_during_conflict:
                peer = d.row()
                saved_during_conflict.append(peer["tasks"]["1"]["delegation_id"])
                peer["test_concurrent_update"] = "preserved"
                d.update(peer)
            return original_commit(task, prepared, *extra)

        monkeypatch.setattr(preflight, "commit_turn", race_at_turn_commit)
        instruction = d.h.root / "continue.md"
        instruction.write_text("同じ担当で追加確認を行う。")
        command = [
            *args,
            "delegate",
            "--child",
            "1",
            "--resume",
            "--instruction-file",
            str(instruction),
        ]
        anchored = [*command, "--result-id", origin["id"]]
        assert cli.main(anchored) == 0, capsys.readouterr()
        capsys.readouterr()  # The caller lost its startup reply.
        drain(d, launched[-1])
        assert cli.main([*args, "receive-worker", "--timeout", "0"]) == 0
        second = json.loads(capsys.readouterr().out)["event"]
        assert cli.main(anchored) == 0
        replayed = json.loads(capsys.readouterr().out)
        assert replayed["job_id"] == second["job_id"] == launched[-1]
        assert replayed["run_dir"] == second["run_dir"]
        assert cli.main(command) == 2
        assert "--result-id" in json.loads(capsys.readouterr().out)["reason"]
        row = d.row()
        assert len(worker_jobs_for_implementation(row)) == len(launched) == 2
        if conflict:
            assert saved_during_conflict == [first["delegation_id"]]
            assert row["test_concurrent_update"] == "preserved"
    finally:
        d.control.reconcile(stop=True)


def worker_jobs_for_implementation(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        job
        for job in row["dispatch"]["jobs"].values()
        if job["role"] == "implementation"
    ]


def test_receive_managed_missing_startup_from_own_runtime(
    d: DispatchHarness,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod, session, env = workflow(d, monkeypatch)
    cli, args = public_managed_cli(d, monkeypatch, env)
    tree = child_tree(d)
    reserved = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=1,
        prompt="起動を確認する。",
        model=None,
        branch="codex/parser",
        worktree=tree,
    )
    row = d.row()
    job = row["dispatch"]["jobs"][reserved["job_id"]]
    job.update(phase="starting", worker=None)
    d.update(row)
    d.control.reconcile()
    assert d.row()["dispatch"]["phase"] == "recovery_required"

    with monkeypatch.context() as foreign:
        foreign.setenv("AGENT_RUNTIME_TASK_ID", "foreign-parent-runtime")
        assert cli.main([*args, "receive-worker", "--timeout", "0"]) == 2
        assert "another parent runtime" in capsys.readouterr().err
    assert cli.main([*args, "receive-worker", "--timeout", "0"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["event"]["result"] == "needs_parent"
    assert result["event"]["job_id"] == job["id"]
    assert "起動結果欠落" in result["event"]["reason"]
    assert result["next_actions"]
    assert cli.main([*args, "receive-worker", "--timeout", "0"]) == 124


def test_delegate_managed_wait_resumes_before_result_delivery(
    d: DispatchHarness,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, _, env = workflow(d, monkeypatch)
    tree = child_tree(d)
    cli = importlib.import_module("parent.cli_impl")
    delegation = importlib.import_module("parent.delegation")
    followups = importlib.import_module("dispatcher.worker_followups")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    Git = type(d.h.gh)

    def github(repo: str, *, store: Any) -> Any:
        client = Git()
        client.__dict__.update(d.h.gh.__dict__)
        client._store = store
        return client

    monkeypatch.setattr(cli, "GitHub", github)
    original = delegation._managed_job
    launched = False
    waiting = {
        "schema_version": 2,
        "state": "waiting",
        "wait": {"kind": "local", "job_ids": ["20261207T071000Z_0123456789ab_verify"]},
        "pr": None,
        "head": None,
        "verification": [],
    }
    monkeypatch.setenv(
        "FAKE_PLANNING_FINAL", "検証を待つ。\nPARENT_RESULT " + json.dumps(waiting)
    )
    monkeypatch.setenv("FAKE_DISPATCH_HOLD", "1")

    def start_reserved(store: Any, request: dict[str, Any], launch_id: str) -> Any:
        nonlocal launched
        job = original(store, request, launch_id)
        if job is not None and not launched:
            launched = True
            launch(d, monkeypatch)
        return job

    monkeypatch.setattr(delegation, "_managed_job", start_reserved)
    args = [
        "--repo",
        "o/r",
        "--parent",
        "1",
        "--state-dir",
        str(d.h.store.directory),
        "--dispatcher-state-dir",
        str(d.schedule.directory),
    ]
    assert (
        cli.main(
            [
                *args,
                "delegate",
                "--child",
                "1",
                "--branch",
                "codex/parser",
                "--worktree",
                str(tree),
            ]
        )
        == 0
    )
    start = json.loads(capsys.readouterr().out)
    assert start["launch_state"] == "started"
    first_id = start["job_id"]
    first = d.row()["dispatch"]["jobs"][first_id]
    (Path(first["directory"]) / "release").touch()

    ready = False

    def wait_result() -> dict[str, Any] | None:
        return {"kind": "local", "jobs": [{"exit_code": 0}]} if ready else None

    monkeypatch.setattr(followups, "wait_observer", lambda *_: wait_result)
    assert drain(d, first_id)["worker_result"]["state"] == "waiting"
    assert cli.main([*args, "receive-worker", "--timeout", "0"]) == 124
    assert json.loads(capsys.readouterr().out)["event"] is None
    assert cli.main([*args, "receive-worker", "--park"]) == 0
    parked = json.loads(capsys.readouterr().out)
    assert parked["status"] == "parked"
    assert parked["workflow_report"]["state"] == "waiting"
    ready = True
    d.control.reconcile()
    dispatch = d.row()["dispatch"]
    jobs = [job for job in dispatch["jobs"].values() if job["role"] == "implementation"]
    assert len(jobs) == 2
    second = max(jobs, key=lambda job: job["sequence"])
    assert (
        second["resume_from"] == start["run_dir"]
        and second["automatic_resume_count"] == 1
    )
    assert dispatch["jobs"][first_id]["worker_result"]["state"] == "continued"

    monkeypatch.delenv("FAKE_DISPATCH_HOLD")
    final = {
        **waiting,
        "state": "done",
        "wait": None,
        "verification": [{"status": "passed", "summary": "検証ジョブ成功"}],
    }
    monkeypatch.setenv(
        "FAKE_PLANNING_FINAL", "検証完了。\nPARENT_RESULT " + json.dumps(final)
    )
    launch(d, monkeypatch)
    drain(d, second["id"])
    assert cli.main([*args, "receive-worker", "--timeout", "1"]) == 0
    result = json.loads(capsys.readouterr().out)["event"]
    assert result["job_id"] == second["id"] and result["result"] == "done"
    assert result["followup"]["auto_resumes"] == 1
    assert result["verification"] == final["verification"]


@pytest.mark.parametrize("model", [None, WORKER_DEFAULT_MODEL])
@pytest.mark.parametrize("family", [False, True])
def test_bootstrap_delegates_standalone_sol_and_does_not_trust_exit_zero(
    d: DispatchHarness,
    monkeypatch: pytest.MonkeyPatch,
    model: str | None,
    family: bool,
) -> None:
    mod, session, env = workflow(d, monkeypatch, family=family)
    target = 10 if family else 1
    tree = child_tree(d)
    env["PYTEST_LOCK"] = str(d.h.root / "shared-pytest.lock")
    result = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=target,
        prompt="境界を検証しPRを作る。",
        model=model,
        branch="codex/parser",
        worktree=tree,
    )
    try:
        launch(d, monkeypatch)
        job = drain(d, result["job_id"])
        record = json.loads(
            (Path(job["directory"]) / "runtime/result.json").read_text()
        )
        assert record["result"] == "completed" and record["task_success"] is None
        assert record["contract"]["settings"]["selected"]["model"] == (
            model or WORKER_DEFAULT_MODEL
        )
        assert record["contract"]["settings"]["selected"]["effort"] == "max"
        assert record["contract"]["cwd"] == str(tree)
        assert record["contract"]["branch"] == "codex/parser"
        assert job["child"] == target
        assert d.h.gh.parents == ({10: 1, 11: 1, 12: 1} if family else {})
        prompt = (Path(job["directory"]) / "prompt.md").read_text()
        assert f"担当issue: #{target}" in prompt
        assert "tests/README.md" in prompt
        assert "PARENT_RESULT" in prompt
        assert "PYTEST_LOCK:" not in prompt
        assert "pytestは共有lockなし" in prompt
        state = mod.inspect_worker(session, target)
        assert state["termination_confirmed"] and state["task_success"] is None
        with (
            session.store.locked(),
            pytest.raises(ValueError, match="close|verification"),
        ):
            mod.report(
                session,
                {
                    "schema_version": 2,
                    "state": "completed",
                    "finish": {},
                    "reason": "子が成功を報告",
                    "resume_condition": "完了",
                    "evidence": "exit 0",
                },
            )
        assert d.row()["status"] == "active"
        capture = importlib.import_module("decision_logs.capture")
        observed = capture.status(d.h.store.directory, "o/r", 1)
        assert observed["status"] == "captured", observed
        captured = [entry["record"] for entry in observed["records"]]
        assert any(
            r["kind"] == "result"
            and "turn_end_reason=completed" in r["data"]["summary"]
            for r in captured
        )
        assert all(
            r["data"]["observer"] != "parent_verification"
            for r in captured
            if r["kind"] == "result"
        )
    finally:
        d.control.reconcile(stop=True)


@pytest.mark.parametrize(
    "cancel_fix,initial_model,resume_model",
    [
        (False, WORKER_DEFAULT_MODEL, None),
        (True, WORKER_DEFAULT_MODEL, None),
        (False, None, WORKER_DEFAULT_MODEL),
    ],
    ids=["False", "True", "sol_same"],
)
def test_existing_pr_fix_continues_same_session_and_model_after_end_evidence(
    d: DispatchHarness,
    monkeypatch: pytest.MonkeyPatch,
    cancel_fix: bool,
    initial_model: str | None,
    resume_model: str | None,
) -> None:
    mod, session, env = workflow(d, monkeypatch, family=True)
    tree = child_tree(d)
    first = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=10,
        prompt="実装。",
        model=initial_model,
        branch="codex/parser",
        worktree=tree,
    )
    try:
        launch(d, monkeypatch)
        previous = drain(d, first["job_id"])
        d.h.gh.prs.append(
            {
                "number": 50,
                "state": "open",
                "body": "Closes #10",
                "merged_at": None,
                "head": {
                    "ref": "codex/parser",
                    "sha": d.h.git("rev-parse", "HEAD"),
                    "repo": {"full_name": "o/r"},
                },
            }
        )
        reserved = d.row()
        initial_calls = (d.h.root / "runtime-calls.jsonl").read_bytes()
        with pytest.raises(ValueError, match="model"):
            mod.start_worker(
                session,
                d.schedule.directory,
                env,
                child=10,
                prompt="修正。",
                model=WORKER_ALTERNATE_MODEL,
                continuation="終了・差分を確認した。",
            )
        assert d.row() == reserved  # No delegation, job or slot may be reserved.
        assert (d.h.root / "runtime-calls.jsonl").read_bytes() == initial_calls
        with pytest.raises(ValueError, match="existing worker"):
            mod.start_worker(
                session,
                d.schedule.directory,
                env,
                child=10,
                prompt="別sessionは禁止。",
                model=None,
                branch="codex/parser",
                worktree=tree,
            )
        second = mod.start_worker(
            session,
            d.schedule.directory,
            env,
            child=10,
            prompt="指摘と回帰テストを修正。",
            model=resume_model,
            continuation="前turn終了・同じPRの差分とHEADを確認。",
        )
        second_job = d.row()["dispatch"]["jobs"][second["job_id"]]
        assert (
            "PARENT_RESULT" in (Path(second_job["directory"]) / "prompt.md").read_text()
        )
        before = json.loads(
            (Path(previous["directory"]) / "runtime/result.json").read_text()
        )
        settings = before["contract"]["settings"]
        assert settings["overrides"] == (
            {} if initial_model is None else {"model": initial_model}
        )
        if initial_model is None:
            assert settings["selection_sources"]["model"] == "CODEX_MODEL"
            assert d.row()["dispatch"]["jobs"][second["job_id"]]["model"] is None
        if cancel_fix:
            cancelled = d.row()["dispatch"]["jobs"][second["job_id"]]
            mod.stop_worker(session, 10, stop_detail())
            with session.store.locked():
                session.stop_or_resume(10, stop_detail(), True)
            assert d.row()["dispatch"]["jobs"][cancelled["id"]][
                "cancelled_before_start"
            ]
            assert not (Path(cancelled["directory"]) / "runtime").exists()
            with (
                session.store.locked(),
                pytest.raises(ValueError, match="cancelled reservation"),
            ):
                session.record_result(10, "未起動の取消予約を成果にしない。")
            corrupted = d.row()
            corrupted["dispatch"]["jobs"][cancelled["id"]]["resume_from"] = None
            d.update(corrupted)
            with pytest.raises(ValueError, match="saved resume source"):
                mod.start_worker(
                    session,
                    d.schedule.directory,
                    env,
                    child=10,
                    prompt="壊れた再開元を新sessionで置き換えない。",
                    model=None,
                    continuation="取消予約と起動済みrunを照合した。",
                )
            corrupted["dispatch"]["jobs"][cancelled["id"]]["resume_from"] = cancelled[
                "resume_from"
            ]
            d.update(corrupted)
            second = mod.start_worker(
                session,
                d.schedule.directory,
                env,
                child=10,
                prompt="未起動の修正予約を取り消した。元sessionで修正を継続する。",
                model=None,
                continuation="取消記録と元run・PR/HEADを再確認した。",
            )
        launch(d, monkeypatch)
        current = drain(d, second["job_id"])
        after = json.loads(
            (Path(current["directory"]) / "runtime/result.json").read_text()
        )
        assert current["resume_from"] == str(Path(previous["directory"]) / "runtime")
        assert before["runtime"]["session_id"] == after["runtime"]["session_id"]
        assert before["contract"] == after["contract"]
        assert after["contract"]["settings"]["selected"]["model"] == (
            initial_model or WORKER_DEFAULT_MODEL
        )
        assert first["delegation_id"] != second["delegation_id"]
        assert len((d.h.root / "runtime-calls.jsonl").read_text().splitlines()) == 2
        calls = [
            json.loads(line)
            for line in (d.h.root / "runtime-calls.jsonl").read_text().splitlines()
        ]
        assert "resume" in calls[1]["args"]
        with session.store.locked():
            session.record_result(10, "同じworkerの修正差分と実結果を確認した。")
        assert (
            d.row()["tasks"]["10"]["preflight"]["accepted_turn_id"]
            == current["preflight"]["turn_id"]
        )
    finally:
        d.control.reconcile(stop=True)


def stop_detail() -> dict[str, str]:
    return {
        key: "入力を確認するまで停止。確認後に同じworkerへ戻す。"
        for key in ("reason", "facts", "impact", "resume_condition", "next_action")
    }


def test_cancelled_initial_reservation_keeps_model_and_restarts_only_if_unstarted(
    d: DispatchHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod, session, env = workflow(d, monkeypatch, family=True)
    first = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=10,
        prompt="実装する。",
        model=WORKER_DEFAULT_MODEL,
        branch="codex/parser",
        worktree=child_tree(d),
    )
    mod.stop_worker(session, 10, stop_detail())
    cancelled = d.row()["dispatch"]["jobs"][first["job_id"]]
    with mod.gate(Path(cancelled["directory"]) / "lifetime.lock") as fd:
        assert fd is not None
        with pytest.raises(ValueError, match="live launcher"):
            mod.inspect_worker(session, 10)
    state = mod.inspect_worker(session, 10)
    assert state["cancelled_before_start"] and state["termination_confirmed"]
    assert state["task_success"] is None and "runtime_result" not in state
    with session.store.locked():
        session.stop_or_resume(10, stop_detail(), True)
    assert any(
        e["event"] == "runtime_cancelled" and e["job_id"] == first["job_id"]
        for e in d.row()["dispatch"]["events"]
    )
    second = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=10,
        prompt="未起動の取消予約を照合した。同じ担当で実装する。",
        model=None,
        continuation="実CLI未起動、PRなし、branch/worktreeを確認した。",
    )
    try:
        launch(d, monkeypatch)
        job = drain(d, second["job_id"])
        record = json.loads(
            (Path(job["directory"]) / "runtime/result.json").read_text()
        )
        assert job["resume_from"] is None
        assert (
            record["contract"]["settings"]["selected"]["model"] == WORKER_DEFAULT_MODEL
        )
        assert len((d.h.root / "runtime-calls.jsonl").read_text().splitlines()) == 1
    finally:
        d.control.reconcile(stop=True)


def test_standalone_stop_resume_preserves_authorized_work(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, session, env = workflow(d, monkeypatch)
    first = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=1,
        prompt="実装する。",
        model=None,
        branch="codex/parser",
        worktree=child_tree(d),
    )
    mod.stop_worker(session, 1, stop_detail())
    with session.store.locked():
        session.stop_or_resume(1, stop_detail(), True)
    next_turn = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=1,
        prompt="取消を確認して続ける。",
        model=None,
        continuation="終了を確認。",
    )
    jobs = d.row()["dispatch"]["jobs"]
    assert jobs[first["job_id"]]["cancelled_before_start"]
    assert next_turn["job_id"] != first["job_id"]
    assert not (d.h.root / "runtime-calls.jsonl").exists()
    capture = importlib.import_module("decision_logs.capture")
    observed = capture.status(d.h.store.directory, "o/r", 1)
    assert observed["status"] == "captured", observed
    records = [entry["record"] for entry in observed["records"]]
    assert any(
        r["kind"] == "action"
        and r["data"]["operation"] == "start_ai"
        and r["data"]["state"] == "rejected_before_start"
        for r in records
    )
    d.control.reconcile(stop=True)


def test_lost_runner_holds_capacity_until_cleanup_confirmation_then_resumes(
    d: DispatchHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod, session, env = workflow(d, monkeypatch, family=True)
    monkeypatch.setenv("FAKE_DISPATCH_HOLD", "1")
    first = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=10,
        prompt="実装する。",
        model=None,
        branch="codex/parser",
        worktree=child_tree(d),
    )
    job = d.row()["dispatch"]["jobs"][first["job_id"]]
    directory = Path(job["directory"]) / "runtime"

    def initialized() -> bool:
        path = directory / "result.json"
        return path.exists() and bool(
            json.loads(path.read_text())["runtime"]["session_id"]
        )

    try:
        launch(d, monkeypatch)
        wait_until(initialized)
        record = json.loads((directory / "result.json").read_text())
        assert d.mod.alive(record["runner"])
        os.kill(record["runner"]["pid"], signal.SIGKILL)
        wait_until(
            lambda: (
                not d.mod.alive(d.row()["dispatch"]["jobs"][first["job_id"]]["worker"])
            )
        )
        mod.stop_worker(session, 10, stop_detail())
        d.control.reconcile()
        interrupted = json.loads((directory / "result.json").read_text())
        assert interrupted["runner_lost"] and not interrupted["cleanup_complete"]
        assert d.mod.children_pending(d.row()) == [10]
        with pytest.raises(ValueError, match="termination"):
            mod.start_worker(
                session,
                d.schedule.directory,
                env,
                child=10,
                prompt="回収未確認のまま進めない。",
                model=None,
                continuation="runnerの喪失を確認。全子孫の回収は未確認。",
            )
        confirmation = d.h.root / "supervisor-cleanup.json"
        confirmation.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    **{k: interrupted[k] for k in ("run_id", "runner", "process")},
                    "cleanup_complete": True,
                    "evidence": "fixture CLIはtoolを起動せず、保存したCLI/groupとworkerの終了を確認した。",
                }
            )
        )
        confirmed = subprocess.run(
            [
                job["runner"],
                "stop",
                "--run-dir",
                str(directory),
                "--cleanup-confirmation",
                str(confirmation),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        assert confirmed.returncode == 0, confirmed.stderr
        drain(d, first["job_id"])
        recovered = json.loads((directory / "result.json").read_text())
        assert recovered["cleanup_complete"] and "recovery_error" not in recovered
        with session.store.locked():
            session.stop_or_resume(10, stop_detail(), True)
        second = mod.start_worker(
            session,
            d.schedule.directory,
            env,
            child=10,
            prompt="確認済みの元sessionへ戻す。",
            model=None,
            continuation="全子孫の回収、元run/session、差分を照合した。",
        )
        monkeypatch.delenv("FAKE_DISPATCH_HOLD")
        launch(d, monkeypatch)
        resumed = drain(d, second["job_id"])
        result = json.loads(
            (Path(resumed["directory"]) / "runtime/result.json").read_text()
        )
        assert result["result"] == "completed"
        assert result["runtime"]["session_id"] == recovered["runtime"]["session_id"]
        assert len((d.h.root / "runtime-calls.jsonl").read_text().splitlines()) == 2
    finally:
        d.control.reconcile(stop=True)


def test_stop_does_not_release_a_reservation_with_launch_evidence(
    d: DispatchHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod, session, env = workflow(d, monkeypatch)
    first = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=1,
        prompt="実装する。",
        model=None,
        branch="codex/parser",
        worktree=child_tree(d),
    )
    job = d.row()["dispatch"]["jobs"][first["job_id"]]
    (Path(job["directory"]) / "runner.stdout").touch()
    mod.stop_worker(session, 1, stop_detail())
    row = d.row()
    current = row["dispatch"]["jobs"][first["job_id"]]
    assert current["phase"] == row["dispatch"]["phase"] == "recovery_required"
    assert not current.get("cancelled_before_start")
    assert not row["tasks"]["1"].get("worker_ended")
    assert not (d.h.root / "runtime-calls.jsonl").exists()


@pytest.mark.parametrize("change", ["requirements", "stopped"])
def test_worker_claim_rechecks_workflow_reservation_before_running_cli(
    d: DispatchHarness,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    mod, session, env = workflow(d, monkeypatch)
    first = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=1,
        prompt="実装する。",
        model=None,
        branch="codex/parser",
        worktree=child_tree(d),
    )
    if change == "requirements":
        d.h.gh.issues[1]["body"] += "\n## 補足\n\n既存の受入条件を説明する。\n"
    else:
        with session.store.locked():
            session.stop_or_resume(1, stop_detail(), False)
    launch(d, monkeypatch)
    job = drain(d, first["job_id"])
    if change == "requirements":
        assert not job.get("cancelled_before_start")
        assert (
            json.loads((Path(job["directory"]) / "runtime/result.json").read_text())[
                "result"
            ]
            == "completed"
        )
        return
    assert job["cancelled_before_start"] and job["diagnostic"]
    assert any(
        e["event"] == "runtime_cancelled" and e["job_id"] == first["job_id"]
        for e in d.row()["dispatch"]["events"]
    )
    assert not (d.h.root / "runtime-calls.jsonl").exists()


@pytest.mark.parametrize("loss", ["missing", "empty"])
def test_workflow_cli_never_recreates_registry_with_dispatcher_history(
    d: DispatchHarness,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    loss: str,
) -> None:
    _, _, env = workflow(d, monkeypatch)
    cli = importlib.import_module("parent.cli_impl")

    def github(repo: str, *, store: Any) -> Any:
        client = copy.copy(d.h.gh)
        client._store = store
        return client

    monkeypatch.setattr(cli, "GitHub", github)
    for name in ("CODEX_SESSION_ID", "CODEX_THREAD_ID", "CLAUDE_CODE_SESSION_ID"):
        monkeypatch.delenv(name, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    tree = child_tree(d)
    prompt = d.h.root / "task.md"
    prompt.write_text("実装する。")
    report = d.h.root / "report.json"
    report.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "state": "waiting",
                "reason": "状態確認待ち",
                "resume_condition": "担当を復元する",
                "evidence": "registryの復旧待ち。",
            }
        )
    )
    common = [
        "--repo",
        "o/r",
        "--parent",
        "1",
        "--state-dir",
        str(d.h.store.directory),
        "--dispatcher-state-dir",
        str(d.schedule.directory),
    ]
    original_schedule = d.schedule.path.read_bytes()
    if loss == "missing":
        d.h.store.path.unlink()
        damaged = None
    else:
        damaged = b'{"version":1,"parents":{}}'
        d.h.store.path.write_bytes(damaged)
    for command in (
        [
            "delegate",
            "--child",
            "1",
            "--branch",
            "codex/parser",
            "--worktree",
            str(tree),
            "--instruction-file",
            str(prompt),
        ],
        ["workflow-report", "--spec", str(report)],
    ):
        assert cli.main([*common, *command]) == 2
        response = capsys.readouterr()
        assert "registry" in response.out + response.err
        assert (
            d.h.store.path.read_bytes() if d.h.store.path.exists() else None
        ) == damaged
        assert d.schedule.path.read_bytes() == original_schedule
    assert not (d.h.root / "runtime-calls.jsonl").exists()


def test_oversized_worker_instruction_is_refused_before_its_turn_is_saved(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex rejects input over its limit only after the runner started (#2875).
    mod, session, env = workflow(d, monkeypatch)
    limit = importlib.import_module("parent.worker_instruction").CODEX_INPUT_LIMIT
    with pytest.raises(ValueError, match=f"Codex accepts at most {limit}"):
        mod.start_worker(
            session,
            d.schedule.directory,
            env,
            child=1,
            prompt="x" * limit,
            model=None,
            branch="codex/parser",
            worktree=child_tree(d),
        )
    assert d.row()["tasks"]["1"]["preflight"]["turns"] == []
    jobs = d.row()["dispatch"]["jobs"].values()
    assert not [job for job in jobs if job.get("child") == 1]
    assert not (d.h.root / "runtime-calls.jsonl").exists()


def test_active_parent_judges_changed_prose_but_runtime_identity_is_required(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, session, env = workflow(d, monkeypatch)
    tree = child_tree(d)
    with pytest.raises(ValueError, match="another parent runtime"):
        mod.start_worker(
            session,
            d.schedule.directory,
            {},
            child=1,
            prompt="実装。",
            model=None,
            branch="codex/parser",
            worktree=tree,
        )
    assert d.row()["tasks"] == {}
    d.h.gh.issues[1]["body"] += "\n計画の説明を更新。"
    mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=1,
        prompt="変更を確認して実装。",
        model=None,
        branch="codex/parser",
        worktree=tree,
    )
    assert "1" in d.row()["tasks"]
    assert not (d.h.root / "runtime-calls.jsonl").exists()
    d.control.reconcile(stop=True)


def test_parent_cli_uses_bootstrap_state_for_start_inspect_and_targeted_stop(
    d: DispatchHarness,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    development, session, env = workflow(d, monkeypatch)
    tree = child_tree(d)
    cli = importlib.import_module("parent.cli_impl")
    original_get = d.h.gh.get
    operations = []
    held: list[str] = []
    writes = []
    operation = cli.Store.operation
    delegate = cli.ParentSession.delegate
    stop = development.stop_worker

    def reserve_with_operation(session: Any, *args: Any, **kwargs: Any) -> Any:
        assert held == ["o/r#1"], "child reservation must hold the operation lock"
        writes.append("reserve")
        return delegate(session, *args, **kwargs)

    def stop_with_operation(session: Any, *args: Any, **kwargs: Any) -> Any:
        assert held == ["o/r#1"], "targeted stop must hold the operation lock"
        writes.append("stop")
        return stop(session, *args, **kwargs)

    @contextmanager
    def traced_operation(store: Any, key: str) -> Iterator[None]:
        operations.append(key)
        with operation(store, key):
            held.append(key)
            try:
                yield
            finally:
                held.pop()

    reconcile = d.mod.Supervisor.reconcile

    def reconcile_without_operation(control: Any, **kwargs: Any) -> None:
        assert not held, (
            "supervisor publication must not inherit the CLI operation lock"
        )
        reconcile(control, **kwargs)

    class BoundGitHub(DispatchGitHub):
        def get(self, endpoint: str, *, missing_parent: bool = False) -> object:
            with self.io_scope():
                return original_get(endpoint, missing_parent=missing_parent)

    def bound_github(repo: str, *, store: Any) -> Any:
        client = BoundGitHub()
        client.__dict__.update(d.h.gh.__dict__)
        client._store = store
        return client

    monkeypatch.setattr(cli, "GitHub", bound_github)
    monkeypatch.setattr(cli.Store, "operation", traced_operation)
    monkeypatch.setattr(cli.ParentSession, "delegate", reserve_with_operation)
    monkeypatch.setattr(development, "stop_worker", stop_with_operation)
    monkeypatch.setattr(d.mod.Supervisor, "reconcile", reconcile_without_operation)
    for key in ("CODEX_SESSION_ID", "CODEX_THREAD_ID", "CLAUDE_CODE_SESSION_ID"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("XDG_STATE_HOME", str(d.h.root / "unused-state"))
    common = [
        "--repo",
        "o/r",
        "--parent",
        "1",
        "--state-dir",
        str(d.h.store.directory),
        "--dispatcher-state-dir",
        str(d.schedule.directory),
    ]
    result = development.start_worker(
        session,
        d.schedule.directory,
        env,
        child=1,
        prompt="境界を実装し検証する。",
        model=None,
        branch="codex/parser",
        worktree=tree,
    )
    assert result["result"] == "reserved"
    assert writes == ["reserve"]
    assert "o/r#1" in operations
    assert set(operations) <= {"o/r#1", "dispatcher:o/r#1"}
    before_inspection = list(operations)
    registry_lock = d.h.store.directory / "registry.lock"
    registry_lock.unlink()
    before_state = {
        path.relative_to(d.h.store.directory): path.read_bytes()
        for path in d.h.store.directory.rglob("*")
        if path.is_file()
    }
    assert cli.main([*common, "worker-diagnostics", "--child", "1"]) == 0
    assert operations == before_inspection
    assert not registry_lock.exists()
    assert before_state == {
        path.relative_to(d.h.store.directory): path.read_bytes()
        for path in d.h.store.directory.rglob("*")
        if path.is_file()
    }
    result = json.loads(capsys.readouterr().out)
    assert result["termination_confirmed"] is False and result["task_success"] is None
    spec = d.h.root / "stop.json"
    spec.write_text(
        json.dumps(
            {
                key: "入力待ち。証拠を確認したら再開する。"
                for key in (
                    "reason",
                    "facts",
                    "impact",
                    "resume_condition",
                    "next_action",
                )
            }
        )
    )
    assert cli.main([*common, "stop-worker", "--child", "1", "--spec", str(spec)]) == 0
    assert writes == ["reserve", "stop"]
    assert set(operations) <= {"o/r#1", "dispatcher:o/r#1"}
    assert json.loads(capsys.readouterr().out)["result"] == "stop_requested"
    assert d.row()["tasks"]["1"]["worker_ended"]
    assert not (d.h.root / "unused-state").exists()
    assert not (d.h.root / "runtime-calls.jsonl").exists()


@pytest.mark.parametrize("change", ["requirements", "adoption"])
def test_changed_prose_keeps_claim_but_revoked_adoption_blocks_runtime(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    mod, session, env = workflow(d, monkeypatch)
    delegate = session.delegate

    def changed(*args: Any, **kwargs: Any) -> dict[str, Any]:
        claim = cast(dict[str, Any], delegate(*args, **kwargs))
        if change == "requirements":
            d.h.gh.issues[1]["body"] += (
                "\n## 追加の受入条件\n\n境界の検証を追加する。\n"
            )
        else:
            report, bindings = adoption_source()
            d.h.gh.issues[90] = {
                **d.h.gh.issues[1],
                "number": 90,
                "id": 10090,
                "body": report.replace("- [x] **", "- [ ] **"),
                "labels": [{"name": "ops-report"}],
            }
            formats = importlib.import_module("issues")
            d.h.gh.issues[1]["body"] = formats.bind_task(
                d.h.gh.issues[1]["body"],
                plan="a" * 64,
                node="parser",
                bindings=bindings,
            )
        return claim

    monkeypatch.setattr(session, "delegate", changed)

    def start() -> dict[str, Any]:
        return cast(
            dict[str, Any],
            mod.start_worker(
                session,
                d.schedule.directory,
                env,
                child=1,
                prompt="現在の要件に沿って実装し、変更の影響は親へ報告する。",
                model=None,
                branch="codex/parser",
                worktree=child_tree(d),
            ),
        )

    if change == "requirements":
        job = start()
        try:
            launch(d, monkeypatch)
            completed = drain(d, job["job_id"])
            record = json.loads(
                (Path(completed["directory"]) / "runtime/result.json").read_text()
            )
            assert record["result"] == "completed"
            assert not completed.get("cancelled_before_start")
        finally:
            d.control.reconcile(stop=True)
    else:
        with pytest.raises(ValueError, match="adoption"):
            start()
        row = d.row()
        assert row["tasks"]["1"]["delegated"] is True
        assert all(j["role"] == "parent" for j in row["dispatch"]["jobs"].values())
        assert not (d.h.root / "runtime-calls.jsonl").exists()


def test_stop_propagates_only_to_dependencies_and_reserved_worker_is_cancelled(
    parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = parent_env
    p.agreed()
    for key, deps in (("upstream", []), ("dependent", [10]), ("independent", [])):
        p.child(key, deps)
    for n in (10, 11, 12):
        if n == 11:
            state = p.state()
            state["prs"].append(p.pr(50, 10, branch="codex/worker-10"))
            p.save(state)
            completed_implementation(p)
        p.cli(
            "delegate",
            "--reserve-only",
            "--child",
            str(n),
            "--agent",
            "codex",
            "--branch",
            f"codex/worker-{n}",
            "--worktree",
            str(p.worktree(f"worker-{n}")),
        )
    state_mod = importlib.import_module("parent.state")
    session_mod = importlib.import_module("parent.session")
    gh = importlib.import_module("parent.github").GitHub("o/r")
    monkeypatch.setenv("PATH", p.env["PATH"])
    for name in ("PARENT_GH_STATE", "PARENT_GH_CALLS"):
        monkeypatch.setenv(name, p.env[name])
    directory = Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    store = state_mod.Store(directory)
    gh = importlib.import_module("parent.github").GitHub("o/r", store=store)
    with store.locked():
        identity = store.parents["o/r#1"]["session"]
        session = session_mod.ParentSession(gh, store, 1, identity)
        authorization = importlib.import_module("parent.execution").authorization(
            session
        )
        jobs = {
            str(n): {
                "id": str(n),
                "sequence": n,
                "role": "implementation",
                "child": n,
                "delegation_id": session.row["tasks"][str(n)]["delegation_id"],
                "phase": "reserved",
                "directory": str(p.root / f"runtime-{n}"),
                "cwd": str(p.repo),
                "runner": "fake",
                "task_id": f"worker-{n}",
                "worker": None,
                "runner_exit": None,
                "resume_from": None,
            }
            for n in (10, 11, 12)
        }
        jobs["parent"] = {
            "id": "parent",
            "sequence": 0,
            "role": "parent",
            "child": None,
            "phase": "starting",
            "directory": str(p.root / "parent-runtime"),
            "cwd": str(p.repo),
            "runner": "fake",
            "task_id": "parent",
            "worker": None,
            "runner_exit": None,
            "resume_from": None,
        }
        session.row["dispatch"] = {
            "schema_version": 1,
            "assignment_id": "fixture",
            "session": identity,
            "authorization": authorization,
            "phase": "running",
            "child_limit": 3,
            "jobs": jobs,
            "events": [],
            "active_job": "parent",
        }
        store.save()
        mod = importlib.import_module("parent.development")
        detail = {
            key: "入力仕様の人間判断待ち。独立作業は継続。"
            for key in ("reason", "facts", "impact", "resume_condition", "next_action")
        }
    response = mod.stop_worker(session, 10, detail)
    with store.locked():
        jobs = session.row["dispatch"]["jobs"]
        planned = {t["child"]: t for t in response["launch_plan"]["tasks"]}
        assert [planned[n]["state"] for n in (10, 11, 12)] == [
            "stopped",
            "held",
            "continue",
        ]
        assert jobs["10"]["phase"] == "ended" and jobs["12"]["phase"] == "reserved"
        assert jobs["11"]["phase"] == "ended"
        assert session.row["tasks"]["11"]["worker_ended"]
        assert session.row["tasks"]["10"]["worker_ended"]
        session.stop_or_resume(10, detail, True)
        assert session.launch_plan()["tasks"][0]["state"] == "continue"


def test_stop_terminates_running_dependency_but_keeps_independent_worker(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, session, env = workflow(d, monkeypatch, family=True, dependencies={11: [10]})
    upstream = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=10,
        prompt="先行実装。",
        model=None,
        branch="codex/upstream",
        worktree=child_tree(d, "upstream"),
    )
    try:
        launch(d, monkeypatch)
        drain(d, upstream["job_id"])
        d.h.gh.prs.append(
            {
                "number": 50,
                "state": "open",
                "body": "Closes #10",
                "merged_at": None,
                "head": {
                    "ref": "codex/upstream",
                    "sha": d.h.git("rev-parse", "HEAD"),
                    "repo": {"full_name": "o/r"},
                },
            }
        )
        monkeypatch.setenv("FAKE_DISPATCH_HOLD", "1")
        reservations = {
            n: mod.start_worker(
                session,
                d.schedule.directory,
                env,
                child=n,
                prompt="実装を継続。",
                model=None,
                branch=f"codex/worker-{n}",
                worktree=child_tree(d, f"worker-{n}"),
            )
            for n in (11, 12)
        }
        launch(d, monkeypatch)
        jobs = {
            n: d.row()["dispatch"]["jobs"][r["job_id"]] for n, r in reservations.items()
        }
        paths = {
            n: Path(j["directory"]) / "runtime/result.json" for n, j in jobs.items()
        }

        def running() -> bool:
            return all(
                p.exists() and json.loads(p.read_text())["runtime"]["session_id"]
                for p in paths.values()
            )

        # Both workers validate fresh GitHub inputs before the fake CLI starts.
        # This is a hang limit, not a fixed wait or completion inference.
        wait_until(running, timeout=30)
        processes = {n: json.loads(p.read_text())["process"] for n, p in paths.items()}
        result = mod.stop_worker(session, 10, stop_detail())
        with session.store.locked():
            states = {t["child"]: t["state"] for t in result["launch_plan"]["tasks"]}
            assert states == {10: "stopped", 11: "held", 12: "continue"}
            # A stop request never manufactures end evidence or frees a slot.
            assert d.mod.children_pending(session.row) == [11, 12]
            assert "worker_ended" not in session.row["tasks"]["11"]
        drain(d, reservations[11]["job_id"])
        assert not d.mod.alive(processes[11])
        assert d.mod.alive(processes[12])
        assert d.mod.children_pending(d.row()) == [12]
        assert json.loads(paths[11].read_text())["cleanup_complete"]
        assert json.loads(paths[12].read_text())["result"] == "running"
        (Path(jobs[12]["directory"]) / "release").touch()
        drain(d, reservations[12]["job_id"])
        assert json.loads(paths[12].read_text())["result"] == "completed"
    finally:
        d.control.reconcile(stop=True)


COMPLETION_SEED = pytest.StashKey[GateSeed]()


@pytest.fixture
def completed_gate_env(
    parent_env: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> GateEnv:
    # One real merged implementation plus one cancelled sibling exercises the
    # completion/cancellation interaction; independent merge ordering is separate.
    if COMPLETION_SEED not in request.config.stash:
        gate = make_gate_env(parent_env, monkeypatch)
        cache = request.getfixturevalue("tmp_path_factory").mktemp("completion-seed")
        request.config.stash[COMPLETION_SEED] = GateSeed.capture(
            gate, cache / "snapshot"
        )
        return gate
    gate = request.config.stash[COMPLETION_SEED].restore(parent_env, monkeypatch)
    parent_env.calls_path.write_text("")
    return cast(GateEnv, gate)


@pytest.mark.parametrize(
    "change", ["none", "missing", "body", "state_reason", "open_pr", "worker"]
)
def test_completed_parent_distinguishes_confirmed_cancellation_from_success(
    completed_gate_env: GateEnv, change: str
) -> None:
    g, p = completed_gate_env, completed_gate_env.review.p
    p.child("old-plan")
    state = p.state()
    state["issues"]["11"].update(state="closed", state_reason="not_planned")
    p.save(state)
    p.cli("reconcile", "--repair-progress")
    for n in (10,):
        p.cli(
            "verify-result",
            "--child",
            str(n),
            "--evidence-file",
            p.note("親が受入条件・差分・テストを確認した。"),
        )
    spec = {
        "schema_version": 1,
        "reason": "旧案を代替実装へ統合した。",
        "handoff": "残作業は #10 へ引き継いだ。",
        "evidence": "各issueの範囲・受入条件と旧案との差分を親が照合した。",
    }
    if change != "missing":
        receipt = p.cli("record-cancellation", "--child", "11", "--spec", p.spec(spec))
        assert json.loads(receipt.stdout)["state"] == "cancelled"
    merged = g.cli("merge")
    assert merged.returncode == 0, merged.stderr + merged.stdout
    assert len(g.merge_calls()) == 1
    state = p.state()
    if change == "body":
        state["issues"]["11"]["body"] = state["issues"]["11"]["body"].replace(
            spec["handoff"], "確認記録の引継ぎ先を改変した。"
        )
    elif change == "state_reason":
        state["issues"]["11"]["state_reason"] = "duplicate"
    elif change == "open_pr":
        state["prs"].append(p.pr(200, 11))
    p.save(state)
    directory = Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    if change == "worker":
        registry = directory / "registry.json"
        data = json.loads(registry.read_text())
        data["parents"]["o/r#1"]["tasks"]["11"].update(
            delegated=True, delegation_id="unfinished-cancelled-worker"
        )
        registry.write_text(json.dumps(data))
    if change == "none":
        p.announce_completion()
    result = p.cli(
        "workflow-report",
        "--spec",
        p.spec(
            {
                "schema_version": 2,
                "state": "completed",
                "finish": finish_for(p),
                "reason": "全体受入を確認した。",
                "resume_condition": "完了。追加要件は別途判断。",
                "evidence": "実merge/closeと取消理由・引継ぎ先を照合した。",
            }
        ),
        ok=None,
    )
    assert result.returncode == (0 if change == "none" else 2), result.stderr
    if change == "none":
        report = json.loads(result.stdout)
        assert set(report) == {
            "schema_version",
            "state",
            "reason",
            "resume_condition",
            "runtime",
        }
        assert report["runtime"] == {"mode": "dev"}
        assert report["state"] == "completed"
        row = json.loads((directory / "registry.json").read_text())["parents"]["o/r#1"]
        assert row["development_result"]["cancelled"] == [11]
        assert row["development_result"]["prs"] == [100]
        assert "- [ ] #11 old-plan（取消）" in p.state()["issues"]["1"]["body"]
    elif change == "worker":
        assert "termination" in result.stderr
    else:
        assert "cancellation" in result.stderr


@pytest.mark.parametrize("problem", ["handoff", "worker", "open", "all_cancelled"])
def test_cancellation_confirmation_never_hides_unresolved_work(
    parent_env: ParentEnv, problem: str
) -> None:
    p = parent_env
    p.agreed()
    p.child("old-plan")
    if problem == "worker":
        p.cli(
            "delegate",
            "--reserve-only",
            "--child",
            "10",
            "--agent",
            "codex",
            "--branch",
            "codex/old-plan",
            "--worktree",
            str(p.worktree("old-plan")),
        )
    state = p.state()
    if problem != "open":
        state["issues"]["10"].update(state="closed", state_reason="duplicate")
    p.save(state)
    spec = {
        "schema_version": 1,
        "reason": "既存の実装と重複した。",
        "handoff": "残作業なし。既存実装との差分と受入条件を確認した。",
        "evidence": "親が本文と終了を確認した。",
    }
    if problem == "handoff":
        spec["handoff"] = ""
    result = p.cli(
        "record-cancellation", "--child", "10", "--spec", p.spec(spec), ok=None
    )
    assert result.returncode == (0 if problem == "all_cancelled" else 2)
    if problem == "all_cancelled":
        result = p.cli(
            "workflow-report",
            "--spec",
            p.spec(
                {
                    "schema_version": 2,
                    "state": "completed",
                    "finish": {},
                    "reason": "取消だけ。",
                    "resume_condition": "要件を再判断する。",
                    "evidence": "実装完了はない。",
                }
            ),
            ok=False,
        )
        assert "cancellation is not success" in result.stderr


@pytest.mark.parametrize("state", ["waiting", "failed"])
def test_explicit_state_path_and_report_keep_owner_and_use_note(
    parent_env: ParentEnv, state: str
) -> None:
    p = parent_env
    p.agreed()
    p.child("parser")
    actual = Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    alternate = p.root / "explicit-registry"
    shutil.copytree(actual, alternate)
    reason = "CI待ち" if state == "waiting" else "検証失敗"
    response = p.cli(
        "--state-dir",
        str(alternate),
        "workflow-report",
        "--spec",
        p.spec(
            {
                "schema_version": 1,
                "state": state,
                "reason": reason,
                "resume_condition": "CI完了の証拠で明示resume",
                "evidence": "PR #100 のCIが未完了。",
            }
        ),
        extra={"XDG_STATE_HOME": str(p.root / "unused-state")},
    )
    assert json.loads(response.stdout) == {
        "schema_version": 1,
        "state": state,
        "reason": reason,
        "resume_condition": "CI完了の証拠で明示resume",
        "runtime": {"mode": "dev"},
    }
    assert not (p.root / "unused-state").exists()
    row = json.loads((alternate / "registry.json").read_text())["parents"]["o/r#1"]
    assert row["status"] == "active" and row["development_result"]["prs"] == []
    marker = importlib.import_module("parent.policy").events(
        p.comments(), "operator", 1
    )[-1]
    assert marker["event"] == "note"
    assert "human_confirmation" not in json.dumps(marker)
    # Workflow progress must leave the agreement usable for the next action.
    result = p.cli(
        "--state-dir",
        str(alternate),
        "delegate",
        "--reserve-only",
        "--child",
        "10",
        "--agent",
        "codex",
        "--branch",
        "codex/parser",
        "--worktree",
        str(p.worktree("parser")),
    )
    assert json.loads(result.stdout)["action"] == "launch"


def test_standalone_external_dependency_is_rechecked_without_a_fake_child(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    state = p.state()
    state["issues"]["1"].update(
        labels=[], body="## 目的\n実装する。\n\n## 依存関係\n#2\n"
    )
    state["issues"]["2"].update(state="closed", state_reason="completed")
    p.save(state)
    p.agreed()
    planned = json.loads(p.cli("status").stdout)["launch_plan"]
    assert planned["launchable_children"] == [1]
    assert planned["tasks"][0]["dependencies"] == [2]
    p.cli(
        "delegate",
        "--reserve-only",
        "--child",
        "1",
        "--agent",
        "codex",
        "--branch",
        "codex/parser",
        "--worktree",
        str(p.worktree("parser")),
    )
    state = p.state()
    state["issues"]["2"].update(state_reason="not_planned")
    p.save(state)
    planned = json.loads(p.cli("status").stdout)["launch_plan"]
    assert planned["launchable_children"] == []
    assert "dependency_not_completed" in {
        r["code"] for r in planned["tasks"][0]["reasons"]
    }
    assert p.state()["parents"] == {}


def test_workflow_report_rejects_duplicate_json_and_empty_parent_completion(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    p.agreed()
    spec = p.root / "report.json"
    spec.write_text(
        '{"schema_version":1,"schema_version":1,"state":"waiting","reason":"CI待ち","resume_condition":"明示resume","evidence":"未完了"}'
    )
    rejected = p.cli("workflow-report", "--spec", str(spec), ok=False)
    assert "duplicate" in rejected.stderr
    rejected = p.cli(
        "workflow-report",
        "--spec",
        p.spec(
            {
                "schema_version": 2,
                "state": "completed",
                "finish": {},
                "reason": "完了",
                "resume_condition": "なし",
                "evidence": "全体確認した",
            }
        ),
        ok=False,
    )
    assert "acceptance evidence" in rejected.stderr


@pytest.mark.parametrize("gate_env", ["standalone"], indirect=True)
@pytest.mark.parametrize(
    "remote", ["success", "dry_run", "not_closed", "wrong_head", "lost_response"]
)
def test_completed_report_requires_gate_real_merge_close_and_parent_verification(
    gate_env: GateEnv, remote: str
) -> None:
    g, p = gate_env, gate_env.review.p
    p.cli(
        "verify-result",
        "--child",
        "1",
        "--evidence-file",
        p.note("親がdiff・受入条件・テストとPRを確認した。"),
    )
    if remote == "dry_run":
        response = g.cli("merge", AGENT_AUTO_MERGE="0")
    else:
        response = g.cli(
            "merge",
            **(
                {"PARENT_MERGE_SKIP_CLOSE": "1"}
                if remote == "not_closed"
                else {"PARENT_MERGE_RESPONSE_LOST": "1"}
                if remote == "lost_response"
                else {}
            ),
        )
    assert response.returncode == (2 if remote == "dry_run" else 0), response.stderr
    if remote == "dry_run":
        assert "auto_merge_disabled" in response.stderr
    if remote == "wrong_head":
        state = p.state()
        state["prs"][0]["head"]["sha"] = "f" * 40
        p.save(state)
    if remote in {"success", "lost_response"}:
        p.announce_completion()
    completed = p.cli(
        "workflow-report",
        "--spec",
        p.spec(
            {
                "schema_version": 2,
                "state": "completed",
                "finish": finish_for(p),
                "reason": "受入と実merge/closeを確認した。",
                "resume_condition": "完了。追加要件は別途判断。",
                "evidence": "全体の受入条件をdiffとテストで確認。PR #100 の実mergeとissue closeを照合。",
            }
        ),
        ok=None,
    )
    assert completed.returncode == (
        0 if remote in {"success", "lost_response"} else 2
    ), completed.stderr
    if completed.returncode == 0:
        assert json.loads(completed.stdout)["state"] == "completed"
    assert len(g.merge_calls()) == (0 if remote == "dry_run" else 1)
    assert len(g.review.calls()) == 1


def adoption_source() -> tuple[str, list[dict[str, Any]]]:
    props = importlib.import_module("issues.report_proposals")
    policy = importlib.import_module("parent.policy")
    proposal = props.Proposal(
        section="その他の助言",
        title="境界を検証する",
        evidence="fake gh",
        purpose="保守性",
        scope="parserとテスト",
        expected_effect="不正入力の拒否",
        acceptance=("境界を検証できる",),
    )
    markdown, _ = props.render_proposals([proposal], "20261019")
    body = (
        "<!-- ops-report:v2 slot=20261019 since=2026-10-16T00:00:00+00:00 until=2026-10-19T00:00:00+00:00 proposals=1 status=complete -->\n"
        + props.PROPOSALS_BEGIN
        + "\n"
        + markdown.replace("- [ ] **", "- [x] **")
        + props.PROPOSALS_END
        + "\n"
    )
    _, parsed = importlib.import_module("parent.proposals").parse_report(body)
    return body, [
        {
            "source": {
                "proposal_id": "R-20261019-01",
                "report_number": 90,
                "option": None,
            },
            "proposal_sha256": policy.digest(parsed[0].snapshot()),
        }
    ]


def bind_adoption(p: ParentEnv, target: int) -> None:
    body, bindings = adoption_source()
    state = p.state()
    state["issues"]["90"] = {
        **state["issues"]["1"],
        "number": 90,
        "id": 10090,
        "title": "運用レポート",
        "body": body,
        "labels": [{"name": "ops-report"}],
    }
    state["issues"][str(target)]["body"] = p.formats.bind_task(
        state["issues"][str(target)]["body"],
        plan="a" * 64,
        node="parser",
        bindings=bindings,
    )
    p.save(state)


@pytest.mark.parametrize("target", [1, 10])
def test_delegate_checks_context_adoption_on_parent_and_child(
    parent_env: ParentEnv, target: int
) -> None:
    p = parent_env
    p.agreed()
    p.child("parser")
    bind_adoption(p, target)
    if target == 1:
        p.agreed()  # Freeze the fixture's provenance before revoking its adoption.
    state = p.state()
    state["issues"]["90"]["body"] = state["issues"]["90"]["body"].replace(
        "- [x] **", "- [ ] **"
    )
    p.save(state)
    response = p.cli(
        "delegate",
        "--reserve-only",
        "--child",
        "10",
        "--agent",
        "codex",
        "--branch",
        "codex/parser",
        "--worktree",
        str(p.worktree("parser")),
        ok=False,
    )
    assert "adoption" in response.stderr
    assert not json.loads(p.cli("status").stdout)["tasks"]["10"].get("delegated")


@pytest.mark.parametrize("action", ["approve", "reject"])
def test_preflight_decision_paths(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    mod, session, env = workflow(d, monkeypatch, family=True)
    tree = child_tree(d)
    before = d.row()
    with pytest.raises(ValueError, match="undelivered planning decision"):
        mod.start_worker(
            session,
            d.schedule.directory,
            env,
            child=10,
            prompt="初回調査。",
            model=None,
            branch="codex/parser",
            worktree=tree,
            additional="未配送判断がないため補足を配送できない。",
        )
    assert d.row() == before
    first = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=10,
        prompt="\n根拠と設計を調査する。\r\n",
        planning=True,
        model=None,
        branch="codex/parser",
        worktree=tree,
    )
    try:
        launch(d, monkeypatch)
        previous = drain(d, first["job_id"])
        answer = (
            "質問なしを確認。提案どおり実装する。"
            if action == "approve"
            else "今回は実装へ移行しない。回答を確認して終了する。"
        )
        saved = decide_plan(session, 10, action, answer)
        second = mod.start_worker(
            session,
            d.schedule.directory,
            env,
            child=10,
            prompt=None,
            model=None,
            continuation="終了と元sessionを確認。",
        )
        job = d.row()["dispatch"]["jobs"][second["job_id"]]
        assert job["preflight"]["decision_id"] == saved["decision_id"]
        assert job["preflight"]["phase"] == (
            "implementing" if action == "approve" else "planning"
        )
        assert answer in (Path(job["directory"]) / "prompt.md").read_text()
        launch(d, monkeypatch)
        current = drain(d, second["job_id"])
        old = json.loads(
            (Path(previous["directory"]) / "runtime/result.json").read_text()
        )
        new = json.loads(
            (Path(current["directory"]) / "runtime/result.json").read_text()
        )
        assert old["contract"] == new["contract"]
        assert old["runtime"]["session_id"] == new["runtime"]["session_id"]
        assert first["delegation_id"] != second["delegation_id"]
        logged = [
            json.loads(Path(t["log"]["journal"]).read_text())
            for t in d.row()["tasks"]["10"]["preflight"]["turns"]
        ]
        assert logged[0]["source"]["public_key"] == logged[1]["source"]["public_key"]
        assert logged[0]["files"]["instruction.md"] == "\n根拠と設計を調査する。\r\n"
        assert logged[1]["files"]["instruction.md"] == answer
        metadata = json.loads(logged[1]["files"]["meta.json"])
        assert metadata["turn"]["phase"] == job["preflight"]["phase"]
        assert metadata["decision"] == {"action": action, "source_sequence": 1}
        assert metadata["worker"]["selected"] == {
            "model": WORKER_DEFAULT_MODEL,
            "effort": "max",
        }
        assert len((d.h.root / "runtime-calls.jsonl").read_text().splitlines()) == 2
        if action == "reject":
            assert decide_plan(session, 10)["action"] == "approve"
        assert d.mod.children_pending(d.row()) == []
    finally:
        d.control.reconcile(stop=True)


def test_dependency_merge_does_not_force_replanning(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, session, env = workflow(d, monkeypatch, family=True, dependencies={11: [10]})
    dep = {
        "number": 50,
        "state": "open",
        "body": "Closes #10",
        "merged_at": None,
        "head": {
            "ref": "test",
            "sha": d.h.git("rev-parse", "HEAD"),
            "repo": {"full_name": "o/r"},
        },
    }
    d.h.gh.prs.append(dep)
    first = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=11,
        prompt="依存を確認。",
        planning=True,
        model=None,
        branch="codex/parser",
        worktree=child_tree(d),
    )
    try:
        launch(d, monkeypatch)
        previous = drain(d, first["job_id"])
        decide_plan(session, 11)
        pending = mod.start_worker(
            session,
            d.schedule.directory,
            env,
            child=11,
            prompt=None,
            model=None,
            continuation="終了を確認。",
        )
        dep.update(state="closed", merged_at="2026-11-08T00:00:00Z")
        d.h.gh.issues[10].update(state="closed", state_reason="completed")
        launch(d, monkeypatch)
        current = drain(d, pending["job_id"])
        assert not current.get("cancelled_before_start")
        assert (
            json.loads(
                (Path(current["directory"]) / "runtime/result.json").read_text()
            )["result"]
            == "completed"
        )
        assert current["preflight"]["phase"] == "implementing"
        assert current["resume_from"] == str(Path(previous["directory"]) / "runtime")
        assert not d.row()["tasks"]["11"]["preflight"]["invalidations"]
    finally:
        d.control.reconcile(stop=True)


@pytest.mark.parametrize("change", ["generation", "basis"])
def test_handoff_continues_original_worker_session(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    mod, session, env = workflow(d, monkeypatch, family=True)
    monkeypatch.setattr(mod, "Runtime", d.mod.Runtime)
    first = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=10,
        prompt="初回調査。",
        planning=True,
        model=None,
        branch="codex/parser",
        worktree=child_tree(d),
    )
    try:
        launch(d, monkeypatch)
        previous = drain(d, first["job_id"])
        decide_plan(session, 10)
        row = d.row()
        row["dispatch"]["wake_requested"] = False
        d.update(row)
        d.runtime(d.job(), live=False)
        d.control.reconcile()
        if change == "generation":
            with session.store.locked():
                session.lifecycle("handoff_pending", "元workerの終了を確認、次の親へ。")
            new_session = importlib.import_module("parent.session").ParentSession(
                d.h.gh, session.store, 1, "claude:new-owner"
            )
        else:
            new_session = session
        with new_session.store.locked():
            if change == "generation":
                new_session.accept(
                    "既存worktreeと元workerを引き継ぐ。", summary="既存workerの引継ぎ"
                )
                # A crashed old supervisor may have missed a terminal run.
                # Cleanup is real; only the dispatcher's end marker is absent.
                missed = new_session.row["dispatch"]["jobs"][first["job_id"]]
                missed["phase"] = "starting"
                new_session.row["tasks"]["10"].pop("worker_ended")
                new_session.store.save()
            new_session.checking()
            new_session.agree(
                {
                    "purpose": "既存作業の再確認",
                    "scope": "同じ子とworktree",
                    "behavior": "再調査後に判断する",
                    "acceptance": "同じsessionの維持",
                    "human_confirmation": "fixtureの新担当で確認済み。",
                }
            )
            result = mod.refresh_worker_plan(
                new_session,
                d.schedule.directory,
                10,
                "旧親・全子の終了、元contract、現担当の新根拠を確認。",
            )
            assert result["result"] == "controller_updated"
            other = copy.deepcopy(new_session.row)
            other.update(session="claude:other-owner", tasks={})
            other["dispatch"].update(session=other["session"], phase="reserved")
            new_session.store.parents["o/r#2"] = other
            new_session.store.save()
        held = d.row()
        with pytest.raises(ValueError, match="parent execution slots"):
            mod.start_worker(
                new_session,
                d.schedule.directory,
                {"CLAUDE_CODE_SESSION_ID": "new-owner"}
                if change == "generation"
                else env,
                child=10,
                prompt="枠が空くまで再調査を予約しない。",
                model=None,
                continuation="終了を照合した。",
            )
        observed = d.row()
        assert set(observed["dispatch"]["jobs"]) == set(held["dispatch"]["jobs"])
        assert (
            observed["tasks"]["10"]["delegation_id"]
            == held["tasks"]["10"]["delegation_id"]
        )
        with new_session.store.locked():
            del new_session.store.parents["o/r#2"]
            new_session.store.save()
        resumed = mod.start_worker(
            new_session,
            d.schedule.directory,
            {"CLAUDE_CODE_SESSION_ID": "new-owner"} if change == "generation" else env,
            child=10,
            prompt="新しい根拠と担当で再調査する。",
            model=None,
            continuation="引継ぎと回収を確認。",
        )
        launch(d, monkeypatch)
        current = drain(d, resumed["job_id"])
        assert current["preflight"]["phase"] == "implementing"
        assert current["task_id"] == previous["task_id"]
        before = json.loads(
            (Path(previous["directory"]) / "runtime/result.json").read_text()
        )
        after = json.loads(
            (Path(current["directory"]) / "runtime/result.json").read_text()
        )
        assert before["contract"] == after["contract"]
        assert before["runtime"]["session_id"] == after["runtime"]["session_id"]
        assert d.mod.children_pending(d.row()) == []
        assert d.row()["dispatch"]["phase"] == "waiting"
        jobs_before = len(d.row()["dispatch"]["jobs"])
        d.control.reconcile(stop=True)
        d.control.resume(1, "引継ぎ後の明示停止を解除する。")
        assert d.row()["dispatch"]["phase"] == "waiting"
        assert len(d.row()["dispatch"]["jobs"]) == jobs_before
    finally:
        d.control.reconcile(stop=True)


@pytest.mark.parametrize("started", [False, True])
def test_legacy_dispatch_phase_uses_normal_continuation(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, started: bool
) -> None:
    mod, session, env = workflow(d, monkeypatch, family=True)
    first = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=10,
        prompt="移行前の調査。",
        model=None,
        branch="codex/parser",
        worktree=child_tree(d),
    )
    try:
        if started:
            launch(d, monkeypatch)
            previous = drain(d, first["job_id"])
        else:
            with session.store.locked():
                dispatch = session.row["dispatch"]
                d.control.cancel_reservation(
                    session.row,
                    dispatch["jobs"][first["job_id"]],
                    "fixture cancelled before start",
                )
                session.store.save()
            previous = d.row()["dispatch"]["jobs"][first["job_id"]]
        directory = Path(previous["directory"]) / "runtime"
        original = (directory / "result.json").read_bytes() if started else None
        row = d.row()
        row["tasks"]["10"].pop("preflight")
        row["dispatch"]["jobs"][first["job_id"]].pop("preflight")
        d.update(row)
        resumed = mod.start_worker(
            session,
            d.schedule.directory,
            env,
            child=10,
            prompt="保存済み記録からの継続作業。",
            model=None,
            continuation="元sessionを確認。",
        )
        launch(d, monkeypatch)
        current = drain(d, resumed["job_id"])
        assert current["preflight"]["phase"] == "implementing"
        assert current["resume_from"] == (str(directory) if started else None)
        if original is not None:
            assert (directory / "result.json").read_bytes() == original
        assert "preflight" not in d.row()["dispatch"]["jobs"][first["job_id"]]
    finally:
        d.control.reconcile(stop=True)


def test_managed_worker_can_resume_after_merge(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, session, env = workflow(d, monkeypatch, family=True)
    tree = child_tree(d)
    first = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=10,
        prompt="実装を確認する。",
        model=None,
        branch="codex/parser",
        worktree=tree,
    )
    try:
        launch(d, monkeypatch)
        previous = drain(d, first["job_id"])
        d.h.gh.issues[10].update(state="closed", state_reason="completed")
        d.h.gh.prs.append(
            {
                "number": 100,
                "body": "Closes #10",
                "state": "closed",
                "merged_at": "2026-11-08T00:00:00Z",
                "head": {
                    "ref": "codex/parser",
                    "sha": d.h.git("rev-parse", "HEAD"),
                    "repo": {"full_name": "o/r"},
                },
            }
        )
        d.h.gh.prs.append(
            {
                **d.h.gh.prs[-1],
                "number": 101,
                "state": "open",
                "merged_at": None,
            }
        )
        continued = mod.start_worker(
            session,
            d.schedule.directory,
            env,
            child=10,
            prompt="merge後の受入条件を確認する。",
            model=None,
            continuation="元runの終了を照合。",
        )
        launch(d, monkeypatch)
        current = drain(d, continued["job_id"])
        assert not current.get("cancelled_before_start")
        assert current["resume_from"] == str(Path(previous["directory"]) / "runtime")
        before = json.loads(
            (Path(previous["directory"]) / "runtime/result.json").read_text()
        )
        after = json.loads(
            (Path(current["directory"]) / "runtime/result.json").read_text()
        )
        assert before["runtime"]["session_id"] == after["runtime"]["session_id"]
    finally:
        d.control.reconcile(stop=True)


def test_unrelated_prose_change_does_not_cancel_a_reserved_worker(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, session, env = workflow(d, monkeypatch, family=True)
    first = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=10,
        prompt="独立した実装を進める。",
        model=None,
        branch="codex/parser",
        worktree=child_tree(d),
    )
    try:
        d.h.gh.issues[11]["body"] += "\n\n## 補足\n別の子の検証順序を説明する。\n"
        launch(d, monkeypatch)
        job = drain(d, first["job_id"])
        assert not job.get("cancelled_before_start")
        assert (
            json.loads((Path(job["directory"]) / "runtime/result.json").read_text())[
                "result"
            ]
            == "completed"
        )
    finally:
        d.control.reconcile(stop=True)


def test_handoff_transfers_control_before_publication_and_old_parent_completion(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, session, _ = workflow(d, monkeypatch, family=True)
    previous = d.job()
    d.runtime(previous, live=False, state="completed")
    with session.store.locked():
        session.lifecycle("handoff_pending", "次の担当へ引き継ぐ。")
    successor = importlib.import_module("parent.session").ParentSession(
        d.h.gh, session.store, 1, "claude:next-owner"
    )
    post = successor.post
    observed = []

    def completion_during_publication(event: dict[str, Any], text: str) -> Any:
        row = successor.row
        assert row["dispatch"]["session"] == row["session"] == "claude:next-owner"
        assert row["dispatch"]["controller_mode"] == "handoff"
        proof = d.mod.Runtime(Path(previous["runner"])).inspect(
            Path(previous["directory"]) / "runtime"
        )
        d.control._finish("o/r#1", row, row["dispatch"]["jobs"][previous["id"]], proof)
        assert row["status"] == "active"
        successor.store.save()
        observed.append(True)
        return post(event, text)

    monkeypatch.setattr(successor, "post", completion_during_publication)
    with successor.store.locked():
        successor.accept("保存済み作業を引き継ぐ。", summary="保存済み作業の引継ぎ")
        assert successor.owner()["status"] == "active"
        with pytest.raises(ValueError, match="別セッション"):
            session.owner()
    assert observed


def test_register_after_dispatcher_handoff_requires_its_own_assignment_record(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, session, _ = workflow(d, monkeypatch, family=True)
    parent = importlib.import_module("parent.session")
    write_error = importlib.import_module("parent.github").GitHubWriteError
    successor = parent.ParentSession(d.h.gh, session.store, 1, "claude:next-owner")

    def reject() -> None:
        raise write_error("injected assignment rejection (HTTP 403)", status=403)

    with session.store.locked():
        session.lifecycle("handoff_pending", "旧親runtimeも含めて引き継ぐ。")
        successor.accept("保存済み作業を引き継ぐ。", summary="保存済み作業の引継ぎ")
        successor.lifecycle("released", "同じセッションで手動担当を取り直す。")
        previous = copy.deepcopy(successor.row)
        with pytest.raises(
            ValueError, match="reconcile the previous dispatcher runtimes"
        ):
            successor.register()
        assert successor.row == previous

    d.runtime(d.job(), live=False)
    d.control.reconcile()
    with session.store.locked():
        previous = copy.deepcopy(successor.row)

        d.h.gh.on_write = reject
        failed = successor.register()
        assert failed["assignment"] == "active"
        assert "HTTP 403" in failed["assignment_evidence"]["error"]
        d.h.gh.on_write = None
        current = successor.status()
        assert current["assignment_evidence"]["status"] == "missing"
        assert successor.row["generation"] == previous["generation"] + 1
        assert "dispatch" not in successor.row
        assert successor.row["dispatch_history"][-1] == previous["dispatch"]

        with pytest.raises(ValueError, match="assignment record missing"):
            successor.agree(
                {
                    "purpose": "回収の検証",
                    "scope": "現在の世代",
                    "behavior": "担当記録を照合する",
                    "acceptance": "担当記録が1件ある",
                    "human_confirmation": "現在の担当で合意する。",
                }
            )
        with pytest.raises(ValueError, match="assignment record missing"):
            successor.create_child({})

        assert "assignment_evidence" not in successor.register()
        assert "assignment_evidence" not in successor.register()
        [assigned] = [e for e in successor.history() if e["event"] == "assigned"]
        assert assigned["generation"] == successor.row["generation"]
        successor.agreed()


@pytest.mark.parametrize("operation", ["inspect", "stop"])
def test_worker_commands_wait_for_runner_outside_registry(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    from tests.support.agents_ops.registry_io import observations, status_runner

    mod, session, env = workflow(d, monkeypatch, family=True)
    reserved = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=10,
        prompt="実装する。",
        model=None,
        branch="codex/parser",
        worktree=child_tree(d),
    )
    output = d.h.root / "parent-runner-probes.jsonl"
    runner = status_runner(
        d.h.root / "parent-status", d.h.store.directory / "registry.lock", output
    )
    row = d.row()
    job = row["dispatch"]["jobs"][reserved["job_id"]]
    job.update(phase="starting", runner=str(runner))
    d.update(row)
    d.runtime(job, live=True)
    if operation == "inspect":
        result = mod.inspect_worker(session, 10)
        assert result["termination_confirmed"] is False
    else:
        assert mod.stop_worker(session, 10, stop_detail())["result"] == "stop_requested"
        assert d.row()["tasks"]["10"]["stopped"] is True
    observations(output)


@pytest.mark.parametrize("cancelled", [False, True])
def test_inspect_worker_preserves_state_without_creating_registry_lock(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, cancelled: bool
) -> None:
    mod, session, env = workflow(d, monkeypatch, family=True)
    reserved = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=10,
        prompt="実装する。",
        model=None,
        branch="codex/parser",
        worktree=child_tree(d),
    )
    if cancelled:
        mod.stop_worker(session, 10, stop_detail())
    else:
        row = d.row()
        job = row["dispatch"]["jobs"][reserved["job_id"]]
        job["phase"] = "starting"
        d.update(row)
        d.runtime(job, live=True)
    monkeypatch.setattr(mod, "Runtime", FixtureRuntime)
    registry_lock = d.h.store.directory / "registry.lock"
    registry_lock.unlink()

    def state_files() -> dict[Path, tuple[bytes, int, int]]:
        return {
            path.relative_to(d.h.store.directory): (
                path.read_bytes(),
                path.stat().st_mtime_ns,
                path.stat().st_mode,
            )
            for path in d.h.store.directory.rglob("*")
            if path.is_file()
        }

    before = state_files()
    result = mod.inspect_worker(session, 10)
    assert result["job_id"] == reserved["job_id"]
    assert result["termination_confirmed"] is cancelled
    assert result["cancelled_before_start"] is cancelled
    assert not registry_lock.exists()
    assert state_files() == before


@pytest.mark.parametrize("change", ["job", "run", "delegation", "generation"])
def test_inspect_worker_rejects_changed_snapshot(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    mod, session, env = workflow(d, monkeypatch, family=True)
    reserved = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=10,
        prompt="実装する。",
        model=None,
        branch="codex/parser",
        worktree=child_tree(d),
    )
    row = d.row()
    job = row["dispatch"]["jobs"][reserved["job_id"]]
    job["phase"] = "starting"
    d.update(row)
    d.runtime(job, live=True)
    peer_registry = []

    class ConcurrentRuntime(FixtureRuntime):
        def inspect(self, directory: Path, *, stop: bool = False) -> dict[str, Any]:
            assert not stop
            proof: dict[str, Any] = super().inspect(directory, stop=stop)
            if change == "run":
                replacement = copy.deepcopy(proof["record"])
                replacement["run_id"] = "replacement-run"
                (directory / "result.json").write_text(json.dumps(replacement))
            else:
                peer = d.row()
                if change == "job":
                    replaced = peer["dispatch"]["jobs"].pop(reserved["job_id"])
                    replaced["id"] = "replacement-job"
                    peer["dispatch"]["jobs"][replaced["id"]] = replaced
                elif change == "delegation":
                    peer["tasks"]["10"]["delegation_id"] = "replacement-delegation"
                else:
                    peer["generation"] += 1
                d.update(peer)
            peer_registry.append(d.h.store.path.read_bytes())
            return proof

    monkeypatch.setattr(mod, "Runtime", ConcurrentRuntime)
    with pytest.raises(ValueError, match="changed|照合"):
        mod.inspect_worker(session, 10)
    assert peer_registry == [d.h.store.path.read_bytes()]


def test_worker_log_capture_and_receive_git_release_registry(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support.agents_ops.registry_io import observations, probe_code

    mod, session, env = workflow(d, monkeypatch, family=True)
    tree = child_tree(d)
    lock, output = (
        d.h.store.directory / "registry.lock",
        d.h.root / "log-git-probes.jsonl",
    )
    real_git = shutil.which("git")
    assert real_git
    git = d.h.root / "bin/git"
    # Observe the parent-side git calls. A newly spawned runner may begin its
    # own startup checks during the deliberately short final Popen fence.
    code = "\n".join("    " + line for line in probe_code(lock, output).splitlines())
    git.write_text(
        f"#!{sys.executable}\nimport os as _os\nif _os.getppid() == {os.getpid()}:\n"
        + code
        + f"\nimport sys\n_os.execv({real_git!r}, [{real_git!r}, *sys.argv[1:]])\n"
    )
    git.chmod(0o700)
    first = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=10,
        prompt="実装する。",
        model=None,
        branch="codex/parser",
        worktree=tree,
    )
    job = d.row()["dispatch"]["jobs"][first["job_id"]]
    path = Path(job["log_journal"])
    captured = importlib.import_module("worker_logs.journal").read(path)
    assert captured["state"] == "captured"
    try:
        launch(d, monkeypatch)
        drain(d, first["job_id"], timeout=30)
        received = importlib.import_module("worker_logs.journal").read(path)
        assert received["receipt"]["head_at_finish"] == d.h.git("rev-parse", "HEAD")
        observations(output)
    finally:
        d.control.reconcile(stop=True)


@pytest.mark.parametrize("operation", ["start", "inspect", "stop"])
def test_worker_entry_rejects_client_bound_to_another_store_instance(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    mod, session, _ = workflow(d, monkeypatch, family=True)
    mismatched = copy.copy(session)
    mismatched.store = mod.workflow_store(session.store.directory, d.schedule.directory)
    calls = len(d.h.gh.calls)
    with pytest.raises(ValueError, match="transaction's Store instance"):
        if operation == "start":
            mod.start_worker(
                mismatched,
                d.schedule.directory,
                {},
                child=10,
                prompt="実装する。",
                model=None,
            )
        elif operation == "inspect":
            mod.inspect_worker(mismatched, 10)
        else:
            mod.stop_worker(mismatched, 10, stop_detail())
    assert len(d.h.gh.calls) == calls


def test_two_workers_on_one_issue_keep_dispatch_jobs_separate(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, primary, env = workflow(d, monkeypatch)
    helper = primary.for_worker("quality")

    def start(session: Any, name: str) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            mod.start_worker(
                session,
                d.schedule.directory,
                env,
                child=1,
                prompt=name,
                model=None,
                branch="codex/" + name,
                worktree=child_tree(d, name),
            ),
        )

    first = start(primary, "implementation")
    second = start(helper, "quality")
    try:
        assert mod.children_pending(d.row()) == [1, 1]
        assert mod.inspect_worker(primary, 1)["job_id"] == first["job_id"]
        assert mod.inspect_worker(helper, 1)["job_id"] == second["job_id"]
        launch(d, monkeypatch)
        drain(d, first["job_id"])
        drain(d, second["job_id"])
        assert mod.inspect_worker(helper, 1)["termination_confirmed"]
        continued = mod.start_worker(
            helper,
            d.schedule.directory,
            env,
            child=1,
            prompt="compare results",
            model=None,
            continuation="inspect the saved results",
        )
        job = d.row()["dispatch"]["jobs"][continued["job_id"]]
        assert job["resume_from"] == str(
            Path(d.row()["dispatch"]["jobs"][second["job_id"]]["directory"]) / "runtime"
        )
        mod.stop_worker(helper, 1, {"reason": "quality complete"})
        assert d.row()["dispatch"]["jobs"][continued["job_id"]]["phase"] == "ended"
        assert mod.inspect_worker(primary, 1)["job_id"] == first["job_id"]
    finally:
        d.control.reconcile(stop=True)
