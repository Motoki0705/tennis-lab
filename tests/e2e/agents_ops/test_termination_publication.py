"""Actual lifecycle producers, real Git, and the shared fake GitHub boundary."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from tests.support.agents_ops.decision_publication import (
    DecisionEnv,
    navigation,
    publication,
)
from tests.support.agents_ops.runtime_dev import use_repository
from tests.support.agents_ops.worker_logs import journal
from tests.support.agents_ops.worker_logs import schema as worker_schema

capture: Any = importlib.import_module("decision_logs.capture")
sources: Any = importlib.import_module("decision_logs.parent_sources")
lifecycle: Any = importlib.import_module("worker_logs.lifecycle")
continuation: Any = importlib.import_module("parent.log_publication")
store_module: Any = importlib.import_module("parent.state")


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DecisionEnv:
    value = DecisionEnv(tmp_path, monkeypatch)
    original = publication.Publisher
    monkeypatch.setattr(
        publication,
        "Publisher",
        lambda root, log, github=None, **kw: original(
            root, log, github or value.github, **kw
        ),
    )
    use_repository(monkeypatch, value.root)
    return value


def canonical_comment(
    env: DecisionEnv,
    event: str,
    *,
    generation: int = 1,
    state: str | None = None,
    number: int,
) -> None:
    op = capture.Operation.begin(
        env.state,
        "o/r",
        1,
        "parent.release" if event != "completion" else "parent.workflow-report",
        "record",
    )
    token = capture.CURRENT.set(op)
    try:
        payload = {"parent": 1, "event": event, "generation": generation}
        if state is not None:
            payload["state"] = state
        sources.comment(
            SimpleNamespace(gh=SimpleNamespace(repo="o/r"), parent=1),
            payload,
            importlib.import_module("parent.policy").marker(payload)
            + "\n\nExplicit canonical parent statement.",
            {"id": number},
        )
        op.finish({"recorded": True})
    finally:
        capture.CURRENT.reset(token)


def end(
    env: DecisionEnv, *, event: str = "ended", generation: int = 1
) -> dict[str, Any]:
    owner = {
        "session": "codex:fixture",
        "generation": generation,
        "status": "active" if event == "handoff_accepted" else event,
        "tasks": {},
        "reviews": [],
    }
    journal.atomic(
        env.state / "registry.json", {"version": 1, "parents": {"o/r#1": owner}}
    )
    args = SimpleNamespace(
        command="release" if event == "ended" else "handoff",
        accept=event == "handoff_accepted",
        ended=True,
        dry_run=False,
    )
    store = store_module.Store(env.state)
    instance = continuation.Continuation(args, store, "o/r", 1, owner["session"])
    if event == "ended":
        with store.locked(), instance.ending_assignment():
            pass  # The fixture has already written the confirmed assignment.
    result = instance.complete(
        args, {"assignment": event, "parent_action_applied": True}
    )
    assert result["parent_action_applied"] is True
    return cast(dict[str, Any], result["publication_exit"])


def resume(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *command: str,
    code: int = 0,
) -> dict[str, Any]:
    cli = importlib.import_module("parent.cli_impl")
    monkeypatch.setattr(cli, "GitHub", lambda *a, **kw: SimpleNamespace(repo="o/r"))
    monkeypatch.setattr(cli, "session_identity", lambda _: "codex:fixture")
    assert (
        cli.main(
            ["--repo", "o/r", "--parent", "1", "--state-dir", str(env.state), *command]
        )
        == code
    )
    response = json.loads(capsys.readouterr().out)
    path = (
        env.state / "publication-exits" / worker_schema.sha(b"o/r") / "1/1-ended.json"
    )
    assert json.loads(path.read_bytes()) == response["publication_exit"]
    return cast(dict[str, Any], response)


@pytest.mark.parametrize("event", ["ended", "handoff_pending", "handoff_accepted"])
def test_exit_after_publication_links_acceptance_and_end_without_publication_loop(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    event: str,
) -> None:
    canonical_comment(env, "completion", state="completed", number=901)
    assert lifecycle.publish_decisions("o/r", 1, state_dir=env.state, root=env.root)[
        "saved_to_main"
    ]
    before = env.upstream_files()
    generation = 2 if event == "handoff_accepted" else 1
    canonical_comment(
        env,
        "handoff" if event == "handoff_accepted" else event,
        generation=generation,
        number=902,
    )
    order = []
    for name, label in (
        ("continue_workers", "workers"),
        ("capture_exit", "capture"),
        ("publish_decisions", "decisions"),
        ("record_exit", "checkpoint"),
    ):
        original = getattr(continuation, name)

        def wrapped(
            *a: Any, _original: Any = original, _label: str = label, **kw: Any
        ) -> Any:
            order.append(_label)
            if _label == "decisions":
                assert not list((env.state / "publication-exits").rglob("*.json"))
            return _original(*a, **kw)

        monkeypatch.setattr(continuation, name, wrapped)
    checkpoint = end(env, event=event, generation=generation)
    assert order == (
        ["capture", "checkpoint"]
        if event == "ended"
        else ["workers", "capture", "decisions", "checkpoint"]
    )
    assert checkpoint["remaining_complete"] is True
    assert checkpoint["decision_resume_command"] == (
        "parent --repo o/r --parent RECOVERY_PARENT publish-decision-log --unassigned-parent 1"
        if event == "ended"
        else "parent --repo o/r --parent 1 publish-decision-log"
    )
    if event == "ended":
        assert checkpoint["remaining"] and env.upstream_files() == before
        resumed = resume(env, monkeypatch, capsys, "publish-decision-log")
        assert resumed["unpublished"] == 0 and resumed["saved_to_main"]
        checkpoint = resumed["publication_exit"]
    assert checkpoint["remaining"] == []
    saved = env.upstream_files()
    assert all(saved[name] == raw for name, raw in before.items() if "/event-" in name)
    page = saved[".agents/logs/parents/parent-1/README.md"].decode()
    assert "issuecomment-902" in page
    assert ("最後の親の受入（明示記録時点）: completed" in page) is (generation == 1)
    rows = navigation.records(saved)
    fact = next(
        r["data"]["observation"]
        for r in rows
        if r["kind"] == "result"
        and r["data"].get("observation", {}).get("kind") == "termination"
    )
    assert fact["event"] == event
    assert fact["acceptance"]["state"] == (
        "unverified" if generation == 2 else "completed"
    )
    calls = list(env.github.calls)
    for _ in range(2):
        assert lifecycle.publish_decisions(
            "o/r", 1, state_dir=env.state, root=env.root
        )["saved_to_main"]
    assert env.github.calls == calls


def test_interrupted_exit_reconciliation_keeps_remaining_actor_and_resume(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    canonical_comment(env, "ended", number=903)
    # Existing pending and newly captured records must both finish in one retry.
    log = lifecycle.decision_journal("o/r", 1, state_dir=env.state)
    env.github.pause_reads = True
    assert env.decision_publisher(log).publish()["state"] == "pending"
    pending = end(env)
    assert pending["remaining"] and pending["error"] is None
    failed = resume(env, monkeypatch, capsys, "publish-decision-log", code=2)
    assert (
        failed["publication_exit"]["remaining"] and failed["publication_exit"]["error"]
    )
    env.github.pause_reads = False
    resumed = resume(env, monkeypatch, capsys, "publish-decision-log")
    final = resumed["publication_exit"]
    assert final["remaining"] == [] and final["error"] is None
    assert resumed["unpublished"] == 0
    assert env.github.calls == ["create", "merge"] * 2
    page = env.upstream_files()[".agents/logs/parents/parent-1/README.md"].decode()
    assert "公開の担当: unassigned" in page
    assert "publish-worker-log" in page and "publish-decision-log" in page
    assert "https://github.com/o/r/pull/" in page
    assert "issuecomment-903" in page


@pytest.mark.parametrize("corrupt_decision_journal", [False, True])
def test_scoped_worker_resume_refreshes_ended_checkpoint(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    corrupt_decision_journal: bool,
) -> None:
    path = env.ready(legacy=True)
    service = importlib.import_module("worker_logs.service")
    monkeypatch.setattr(
        service, "Publisher", lambda root, target: env.publisher(target)
    )
    pending = end(env)
    assert {r["kind"] for r in pending["remaining"]} == {"worker_log", "decision_log"}
    assert env.github.calls == []
    if corrupt_decision_journal:
        log = lifecycle.decision_journal("o/r", 1, state_dir=env.state)
        log.path.write_bytes(b'{"entries":')
    value = resume(
        env,
        monkeypatch,
        capsys,
        "publish-worker-log",
        "--all-parents",
        "--source-parent",
        "1",
        code=2 if corrupt_decision_journal else 0,
    )
    checkpoint = value["publication_exit"]
    assert checkpoint["remaining_complete"] is (not corrupt_decision_journal)
    if corrupt_decision_journal:
        assert value["error"] == checkpoint["error"] == "journal_unavailable"
        assert checkpoint["remaining"] == []
        assert [row["kind"] for row in checkpoint["unavailable_namespaces"]] == [
            "decision_log"
        ]
    else:
        assert [r["kind"] for r in checkpoint["remaining"]] == ["decision_log"]
    assert value["logs"][0]["saved_to_main"] is True
    assert journal.read(path)["state"] == "merged" and env.github.calls == [
        "create",
        "merge",
    ]


def test_maintenance_replays_worker_and_decision_journals_after_owner_ends(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = importlib.import_module("worker_logs.service")
    maintenance = importlib.import_module("parent.publication_maintenance")
    monkeypatch.setattr(service, "Publisher", lambda root, path: env.publisher(path))
    path = env.ready(legacy=True)
    canonical_comment(env, "ended", number=905)
    checkpoint = end(env)
    assert {r["kind"] for r in checkpoint["remaining"]} == {"worker_log", "decision_log"}
    store = store_module.Store(env.state)
    before = store.read_record("o/r#1")
    env.github.pause_reads = True
    failed = maintenance.maintain("o/r", store, env.root, None)
    assert failed["remaining"][0]["error"]
    assert {r["kind"] for r in failed["remaining"][0]["remaining"]} == {
        "worker_log", "decision_log"
    }
    env.github.pause_reads = False
    assert maintenance.maintain("o/r", store, env.root, None)["remaining"] == []
    assert journal.read(path)["state"] == "merged"
    log = lifecycle.decision_journal("o/r", 1, state_dir=env.state)
    assert all(r["publication_status"] == "published" for r in log.status())
    exit_path = env.state / "publication-exits" / worker_schema.sha(b"o/r") / "1/1-ended.json"
    assert json.loads(exit_path.read_text())["remaining"] == []
    assert store.read_record("o/r#1") == before
    calls = list(env.github.calls)
    assert maintenance.maintain("o/r", store, env.root, None)["remaining"] == []
    assert env.github.calls == calls


def test_maintenance_retries_conflict_observed_before_merge(
    env: DecisionEnv,
) -> None:
    maintenance = importlib.import_module("parent.publication_maintenance")
    log = env.capture()
    env.github.mergeable = False
    blocked = env.decision_publisher(log).publish()
    assert blocked["state"] == "blocked" and blocked["error"] == "merge_conflict"
    assert env.github.calls.count("merge") == 0
    journal.atomic(
        env.state / "registry.json",
        {
            "version": 1,
            "parents": {
                "o/r#1": {
                    "session": "codex:fixture",
                    "generation": 1,
                    "status": "active",
                    "tasks": {},
                    "reviews": [],
                }
            },
        },
    )
    (pr,) = env.github.rows.values()
    pr["mergeable"] = True
    store = store_module.Store(env.state)
    assert maintenance.maintain("o/r", store, env.root, 1)["remaining"] == []
    assert all(row["publication_status"] == "published" for row in log.status())
    assert env.github.calls.count("create") == env.github.calls.count("merge") == 1


def test_supervisor_exit_publishes_typed_checkpoint_and_explicit_acceptance(
    env: DecisionEnv,
) -> None:
    canonical_comment(env, "completion", state="completed", number=904)
    checkpoint = lifecycle.finish_supervised(
        "o/r", 1, 1, state_dir=env.state, root=env.root
    )
    assert checkpoint["remaining"] == [] and checkpoint["error"] is None
    saved = env.upstream_files()
    page = saved[".agents/logs/parents/parent-1/README.md"].decode()
    assert (
        "issuecomment-904" in page
        and "最後の親の受入（明示記録時点）: completed" in page
    )
    fact = next(
        r
        for r in navigation.records(saved)
        if r["kind"] == "result"
        and r["data"].get("observation", {}).get("kind") == "termination"
    )
    assert fact["data"]["previous_result_id"] is not None


@pytest.mark.parametrize("fault", ["unknown_count", "capture_failed"])
def test_exit_keeps_unknown_inventory_or_capture_failure_without_veto(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fault: str,
) -> None:
    if fault == "unknown_count":
        missing = capture.Operation.begin(env.state, "o/r", 1, "parent.note", "record")
        missing.mark_failed(lost_source="fixture.source")
    else:
        bridge = importlib.import_module("decision_logs.lifecycle")

        def unavailable(*a: Any, **kw: Any) -> None:
            raise OSError("fixture capture unavailable")

        monkeypatch.setattr(bridge, "capture_termination", unavailable)
    value = end(env)
    assert value["event"] == "ended"
    assert (
        store_module.Store(env.state).read_data()["parents"]["o/r#1"]["status"]
        == "ended"
    )
    if fault == "unknown_count":
        assert value["remaining"][0]["unpublished_count"] is None
        assert value["remaining"][0]["error"] == "input_capture_failed"
        resumed = resume(env, monkeypatch, capsys, "publish-decision-log", code=2)
        assert resumed["publication_exit"]["remaining"][0]["unpublished_count"] is None
        page = env.upstream_files()[".agents/logs/parents/parent-1/README.md"].decode()
        assert "未公開記録数: 未確認" in page
    else:
        assert value["error"] == "input_capture_failed"
