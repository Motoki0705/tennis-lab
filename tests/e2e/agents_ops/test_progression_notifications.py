"""Real controller outbox, registry and receiver transports with disposable peers."""

from __future__ import annotations

import importlib
import json
import socket
import tempfile
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.agents_ops.test_agy_parent import _agy_env, _pre_invocation
from tests.e2e.agents_ops.test_board_doorbell import (
    THREAD,
    Bells,
    inbox_socket,
    wait_received,
)
from tests.e2e.agents_ops.test_board_doorbell import (
    bells as bells,
)
from tests.e2e.agents_ops.test_board_messages import board as board
from tests.e2e.agents_ops.test_board_messages import labels as labels
from tests.e2e.agents_ops.test_board_messages import world as world
from tests.e2e.agents_ops.test_manual_worker_runs import store as parent_store
from tests.e2e.agents_ops.test_parent_session import ParentEnv
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.support.agents_ops.agy_tui import OTHER, ROOT, foreground
from tests.support.agents_ops.locks import available


def engine_for(
    bells: Bells,
    monkeypatch: pytest.MonkeyPatch,
    *,
    parent: int = 3,
    prs: tuple[int, ...] = (11,),
    suffix: str = "a",
) -> Any:
    progression = importlib.import_module("lib.ops_review.progression")
    backend = importlib.import_module("lib.ops_review.progression_backend")
    path = bells.w.labels.registry
    monkeypatch.setenv("XDG_STATE_HOME", bells.w.labels.env["XDG_STATE_HOME"])
    store = progression.Store(path.parent)
    with store.snapshot():
        row = store.parents[f"o/r#{parent}"]
    identifier = f"parent-{parent}-{suffix * 32}"
    state = progression.new_state(
        {
            "schema_version": 4,
            "review_run_id": identifier,
            "repo": "o/r",
            "parent_issue": parent,
            "prs": [{"number": pr, "head_sha": "a" * 40, "issues": []} for pr in prs],
        },
        owner=row["session"],
        generation=row["generation"],
    )
    state_path = path.parent / "progressions" / identifier / "state.json"
    engine = progression.Engine(
        state_path, backend.LiveBackend(state, store), state=state
    )
    engine.save()
    return engine


def saved_notices(engine: Any) -> list[dict[str, Any]]:
    with engine.backend.store.snapshot() as store:
        row = store.parents[engine.backend.key]
    return sorted(
        row.get("progression_notifications", {}).values(), key=lambda n: n["event_id"]
    )


def replay_saved_events(engine: Any) -> None:
    for event in engine.state["events"]:
        event["delivered"] = False
    engine.save()
    restarted = type(engine)(engine.path, engine.backend)
    restarted.deliver()


def test_claude_bells_are_durable_private_and_idempotent(
    bells: Bells, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = engine_for(bells, monkeypatch)
    notifiers = bells.modules.notifiers
    send = notifiers.claude
    attempts = []

    def check_before_send(env: dict[str, str], bell: Any) -> Any:
        state_dir = engine.backend.store.directory
        assert available(state_dir / "registry.lock")
        assert not available(state_dir / "ownership.lock")
        record = saved_notices(engine)[-1]
        assert record["delivery"]["state"] == "notification_uncertain"
        attempts.append(bell.idempotency_key)
        return send(env, bell)

    monkeypatch.setattr(notifiers, "claude", check_before_send)
    before = bells.w.message_rows()
    with inbox_socket() as (path, received, condition):
        env = bells.claude(3, path)
        credential = env["CLAUDE_CODE_MESSAGING_TOKEN"]
        engine.state["review"]["result"] = {
            "summary": "Review",
            "blockers": [{"prs": [11], "title": "Failed conversion", "detail": credential}],
            "minors": [{"prs": [11], "title": "Naming", "detail": "Clarify the variable"}],
            "unchecked": [],
        }
        # A previous controller may have saved a severity notification before
        # delivery. It must still project safe counts and a receipt address.
        engine.state["events"].append(
            {
                "id": 1,
                "kind": "blocker",
                "pr": None,
                "delivered": False,
                "reason": "blocker findings require parent instruction",
                "review_counts": {"blockers": 1, "minors": 1, "unchecked": 0},
            }
        )
        engine.deliver()
        engine.pause(
            engine.state["targets"]["11"], f"observation_failed: {path} {credential}"
        )
        engine.emit("publication_warning", reason=f"sensitive diagnostic {credential}")
        engine.state["status"] = "completed"
        engine.emit("completed")
        wait_received(received, condition, 4)
        replay_saved_events(engine)
        records = saved_notices(engine)
        assert [record["kind"] for record in records] == [
            "blocker",
            "parent_wait",
            "publication_warning",
            "completed",
        ]
        assert [record["delivery"]["state"] for record in records] == ["notified"] * 4
        assert records[1]["reason"] == "observation_failed"
        assert records[2]["reason"] == "details_in_merge_status"
        assert [message[1]["msg_id"] for message in received] == attempts
        assert len(set(attempts)) == 4
        assert all(
            message[0] == {"type": "auth", "token": credential} for message in received
        )
        messages = [message[1]["message"]["content"] for message in received]
        run = engine.state["id"]
        assert records[0]["review_counts"] == {"blockers": 1, "minors": 1, "unchecked": 0}
        assert "blocker 1 / minor 1 / 未確認 0" in messages[0]
        identifier = importlib.import_module(
            "lib.ops_review.progression_notify"
        ).receipt_id(run, 2)
        assert messages[1] == (
            f"[merge-progression:{run}#2] parent #3 PR #11 parent_wait (observation_failed)。"
            f"tl parent --parent 3 receive-worker --result-id {identifier}"
        )
        assert " PR #" not in messages[-1]
        public = json.dumps(records + messages)
        for private in (str(path), credential, env["CLAUDE_CODE_SESSION_ID"]):
            assert private not in public
    assert bells.w.message_rows() == before


def test_codex_uses_the_bound_thread_and_sends_one_line_once(
    bells: Bells, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, _, calls = bells.codex()
    engine = engine_for(bells, monkeypatch, parent=2)
    config = Path(env["CODEX_HOME"]) / "fake.json"
    data = json.loads(config.read_text())
    data["private"] = str(bells.modules.receivers.root(env) / "progression-queue")
    config.write_text(json.dumps(data))
    engine.state["status"] = "completed"
    engine.emit("completed")
    replay_saved_events(engine)
    (call,) = [json.loads(line) for line in calls.read_text().splitlines()]
    run = engine.state["id"]
    identifier = importlib.import_module(
        "lib.ops_review.progression_notify"
    ).receipt_id(run, 1)
    assert call["args"][4:] == [
        THREAD,
        "--message",
        f"[merge-progression:{run}#1] parent #2 completed。"
        f"tl parent --parent 2 receive-worker --result-id {identifier}",
    ]
    assert call["cwd"] == str(bells.home / "original cwd")
    assert call["phases"] == ["uncertain"]
    (notice,) = saved_notices(engine)
    assert notice["delivery"]["state"] == "notified"
    assert THREAD not in json.dumps(notice)


def test_archived_blocker_notice_is_pending_in_both_status_views(
    bells: Bells, monkeypatch: pytest.MonkeyPatch
) -> None:
    bells.codex()
    engine = engine_for(bells, monkeypatch, parent=2)
    engine.state["status"] = "parent_wait"
    engine.state["review"].update(
        stage="parent_wait",
        result={
            "verdict": "major",
            "summary": "Review",
            "major": [{"prs": [11], "title": "Wrong input", "detail": "Needs a fix"}],
        },
    )
    engine.emit("major", reason="major findings require parent instruction")
    notify = importlib.import_module("lib.ops_review.progression_notify")
    gate = importlib.import_module("lib.ops_review.merge_gate_impl")
    store = engine.backend.store
    key = engine.backend.key
    status = notify.notifications(store, key, store.read_record(key))
    merge_status = gate.view(engine.path, store=store)["progression_notifications"]
    assert status == merge_status
    assert status[0]["acknowledged"] is False


def test_worker_result_reconciles_codex_acceptance_after_interruption(
    bells: Bells, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, _, calls = bells.codex()
    config = Path(env["CODEX_HOME"]) / "fake.json"
    data = json.loads(config.read_text())
    data["private"] = str(bells.modules.receivers.root(env) / "progression-queue")
    config.write_text(json.dumps(data))
    store = importlib.import_module("board.access").registry_store(env)
    workers = importlib.import_module("parent.worker_notifications")
    lifecycle = importlib.import_module("board.lifecycle")
    with store.locked():
        row = store.parents["o/r#2"]
        notice = workers.record(
            row,
            {
                "id": "followup",
                "delegation_id": "delegation",
                "run_dir": str(bells.home / "run"),
                "owner": row["session"],
                "generation": row["generation"],
                "state": "done",
                "reason": None,
            },
            20,
            "primary",
        )
        assert notice is not None
        store.save()
    identifier = notice["id"]

    def interrupt(*_args: Any) -> None:
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(workers, "_save_delivery", interrupt)
        with pytest.raises(InterruptedError):
            workers.publish(env, store, "o/r", 2, f"codex:{THREAD}", notice)
    row = store.read_record("o/r#2")
    assert (
        row[workers.FIELD][identifier]["delivery"]["state"] == "notification_uncertain"
    )
    for _ in range(2):
        lifecycle.deliver_held(env)
    row = store.read_record("o/r#2")
    (pending,) = workers.pending(row, f"codex:{THREAD}")
    assert pending["id"] == identifier and pending["delivery"]["state"] == "notified"
    assert len(calls.read_text().splitlines()) == 1


def test_restoration_retries_only_proven_unsent_legacy_worker_results(
    bells: Bells,
) -> None:
    env = bells.w.env(3)
    store = importlib.import_module("board.access").registry_store(env)
    workers = importlib.import_module("parent.worker_notifications")
    lifecycle = importlib.import_module("board.lifecycle")
    by_state = {}
    with store.locked():
        row = store.parents["o/r#3"]
        for state in ("route_unavailable", "notification_uncertain"):
            notice = workers.record(
                row,
                {
                    "id": state,
                    "delegation_id": "delegation",
                    "run_dir": str(bells.home / state),
                    "owner": row["session"],
                    "generation": row["generation"],
                    "state": "done",
                    "reason": None,
                },
                30,
                "primary",
            )
            assert notice is not None
            notice["delivery"] = {
                "state": state,
                "reason": state,
                "engine": "claude",
                "at": 100.0,
            }
            by_state[state] = notice["id"]
        store.save()
    with inbox_socket() as (path, messages, condition):
        env = bells.claude(3, path, source="resume")
        for _ in range(2):
            lifecycle.deliver_held(env)
        wait_received(messages, condition)
    assert [message[1]["msg_id"] for message in messages] == [
        by_state["route_unavailable"]
    ]
    row = store.read_record("o/r#3")
    assert {
        notice["id"]: notice["delivery"]["state"]
        for notice in workers.pending(row, row["session"])
    } == {
        by_state["route_unavailable"]: "notified",
        by_state["notification_uncertain"]: "notification_uncertain",
    }


def test_two_parents_share_the_receiver_and_continue_independently(
    bells: Bells, monkeypatch: pytest.MonkeyPatch
) -> None:
    bells.w.migrate_sessions()
    bells.w.share_session(8, 3)
    bells.w.change(8, generation=1)
    first = engine_for(bells, monkeypatch, parent=3, prs=(11,))
    second = engine_for(bells, monkeypatch, parent=8, prs=(22,))
    monkeypatch.setenv("AGENT_AUTO_MERGE", "1")
    monkeypatch.setattr(first.backend, "changes", lambda _: {})
    with inbox_socket() as (socket_path, received, condition):
        env = bells.claude(3, socket_path)
        for engine, pr in ((first, "11"), (second, "22")):
            engine.pause(engine.state["targets"][pr], "ci_timeout")
        wait_received(received, condition, 2)
        assert len({bell[1]["msg_id"] for bell in received}) == 2
        for bell, parent in zip(received, (3, 8), strict=True):
            assert f"parent #{parent}" in bell[1]["message"]["content"]

        # A valid notice copied into the wrong parent row is not owned there,
        # even when the session and generation both match.
        wrong_parent = saved_notices(first)[0]
        with second.backend.store.locked() as store:
            inbox = store.parents["o/r#8"]["progression_notifications"]
            inbox["wrong-parent"] = wrong_parent
            legacy = first.state["events"][0]
            inbox[f"{first.state['id']}:{legacy['id']}"] = dict(legacy)
            store.save()
        lines = bells.modules.display.context(env).splitlines()
        assert [line for line in lines if "[merge-progression]" in line] == [
            f"[merge-progression] 未確認通知:1件（PR #{pr} parent_wait / run={engine.state['id']}）。"
            f"parent --parent {parent} merge-status --run-id {engine.state['id']} で確認。"
            for engine, parent, pr in ((first, 3, 11), (second, 8, 22))
        ]
        first.continue_run("最初の親の進行だけ再開する。")
        context = bells.modules.display.context(env)
        assert "--parent 3 merge-status" not in context
        assert "--parent 8 merge-status" in context


def test_departed_parent_does_not_contribute_to_the_shared_display_and_hook(
    bells: Bells, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = bells.w
    w.migrate_sessions()
    w.share_session(8, 3)
    identity = "claude:board-owner-3"
    w.labels.save_session_summary(identity, "親二件の表示")
    pane = w.live_parent(3)
    w.labels.env["HERDR_PANE_ID"] = pane
    env = w.env(3)
    state = importlib.import_module("parent.state")
    workers = importlib.import_module("parent.worker_notifications")
    store = state.Store(w.labels.registry.parent)
    with store.locked():
        store.migrate()

    def worker_result(parent: int, child: int) -> Any:
        with store.locked():
            row = store.parents[f"o/r#{parent}"]
            notice = workers.record(
                row,
                {
                    "id": f"followup-{child}",
                    "delegation_id": f"delegation-{child}",
                    "run_dir": str(bells.home / str(child)),
                    "owner": row["session"],
                    "generation": row["generation"],
                    "state": "done",
                    "reason": None,
                },
                child,
                "primary",
            )
            store.save()
        return notice

    for parent, child in ((3, 301), (8, 801)):
        engine = engine_for(bells, monkeypatch, parent=parent)
        engine.pause(engine.state["targets"]["11"], "ci_timeout")
        worker_result(parent, child)
    w.post(to=[w.assignments[3].name])

    def check_projection(*, two: bool) -> None:
        synced = w.labels.hook("SessionStart", "board-owner-3", source="resume")
        assert synced.returncode == 0, synced.stderr
        tokens = w.labels.read()["panes"][pane]["tokens"]
        assert tokens["tl_issue"] == ("#3 #8" if two else "#3")
        assert tokens["tl_inbox_label"] == "未読:1"
        assert tokens["tl_worker_result_label"].startswith(
            "未対応:2件 #301" if two else "未対応:1件 #301"
        )
        context = bells.modules.display.context(env)
        for command in ("merge-status", "status"):
            assert f"--parent 3 {command}" in context
            assert (f"--parent 8 {command}" in context) is two

    check_projection(two=True)
    for phase in ("handoff_pending", "released"):
        with store.locked():
            state.set_assignment_status(store.parents["o/r#8"], phase)
            store.save()
        check_projection(two=False)

    with store.locked():
        retired = store.parents["o/r#8"]
        reservation = f"dispatcher-reservation:{'e' * 32}"
        row = state.start_fresh_assignment(
            retired,
            reservation,
            retired["generation"] + 1,
            origin="dispatcher",
            owner_mode="autonomous",
        )
        row["dispatch"] = {"phase": "reserved", "session": reservation}
        store.parents["o/r#8"] = row
        store.save()
    check_projection(two=False)

    with store.locked():
        # A manual recipient has a new owner and generation. Historical
        # notices deliberately survive in the row and can still be audited.
        other = store.parents["o/r#1"]
        replacement = {
            **retired,
            "session": other["session"],
            "generation": row["generation"] + 1,
        }
        state.set_assignment_status(replacement, "active")
        state.confirm_owner_mode(replacement, "manual")
        state.confirm_owner_mode(other, "manual")
        store.parents["o/r#8"] = replacement
        store.save()
    check_projection(two=False)
    with inbox_socket() as (path, received, condition):
        recipient = bells.claude(1, path)
        assert "--parent 8 " not in bells.modules.display.context(recipient)
        adopted = engine_for(bells, monkeypatch, parent=8, suffix="b")
        adopted.pause(adopted.state["targets"]["11"], "ci_timeout")
        notice = worker_result(8, 802)
        workers.publish(recipient, store, "o/r", 8, replacement["session"], notice)
        wait_received(received, condition, 2)
        assert all("parent #8" in bell[1]["message"]["content"] for bell in received)
        context = bells.modules.display.context(recipient)
        assert "--parent 8 merge-status" in context and "#802" in context
        assert "#801" not in context


def test_handoff_inherits_pending_review_and_worker_receipts(
    parent_env: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = parent_env
    registry = parent_store(p)
    p.cli("register")
    p.migrate_board()
    p.cli("register", parent="2")
    remote = p.state()
    remote["issues"]["3"] = {**remote["issues"]["2"], "id": 10003, "number": 3}
    p.save(remote)
    receiver = {"CLAUDE_CODE_SESSION_ID": "private-receiving-session"}
    p.cli("register", parent="3", extra=receiver)

    progression = importlib.import_module("lib.ops_review.progression")
    notify = importlib.import_module("lib.ops_review.progression_notify")
    workers = importlib.import_module("parent.worker_notifications")
    identifier = "parent-1-" + "a" * 32
    path = registry.directory / "progressions" / identifier / "state.json"
    with registry.locked():
        row = registry.parents["o/r#1"]
        state = progression.new_state(
            {
                "schema_version": 4,
                "review_run_id": identifier,
                "repo": "o/r",
                "parent_issue": 1,
                "prs": [
                    {"number": pr, "head_sha": "a" * 40, "issues": []}
                    for pr in (11, 12)
                ],
            },
            owner=row["session"],
            generation=row["generation"],
        )
        state["status"] = "parent_wait"
        for target in state["targets"].values():
            target.update(stage="parent_wait", resume_stage="gate_wait")
        for serial in (1, 2, 3, 4, 5):
            event: dict[str, Any] = {
                "id": serial,
                "kind": "parent_wait",
                "pr": 12 if serial == 5 else 11,
                "reason": "auto_merge_disabled",
                "changes": {},
                "delivered": serial < 4,
            }
            state["events"].append(event)
            if event["delivered"]:
                saved = (
                    dict(event)
                    if serial == 2
                    else notify.record(state, event, float(serial))
                )
                if serial == 3:
                    saved["delivery"] = notify.delivery("notified", "claude", 3.0)
                row.setdefault("progression_notifications", {})[
                    f"{identifier}:{serial}"
                ] = saved
        row["post_merge_confirmations"] = [identifier]
        state["notification_acknowledgements"] = {"11": 1}
        path.parent.mkdir(parents=True)
        progression.save(path, state)
        for child in (101, 102):
            receipt = workers.record(
                row,
                {
                    "id": f"followup-{child}",
                    "delegation_id": f"delegation-{child}",
                    "run_dir": str(p.root / str(child)),
                    "owner": row["session"],
                    "generation": row["generation"],
                    "state": "done",
                    "reason": None,
                },
                child,
                "primary",
            )
            assert receipt is not None
            receipt["acknowledged"] = child == 101
            receipt["delivery"] = notify.delivery("notified", "claude", 3.0)
        registry.save()
    receipt_id = receipt["id"]
    note = p.note("未対応を次の担当へ渡す。")
    p.cli("handoff", "--note-file", note)
    assert "progression_notifications" not in json.loads(p.cli("status").stdout)

    def check_status() -> None:
        result = p.cli("status", extra=receiver)
        assert receiver["CLAUDE_CODE_SESSION_ID"] not in result.stdout
        assert str(p.root) not in result.stdout
        value = json.loads(result.stdout)
        assert {n["event_id"] for n in value["progression_notifications"]} == {
            2,
            3,
            4,
            5,
        }
        assert {n["generation"] for n in value["progression_notifications"]} == {2}
        assert (
            next(n for n in value["progression_notifications"] if n["event_id"] == 3)[
                "delivery"
            ]["state"]
            == "notified"
        )
        assert value["worker_results"]["count"] == 1
        assert value["worker_results"]["pending"][0]["id"] == receipt_id
        assert value["worker_results"]["pending"][0]["delivery"]["state"] == "notified"

    for _ in range(2):
        p.cli("handoff", "--accept", "--note-file", note, extra=receiver, summary=None)
        check_status()
    with registry.locked():
        # The previous generation recorded only the display predecessor.
        row = registry.parents["o/r#1"]
        del row["notification_owners"]
        registry.save()
    check_status()
    display = importlib.import_module("board.display")
    outgoing = display.context(p.env)
    incoming = display.context({**p.env, **receiver})
    assert "--parent 1" not in outgoing
    assert "--parent 1 merge-status" in incoming and "#102" in incoming
    notices = importlib.import_module("parent.worker_notifications")
    owner = f"claude:{receiver['CLAUDE_CODE_SESSION_ID']}"
    assert p.cli("receive-worker", "--result-id", receipt_id, ok=False).returncode == 2
    assert (
        p.cli(
            "receive-worker",
            "--result-id",
            receipt_id,
            parent="3",
            extra=receiver,
            ok=False,
        ).returncode
        == 2
    )
    ack = notices.acknowledge(registry, "o/r#1", owner, receipt_id)
    assert ack["acknowledged"] and ack["generation"] == 2
    notices.refresh_display({**p.env, **receiver}, registry, "o/r", 1, owner, 2)
    assert "#102" not in display.context({**p.env, **receiver})

    # Resume at the boundary after merge-continue has rebound the saved run.
    backend_module = importlib.import_module("lib.ops_review.progression_backend")
    state = progression.read(path)
    state.update(owner=f"claude:{receiver['CLAUDE_CODE_SESSION_ID']}", generation=2)
    backend = backend_module.LiveBackend(state, registry)
    monkeypatch.setattr(backend, "local", lambda _: None)
    monkeypatch.setattr(backend, "changes", lambda _: {})
    delivered = []
    send = backend.notify

    def record_delivery(current: dict[str, Any], event: dict[str, Any]) -> None:
        delivered.append((event["id"], event["pr"]))
        send(current, event)

    monkeypatch.setattr(backend, "notify", record_delivery)
    engine = progression.Engine(path, backend, state=state)
    engine.continue_run("最初のPRだけ再開する。", prs=[11])
    engine.deliver()
    engine.deliver()  # A retry does not send the remaining event again.
    assert delivered == [(5, 12)]
    current = json.loads(p.cli("status", extra=receiver).stdout)
    assert [(n["event_id"], n["pr"]) for n in current["progression_notifications"]] == [
        (5, 12)
    ]


def test_handled_dispatcher_parent_uses_manual_route_in_both_controller_formats(
    bells: Bells, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = engine_for(bells, monkeypatch)
    with engine.backend.store.locked() as store:
        store.parents["o/r#3"]["dispatch"] = {
            "controller_mode": "handoff",
            "phase": "waiting",
            "wake_requested": False,
        }
        store.save()
    with inbox_socket() as (socket_path, received, condition):
        env = bells.claude(3, socket_path)
        with monkeypatch.context() as patch:

            def old_controller(state: dict[str, Any], event: dict[str, Any]) -> None:
                with engine.backend.store.locked() as store:
                    row = store.parents["o/r#3"]
                    row["progression_notifications"] = {
                        f"{state['id']}:{event['id']}": dict(event)
                    }
                    store.save()

            patch.setattr(engine.backend, "notify", old_controller)
            engine.pause(engine.state["targets"]["11"], "ci_timeout")
        assert received == []
        assert "未確認通知:1件" in bells.modules.display.context(env)

        engine.emit("publication_warning")
        wait_received(received, condition)
        assert "parent #3" in received[0][1]["message"]["content"]
        with engine.backend.store.snapshot() as store:
            row = store.parents["o/r#3"]
            assert not row["dispatch"]["wake_requested"]
            assert row["dispatch"]["phase"] == "waiting"
            notify = importlib.import_module("lib.ops_review.progression_notify")
            old, new = notify.notifications(store, "o/r#3", row)
        assert old["delivery"]["state"] == "legacy_controller_event"
        assert new["delivery"]["state"] == "notified"


def test_agy_defers_to_its_foreground_hook(
    bells: Bells, monkeypatch: pytest.MonkeyPatch
) -> None:
    bells.w.change(3, session=f"agy:{ROOT}")
    engine = engine_for(bells, monkeypatch)
    engine.pause(engine.state["targets"]["11"], "ci_timeout")
    (notice,) = saved_notices(engine)
    assert notice["delivery"]["state"] == "awaiting_hook"
    routing = importlib.import_module("lib.ops_review.progression_notify")
    separate = type(engine.backend.store)(bells.home / "separate-parent-state")
    assert (
        routing.deliver_bell(
            bells.w.labels.env, separate, notice, engine.state["owner"]
        )
        == "route_unavailable"
    )
    assert not (bells.w.store.directory / "receivers").exists()
    with foreground(bells.home / "agy") as tui:
        assert tui.lock(ROOT)
        tui.metadata(ROOT)
        env = _agy_env(bells.w.labels.env)
        injected = _pre_invocation(tui, env, bells.home)
        (step,) = injected["injectSteps"]
        line = step["systemMessage"]["systemMessage"]
        assert (
            f"未確認通知:1件（PR #11 parent_wait / run={engine.state['id']}）" in line
        )
        assert ROOT not in line
        assert tui.lock(OTHER)
        assert _pre_invocation(tui, env, bells.home) == {}
        assert _pre_invocation(tui, env, bells.home, OTHER) == {}


@pytest.mark.parametrize(
    ("route", "expected"),
    [
        ("no_board", "route_unavailable"),
        ("unregistered", "route_unavailable"),
        ("stopped", "route_unavailable"),
        ("refused", "receiver_not_accepting"),
        ("exception", "notification_uncertain"),
    ],
)
def test_unavailable_bell_still_appears_in_hook_context(
    bells: Bells, monkeypatch: pytest.MonkeyPatch, route: str, expected: str
) -> None:
    engine = engine_for(bells, monkeypatch)
    display = bells.modules.display
    env = bells.w.env(3)
    board_context = display.context(env)
    if route == "no_board":
        bells.w.store.path.unlink()
        board_context = ""
    if route == "exception":

        def raise_private(*args: Any) -> Any:
            raise RuntimeError("private credential with /private/path")

        monkeypatch.setattr(bells.modules.notifiers, "claude", raise_private)
    with tempfile.TemporaryDirectory(prefix="progression-bell-") as short:
        path = Path(short) / "inbox.sock"
        if route in {"stopped", "refused"}:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
                server.bind(str(path))
                server.listen()
                env = bells.claude(
                    3, path, accept="hold" if route == "refused" else "accept"
                )
            assert path.is_socket()
        engine.pause(engine.state["targets"]["11"], "ci_timeout")
        assert engine.state["events"][0]["delivered"]
        (notice,) = saved_notices(engine)
        assert notice["delivery"]["state"] == notice["delivery"]["reason"] == expected
        assert "private credential" not in json.dumps(notice)
        assert display.context(env).splitlines() == [
            *board_context.splitlines(),
            f"[merge-progression] 未確認通知:1件（PR #11 parent_wait / run={engine.state['id']}）。"
            f"parent --parent 3 merge-status --run-id {engine.state['id']} で確認。",
        ]


def test_no_bell_to_a_stale_generation_or_a_replaced_owner(
    bells: Bells, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = engine_for(bells, monkeypatch)
    routing = importlib.import_module("lib.ops_review.progression_notify")
    with inbox_socket() as (path, received, _):
        env = bells.claude(3, path)
        context = bells.modules.display.context(env)
        bells.w.change(3, generation=old.state["generation"] + 1)
        old.pause(old.state["targets"]["11"], "ci_timeout")
        assert saved_notices(old) == []
        current = engine_for(bells, monkeypatch, suffix="b")
        current.pause(current.state["targets"]["11"], "ci_timeout")
        assert saved_notices(current)[0]["delivery"]["state"] == "route_unavailable"
        bells.claude(3, path)
        deliver = routing.deliver_bell

        def replace_owner(
            env: dict[str, str], store: Any, notice: dict[str, Any], owner: str
        ) -> str:
            assert (
                saved_notices(current)[-1]["delivery"]["state"]
                == "notification_uncertain"
            )
            with store.ownership(), store.locked():
                store.parents["o/r#3"].update(session="claude:new-owner", generation=3)
                store.save()
            return str(deliver(env, store, notice, owner))

        monkeypatch.setattr(routing, "deliver_bell", replace_owner)
        current.emit("parent_wait", reason="recovery_required")
        assert saved_notices(current)[-1]["delivery"]["state"] == "owner_changed"
        assert received == []
        assert bells.modules.display.context(env) == ""
        assert bells.modules.display.context(bells.w.env(3)) == context


def test_partial_continuation_hides_only_the_resolved_notice(
    bells: Bells, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = engine_for(bells, monkeypatch, prs=(11, 12))
    monkeypatch.setenv("AGENT_AUTO_MERGE", "1")
    monkeypatch.setattr(engine.backend, "changes", lambda _: {})
    env = bells.w.env(3)
    display = bells.modules.display
    initial = display.context(env)
    first, second = engine.state["targets"]["11"], engine.state["targets"]["12"]
    engine.pause(first, "ci_timeout")
    engine.pause(second, "ci_timeout")
    assert "未確認通知:2件" in display.context(env)
    engine.continue_run("1 件目だけを再開する。", prs=[11])
    assert "未確認通知:1件（PR #12 parent_wait" in display.context(env)
    engine.pause(first, "ci_timeout")
    assert "未確認通知:2件（PR #11 parent_wait" in display.context(env)
    engine.continue_run("残りを再開する。")
    assert display.context(env) == initial
    engine.pause(first, "ci_timeout")
    bells.w.change(3, status="released")
    assert display.context(env) == ""
