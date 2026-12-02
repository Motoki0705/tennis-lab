"""The TUI bridge must clear only its own pane before a subsequent model turn."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from tests.e2e.agents_ops.test_board import private_output_absent, run_board
from tests.e2e.agents_ops.test_board_doorbell import THREAD, Bells
from tests.e2e.agents_ops.test_board_doorbell import bells as bells
from tests.e2e.agents_ops.test_board_messages import board as board
from tests.e2e.agents_ops.test_board_messages import world as world
from tests.e2e.agents_ops.test_herdr_labels import Labels
from tests.e2e.agents_ops.test_herdr_labels import labels as labels
from tests.e2e.agents_ops.test_herdr_labels import named_labels as named_labels


def terminal_clear(
    labels: Labels, payload: Any, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "herdr_labels.codex_terminal_clear"],
        input=json.dumps(payload),
        env=env or labels.env,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )


def codex_pane(labels: Labels, sid: str) -> dict[str, str]:
    env = {k: v for k, v in labels.env.items() if not k.startswith("CLAUDE_")}
    env.update(CODEX_SESSION_ID=sid, CODEX_THREAD_ID=sid)
    state = labels.read()
    state["panes"]["w1:p1"]["agent"] = "codex"
    labels.write(state)
    return env


def test_native_clear_fences_old_session_and_binds_new_daemon_tools(
    labels: Labels,
) -> None:
    old, new = str(uuid4()), str(uuid4())
    env = codex_pane(labels, old)
    labels.set_registry({"o/r#42": labels.owner(identity=f"codex:{old}")})
    bound = labels.run(
        "bind",
        "--herdr-session",
        "default",
        "--pane",
        "w1:p1",
        "--terminal",
        "term-a",
        env=env,
    )
    assert bound.returncode == 0, bound.stderr
    assert labels.run("sync", env=env).returncode == 0
    synced = labels.read()["panes"]["w1:p1"]["tokens"]
    assert (synced["tl_engine"], synced["tl_issue"]) == ("codex", "#42")
    registry = labels.registry.read_bytes()
    other = labels.read()["panes"]["w1:p2"]

    result = terminal_clear(
        labels, {"version": 1, "event": "clear", "session_id": new}, env
    )
    assert result.returncode == 0, result.stderr
    state = labels.read()
    assert state["panes"]["w1:p1"].get("display_agent") is None
    assert state["panes"]["w1:p1"]["tokens"] == {"other": "keep"}
    assert state["panes"]["w1:p2"] == other
    assert labels.registry.read_bytes() == registry
    late = labels.run("sync", env=env)
    assert late.returncode == 2 and "no longer the active session" in late.stderr

    # Shared daemon tools do not inherit HERDR_ variables. The trusted TUI saved the
    # actual destination; the new root can register and label itself without guesses.
    daemon_env = {k: v for k, v in env.items() if not k.startswith("HERDR_")}
    daemon_env.update(CODEX_SESSION_ID=new, CODEX_THREAD_ID=new)
    labels.set_registry({"o/r#42": labels.owner(identity=f"codex:{new}")})
    synced = labels.run("sync", "--parent", "42", env=daemon_env)
    assert synced.returncode == 0, synced.stderr
    assert labels.read()["panes"]["w1:p1"]["display_agent"] == "表示の要約"
    assert labels.read()["panes"]["w1:p2"] == other


@pytest.mark.parametrize("display", ["#42 · 関連", "親未登録", "custom display"])
def test_native_clear_handles_migrated_and_unmanaged_displays(
    labels: Labels, display: str
) -> None:
    sid = str(uuid4())
    env = codex_pane(labels, sid)
    state = labels.read()
    pane = state["panes"]["w1:p1"]
    pane["display_agent"] = display
    if display != "custom display":
        pane["tokens"].update(tl_topic="dsh起動方法", tl_engine="codex")
    labels.write(state)
    result = terminal_clear(
        labels, {"version": 1, "event": "clear", "session_id": sid}, env
    )
    assert result.returncode == 0, result.stderr
    after = labels.read()["panes"]["w1:p1"]
    assert after.get("display_agent") == (
        display if display == "custom display" else None
    )
    assert after["tokens"] == {"other": "keep"}


def test_native_clear_removes_board_name_and_badge_together(
    named_labels: Labels,
) -> None:
    labels = named_labels
    old, new = str(uuid4()), str(uuid4())
    env = codex_pane(labels, old)
    labels.set_registry({"o/r#42": labels.owner(identity=f"codex:{old}")})
    assert (
        labels.run(
            "bind",
            "--herdr-session",
            "default",
            "--pane",
            "w1:p1",
            "--terminal",
            "term-a",
            env=env,
        ).returncode
        == 0
    )
    assert labels.run("sync", env=env).returncode == 0
    state = labels.read()
    assert state["panes"]["w1:p1"]["display_agent"] == "Alice · 表示の要約"
    state["panes"]["w1:p1"]["tokens"].update(tl_inbox="1", tl_inbox_label="未読:1")
    labels.write(state)
    registry = labels.registry.read_bytes()
    result = terminal_clear(
        labels, {"version": 1, "event": "clear", "session_id": new}, env
    )
    assert result.returncode == 0, result.stderr
    pane = labels.read()["panes"]["w1:p1"]
    assert "display_agent" not in pane
    assert pane["tokens"] == {"other": "keep"}
    assert labels.registry.read_bytes() == registry
    assert labels.read()["panes"]["w1:p2"] == state["panes"]["w1:p2"]


@pytest.mark.parametrize("resume_mode", ["callback", "clear-only"])
def test_native_clear_holds_old_thread_until_multi_parent_resume(
    bells: Bells, resume_mode: str
) -> None:
    b, w = bells, bells.w
    env, _, calls = b.codex()
    w.migrate_sessions()
    w.share_session(8, 2)
    w.labels.save_session_summary(f"codex:{THREAD}", "二件を担当")
    pane = w.live_parent(2)
    env["HERDR_PANE_ID"] = pane
    assert w.labels.run("sync", env=env).returncode == 0
    assert w.labels.read()["panes"][pane]["tokens"]["tl_issue"] == "#2 #8"
    registry = w.labels.registry.read_bytes()

    clear = {"version": 1, "event": "clear", "session_id": str(uuid4())}
    result = terminal_clear(w.labels, clear, env)
    assert result.returncode == 0, result.stderr
    assert not w.labels.read()["panes"][pane]["tokens"]
    post = b.post(2)
    recipient = post["recipients"][0]
    assert (recipient["delivery_state"], recipient["delivery_reason"]) == (
        "held",
        "recipient_unavailable",
    )
    assert b.modules.receivers.bind_receiver(env)["status"] == "held"
    assert not calls.exists()

    if resume_mode == "clear-only":
        # Legacy TUI does not notify on resume. The recipient can still read
        # the held post from its session inbox without a native delivery.
        inbox = run_board(env, "inbox", "--unread")
        assert inbox.returncode == 0, inbox.stderr
        (unread,) = json.loads(inbox.stdout)["posts"]
        assert unread["id"] == post["id"]
        read = run_board(env, "read", post["id"])
        assert read.returncode == 0, read.stderr
        assert json.loads(read.stdout)["post"]["body"] == post["body"]
        private_output_absent(inbox.stdout + read.stdout, env)
        assert b.modules.receivers.bind_receiver(env)["status"] == "held"
        notify = importlib.import_module("ci_watch.notify")
        incident = {
            "id": "a" * 32,
            "candidates": [
                {"number": 100 + parent, "issues": [parent], "branch": ""}
                for parent in (2, 8)
            ],
            "occurrences": [
                {
                    "test_id": "tests/test_example.py::test_case",
                    "workflow": "ci.yml",
                    "sha": "b" * 40,
                    "run_id": 123,
                    "attempt": 1,
                }
            ],
            "recovery": None,
        }
        notice = {"id": "c" * 32, "send_key_version": 2}
        watch = b.home / "watch"
        watch.mkdir()
        with closing(notify.WatchStore(watch)) as store:
            for _ in range(2):
                notify.notify(env, store, "o/r", incident, notice)
                notice = store.get("notice", notice["id"])
                assert [
                    (item["parent"], item["state"], item["retryable"])
                    for item in notice["delivery"]["targets"]
                ] == [(2, "receiver_paused", True), (8, "receiver_paused", True)]
        assert b.modules.receivers.bind_receiver(env)["status"] == "held"
        assert not calls.exists()
        assert w.labels.registry.read_bytes() == registry
        return

    resume = {"version": 1, "event": "resume", "session_id": THREAD}
    tui_env = {
        key: value
        for key, value in env.items()
        if key not in {"CODEX_HOME", "CODEX_SQLITE_HOME"}
    }
    for _ in range(2):
        result = terminal_clear(w.labels, resume, tui_env)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["receiver"]["status"] == "bound"
        private_output_absent(result.stdout + result.stderr, env)
    (call,) = [json.loads(line) for line in calls.read_text().splitlines()]
    assert call["args"][4] == THREAD
    metadata = w.labels.read()["panes"][pane]
    assert metadata["tokens"]["tl_issue"] == "#2 #8"
    assert metadata["tokens"]["tl_inbox_label"] == "未読:1"
    assert w.labels.registry.read_bytes() == registry


def test_unpatched_codex_uses_normal_display_and_delivery(bells: Bells) -> None:
    b, w = bells, bells.w
    env, _, calls = b.codex()
    env.pop("CODEX_TUI_SESSION_CLEAR_COMMAND", None)
    w.migrate_sessions()
    w.share_session(8, 2)
    w.labels.save_session_summary(f"codex:{THREAD}", "公式版の二件")
    pane = w.live_parent(2)
    env["HERDR_PANE_ID"] = pane
    assert w.labels.run("sync", "--parent", "8", env=env).returncode == 0
    post = b.post(2)["recipients"][0]
    assert post["delivery_state"] == "notified"
    (call,) = [json.loads(line) for line in calls.read_text().splitlines()]
    assert call["args"][4] == THREAD
    metadata = w.labels.read()["panes"][pane]
    assert metadata["display_agent"] == f"{w.assignments[2].name} · 公式版の二件"
    assert metadata["tokens"]["tl_issue"] == "#2 #8"
    assert metadata["tokens"]["tl_inbox_label"] == "未読:1"


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {"version": True, "event": "clear", "session_id": str(uuid4())},
        {"version": 1, "event": "compact", "session_id": str(uuid4())},
        {"version": 1, "event": "clear", "session_id": "invented-id"},
    ],
)
def test_invalid_or_compact_payload_never_touches_herdr(
    labels: Labels, payload: Any
) -> None:
    before = labels.read()
    result = terminal_clear(labels, payload)
    assert result.returncode == 1
    assert labels.read() == before


def test_common_daemon_cannot_impersonate_the_terminal(labels: Labels) -> None:
    sid = str(uuid4())
    env = codex_pane(labels, sid)
    state = labels.read()
    # PID 1 cannot be the enclosing fake terminal agent. No ancestry proof exists.
    state["pid"] = 1
    labels.write(state)
    result = terminal_clear(
        labels, {"version": 1, "event": "clear", "session_id": sid}, env
    )
    assert result.returncode == 1
    assert any(
        reason in result.stderr
        for reason in ("not a descendant", "nested agent cannot report lifecycle")
    )
    assert not labels.mutations()
    assert not list(
        (labels.registry.parent.parent / "herdr-labels").glob("bindings/*.json")
    )


def test_outside_herdr_is_noop_and_failure_is_recorded(labels: Labels) -> None:
    sid = str(uuid4())
    env = codex_pane(labels, sid)
    before = labels.read()
    outside = {k: v for k, v in env.items() if not k.startswith("HERDR_")}
    payload = {"version": 1, "event": "clear", "session_id": sid}
    result = terminal_clear(labels, payload, outside)
    assert result.returncode == 0
    assert json.loads(result.stdout)["status"] == "not_configured"
    assert labels.read() == before

    state = labels.read()
    state["reject"] = True
    state["panes"]["w1:p1"]["tokens"]["tl_topic"] = "dsh起動方法"
    labels.write(state)
    failed = terminal_clear(labels, payload, env)
    assert failed.returncode == 1
    path = (
        Path(env["XDG_STATE_HOME"])
        / "tennis-lab-agents/herdr-labels/terminal-clear-error.json"
    )
    error = json.loads(path.read_text())
    assert "failed (exit 1)" in error["error"]
    assert sid not in path.read_text()
    assert os.stat(path).st_mode & 0o777 == 0o600
    assert labels.read()["panes"] == state["panes"]
