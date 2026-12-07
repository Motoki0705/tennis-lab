"""Web reads and human writes through temporary state and fake notifier routes."""

from __future__ import annotations

import hashlib
import importlib
import json
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.e2e.agents_ops.test_board import (
    NOW,
    prepare_roster,
    private_output_absent,
    run_board,
)
from tests.e2e.agents_ops.test_board import board as board
from tests.e2e.agents_ops.test_board_messages import World
from tests.e2e.agents_ops.test_board_messages import world as world
from tests.e2e.agents_ops.test_herdr_labels import labels as labels
from tests.e2e.agents_ops.test_parent_session import ParentEnv
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.support.time_limit import time_limit


@pytest.fixture
def web(world: World) -> SimpleNamespace:
    return SimpleNamespace(
        app=importlib.import_module("board.web"),
        data=importlib.import_module("board.web_data"),
    )


@pytest.fixture
def client(world: World, web: SimpleNamespace) -> Iterator[TestClient]:
    with TestClient(
        web.app.create_app(world.env(), notification_routes=world.routes),
        base_url="http://127.0.0.1",
    ) as client:
        yield client


# Execution test design: preserve the collector's states and independent Issue
# acceptance, fresh Herdr joins, explicit-only GitHub and public GET boundaries.
# Extend HTTP/cache/read-only cases to catch stopped assignments being read,
# old Herdr state after a poll, and duplicate collections. Keep render/error
# retention and polling checks on the real scripts with a virtual clock.
# Budget: <50 expansions/function, <5s/case; measure via --durations=0. No agents,
# GPU, live GitHub or extra browser dependencies are needed for these checks.
def prepare_execution_herdr(world: World) -> None:
    # Herdr reports a status for every agent; the shared fake panes predate it.
    # Parents 1-3 are already live (owner-confirmed) in the world fixture.
    runtime = world.labels.read()
    repo = importlib.import_module("runtime.context").repo_root()
    for pane, title in (("w1:p1", "調査メモ"), ("w1:p2", "CI確認")):
        runtime["panes"][pane].update(
            agent_status="idle", terminal_title_stripped=title, cwd=str(repo)
        )
    world.labels.write(runtime)


@pytest.fixture
def execution(world: World, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    api = importlib.import_module("board.execution_data")
    task_view = importlib.import_module("worker_status.task_view")
    now = "2026-10-30T12:00:00+00:00"
    prepare_execution_herdr(world)

    def text(value: str | None, status: str = "visible") -> dict[str, Any]:
        return {"status": status, "text": value, "truncated": False}

    def worker(number: int, status: str) -> dict[str, Any]:
        if status in {"not_started", "not_delegated"}:
            agent = "codex" if status == "not_started" else None
            return {
                "agent": agent,
                "source": "parent_registry.task" if agent else None,
                "model": {"value": None, "basis": "not_started"},
                "effort": {"value": None, "basis": "not_started"},
            }
        # One turn-ended child has only the run's selected values.
        basis = "selected" if number == 12 else "effective"
        return {
            "agent": "claude" if number == 13 else "codex",
            "source": "runner.result",
            "model": {"value": "gpt-6.1-sol", "basis": basis},
            "effort": {"value": "max", "basis": basis},
        }

    children = []
    for number, (status, label) in enumerate(
        (
            ("running", "実行中"),
            ("turn_completed", "ターン終了"),
            ("failed", "失敗"),
            ("stopped", "停止中"),
            ("dependency_wait", "依存待ち"),
            ("not_started", "委任予約済み・未起動"),
            ("not_delegated", "未委任"),
            ("unknown", "状態不明"),
        ),
        11,
    ):
        children.append(
            {
                "child": number,
                "status": status,
                "label": label,
                "delegation": "delegation-display",
                # The turn-ended child has no local task name until GitHub.
                "title": {**text(None, "unavailable"), "source": None}
                if number == 12
                else {**text(f"子{number}の作業"), "source": "parent_registry.task"},
                "worker": worker(number, status),
                "run": {"started_at": "2026-10-30T11:48:00+00:00"}
                if status == "running"
                else None,
                "observed_at": now,
                "last_activity_at": now,
                "activity_time_status": "observed",
                "updates_stalled": False if status == "running" else None,
                "evidence": [
                    {
                        "source": "runner.result",
                        "code": "identity_verified",
                        "fields": ["result", "runner.start_ticks"],
                    }
                ],
                "summary": {
                    "message": {
                        "kind": "action",
                        **text("<img src=x onerror=alert(1)> を文字として表示"),
                        "received_at": now,
                        "time_status": "observed",
                    },
                    "messages": [
                        {
                            "kind": "action",
                            **text("先に入力を確認します"),
                            "received_at": now,
                            "time_status": "observed",
                        },
                        {
                            "kind": "reasoning",
                            **text(None, "hidden"),
                            "received_at": None,
                            "time_status": "unavailable",
                        },
                        {
                            "kind": "action",
                            **text("<img src=x onerror=alert(1)> を文字として表示"),
                            "received_at": now,
                            "time_status": "observed",
                        },
                    ],
                    "action": {
                        **text("<img src=x onerror=alert(1)> を文字として表示"),
                        "received_at": now,
                        "hidden_after": 0,
                        "unavailable_after": 0,
                    },
                    "tools": [
                        {
                            "kind": "command_execution",
                            "command": text(None, "hidden"),
                            "received_at": now,
                            "time_status": "observed",
                        },
                        {
                            "kind": "mcp_tool_call",
                            "server": text("lookup"),
                            "tool": text("search"),
                            "received_at": None,
                            "time_status": "unavailable",
                        },
                        {
                            "kind": "file_change",
                            "change_count": 2,
                            "received_at": now,
                            "time_status": "observed",
                        },
                    ],
                    "tail_truncated": True,
                },
                "stop_record": {
                    "reason": text("依存PRを待っています。"),
                    "next_action": text("親が差分を確認する。"),
                }
                if status == "stopped"
                else {},
                "dependencies": [],
                "github": {"status": "not_requested"},
            }
        )
    snapshot = {
        "schema_version": 1,
        "observed_at": now,
        "stale_after_seconds": 300,
        "dispatcher": {"status": "unused", "label": "自律dispatcher未使用"},
        "github": {"status": "not_requested", "fetched_at": None},
        "parents": [
            {
                "repo": "o/r",
                "parent": 1,
                "assignment": "active",
                "generation": 1,
                "source": "parent_registry",
                "children": children,
            }
        ],
    }
    fake = SimpleNamespace(
        api=api, snapshot=snapshot, calls=[], fail=False, fetched_at=now, live_clock=False
    )

    def collect(**kwargs: Any) -> dict[str, Any]:
        fake.calls.append(kwargs)
        assert kwargs["state_dir"] == world.labels.registry.parent
        if fake.fail:
            raise ValueError("private runtime details")
        result: dict[str, Any] = deepcopy(fake.snapshot)
        if fake.live_clock:
            result["observed_at"] = datetime.now(UTC).isoformat()
        owners = kwargs["assignments"]
        result["parents"] = [
            row
            for row in result["parents"]
            if (owner := owners.get(f"{row['repo']}#{row['parent']}"))
            and (owner["generation"], owner["status"]) == (row["generation"], row["assignment"])
        ]
        if kwargs["github"]:
            result["github"] = {"status": "observed", "fetched_at": fake.fetched_at}
            for parent in result["parents"]:
                for child in parent["children"]:
                    # Completion is GitHub's: a merged PR (12) or a closed Issue (17).
                    closed = child["child"] == 17
                    child["github"] = {
                        "status": "observed",
                        "issue": {
                            "state": "closed" if closed else "open",
                            "state_reason": "completed" if closed else None,
                            "title": text(f"GitHub上の題名{child['child']}"),
                        },
                        "pull_requests": [
                            {
                                "number": 88,
                                "state": "closed" if child["child"] == 12 else "open",
                                "merged": child["child"] == 12,
                                "url": "https://github.com/o/r/pull/88",
                            }
                        ],
                        "launch": {
                            "action": "wait",
                            "state": "waiting",
                            "dependencies": [],
                            "reasons": [],
                        },
                        "stopped": child["status"] == "stopped",
                        "stop_record": child["stop_record"],
                    }
                    # The real collector's last step on every child.
                    task_view.prefer_local_title(child)
        return result

    monkeypatch.setattr(api, "collect_status", collect)
    return fake


def test_execution_explicit_refresh_cache_and_fresh_local_state(
    world: World, client: TestClient, execution: SimpleNamespace
) -> None:
    calls = len(world.labels.read()["calls"])
    initial = client.get("/api/execution").json()
    parent = initial["parents"][0]
    assert parent["roster"] == {
        "name": world.assignments[1].name,
        "identifier": None,
        "source": "board_names / parent_registry",
    }
    assert parent["herdr"]["session"]["state"] == "idle"
    assert initial["herdr"]["status"] == "observed"
    assert parent["children"][1]["status"] == "turn_completed"
    assert parent["children"][1]["github"] == {"status": "not_requested"}
    assert parent["children"][1]["title"]["status"] == "unavailable"
    assert len(world.labels.read()["calls"]) > calls
    refreshed = client.get("/api/execution?refresh=true").json()
    child = refreshed["parents"][0]["children"][1]
    assert child["status"] == "turn_completed"
    assert child["github"]["issue"]["state"] == "open"
    assert child["github"]["fetched_at"] == refreshed["github"]["fetched_at"]
    assert child["title"]["text"] == "GitHub上の題名12"
    assert child["title"]["source"] == "github.issue"
    assert refreshed["herdr"]["status"] == "observed"
    assert refreshed["parents"][0]["herdr"]["status"] == "matched"
    assert [row["title"] for row in refreshed["sessions"]] == ["調査メモ", "CI確認"]
    assert len(world.labels.read()["calls"]) > calls
    calls = len(world.labels.read()["calls"])
    world.live_parent(1, status="blocked")
    execution.snapshot["parents"][0]["children"][1].update(
        status="running", label="実行中"
    )
    cached = client.get("/api/execution").json()
    children = cached["parents"][0]["children"]
    assert children[1]["status"] == "running"
    assert children[1]["github"] == child["github"]
    # Local polls keep the GitHub name only while no local name is recorded.
    assert children[1]["title"] == child["title"]
    assert children[0]["title"]["source"] == "parent_registry.task"
    assert cached["github"] == refreshed["github"]
    assert cached["herdr"]["observed_at"] > refreshed["herdr"]["observed_at"]
    assert cached["parents"][0]["herdr"]["session"]["state"] == "blocked"
    assert cached["sessions"] == refreshed["sessions"]
    assert len(world.labels.read()["calls"]) > calls
    assert [call["github"] for call in execution.calls] == [False, True, False]


# Hold an external read on an Event. GitHub I/O leaves room for fresh local
# polls, while an in-flight Herdr read makes local and duplicate requests busy.
@pytest.mark.parametrize("phase", ["github", "herdr"])
def test_execution_local_reads_and_duplicate_refresh_do_not_wait_for_external_io(
    world: World,
    client: TestClient,
    execution: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    previous = client.get("/api/execution?refresh=true").json()
    entered, release = Event(), Event()
    unavailable = Event()
    original_collect = execution.api.collect_status
    original_sessions = execution.api.runtime.sessions

    def pause() -> None:
        entered.set()
        assert release.wait(5), "test did not release the external observation"

    def collect(**kwargs: Any) -> dict[str, Any]:
        if phase == "github" and kwargs["github"]:
            pause()
        result: dict[str, Any] = original_collect(**kwargs)
        return result

    def sessions(*args: Any) -> dict[str, Any]:
        if unavailable.is_set():
            raise execution.api.BoardError("injected Herdr failure")
        if phase == "herdr":
            pause()
        result: dict[str, Any] = original_sessions(*args)
        return result

    monkeypatch.setattr(execution.api, "collect_status", collect)
    monkeypatch.setattr(execution.api.runtime, "sessions", sessions)
    execution.snapshot["parents"][0]["children"][0]["label"] = "新しいローカル観測"
    execution.fetched_at = "2026-10-30T12:01:00+00:00"
    before = world.labels.registry.read_bytes(), world.store.path.read_bytes()
    with ThreadPoolExecutor(max_workers=3) as pool:
        refreshing = pool.submit(client.get, "/api/execution?refresh=true")
        try:
            assert entered.wait(2)
            local = pool.submit(client.get, "/api/execution").result(timeout=2)
            data = local.json()
            if phase == "github":
                assert local.status_code == 200
                assert data["parents"][0]["children"][0]["label"] == "新しいローカル観測"
                assert data["github"] == previous["github"]
            else:
                assert local.status_code == 202
                assert set(data) == {"github_refresh"}
            assert data["github_refresh"]["status"] == "running"
            unavailable.set()
            duplicate = pool.submit(client.get, "/api/execution?refresh=true").result(timeout=2)
            assert duplicate.status_code == 202
            assert duplicate.json() == {"github_refresh": data["github_refresh"]}
            if phase == "github":
                outage = pool.submit(client.get, "/api/execution").result(timeout=2)
                assert outage.status_code == 503
            assert not refreshing.done()
        finally:
            unavailable.clear()
            release.set()
        completed = refreshing.result(timeout=2)
    assert completed.status_code == 200
    finished = client.get("/api/execution").json()
    assert finished["github"]["fetched_at"] == execution.fetched_at
    assert finished["github_refresh"]["status"] == "idle"
    assert finished["github_refresh"]["result"] == "succeeded"
    assert finished["github_refresh"]["revision"] > data["github_refresh"]["revision"]
    assert sum(call["github"] for call in execution.calls) == 2
    assert (world.labels.registry.read_bytes(), world.store.path.read_bytes()) == before


def test_execution_duplicate_local_request_never_starts_a_second_collection(
    client: TestClient, execution: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = Event(), Event()
    original = execution.api.collect_status
    local_calls = []

    def collect(**kwargs: Any) -> dict[str, Any]:
        local_calls.append(kwargs["github"])
        if len(local_calls) == 1:
            entered.set()
            assert release.wait(5), "test did not release the local observation"
        result: dict[str, Any] = original(**kwargs)
        return result

    monkeypatch.setattr(execution.api, "collect_status", collect)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(client.get, "/api/execution")
        try:
            assert entered.wait(2)
            duplicate = pool.submit(client.get, "/api/execution").result(timeout=2)
            assert duplicate.status_code == 202
            assert set(duplicate.json()) == {"github_refresh"}
            busy_refresh = pool.submit(client.get, "/api/execution?refresh=true").result(timeout=2)
            assert busy_refresh.status_code == 503
            assert local_calls == [False]
            assert not first.done()
        finally:
            release.set()
        original_data = first.result(timeout=2).raise_for_status().json()
    execution.snapshot["parents"][0]["children"][0]["label"] = "次の観測"
    result = client.get("/api/execution").raise_for_status().json()
    assert local_calls == [False, False]
    assert result["parents"][0]["children"][0]["label"] == "次の観測"
    assert result["herdr"]["observed_at"] > original_data["herdr"]["observed_at"]


def test_execution_failures_keep_last_cache_and_never_expose_errors(
    client: TestClient,
    execution: SimpleNamespace,
    web: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous = client.get("/api/execution?refresh=true").json()
    execution.fail = True
    for url in ("/api/execution", "/api/execution?refresh=true"):
        failed = client.get(url)
        assert failed.status_code == 503
        assert "private runtime details" not in failed.text
    execution.fail = False

    def no_herdr(*args: Any) -> None:
        raise web.app.BoardError("private herdr details")

    calls = len(execution.calls)
    with monkeypatch.context() as patch:
        patch.setattr(execution.api.runtime, "sessions", no_herdr)
        for url in ("/api/execution?refresh=true", "/api/execution"):
            failed = client.get(url)
            assert failed.status_code == 503
            assert "private herdr details" not in failed.text
        assert len(execution.calls) == calls
    cached = client.get("/api/execution").json()
    state = cached.pop("github_refresh")
    assert state["status"] == "idle" and state["result"] == "failed"
    assert state["revision"] > previous.pop("github_refresh")["revision"]
    assert cached.pop("herdr")["observed_at"] > previous.pop("herdr")["observed_at"]
    assert cached == previous
    recovered = client.get("/api/execution?refresh=true")
    assert recovered.status_code == 200
    assert recovered.json()["github_refresh"]["result"] == "succeeded"


def test_execution_cached_github_children_and_handoff_do_not_reuse_old_identity(
    world: World, client: TestClient, execution: SimpleNamespace
) -> None:
    parent = execution.snapshot["parents"][0]
    parent["children"][-1]["delegation"] = None
    pane = world.live_parent(1, status="working")
    runtime = world.labels.read()
    runtime["panes"][pane]["cwd"] = runtime["panes"]["w1:p1"]["cwd"]
    world.labels.write(runtime)
    observed = client.get("/api/execution?refresh=true").json()
    matched = observed["parents"][0]["herdr"]
    assert (matched["status"], matched["method"]) == ("matched", "owner")
    assert matched["session"]["state"] == "working"
    assert matched["session"]["key"] not in {row["key"] for row in observed["sessions"]}
    removed = parent["children"].pop()
    retained = client.get("/api/execution").json()["parents"][0]["children"][-1]
    assert retained["child"] == removed["child"]
    assert retained["cached_local_observation"] is True
    assert retained["observed_at"] == removed["observed_at"]
    # Removing a real local delegation must not leave a cached running worker.
    running = parent["children"].pop(0)
    children = client.get("/api/execution").json()["parents"][0]["children"]
    assert running["child"] not in {row["child"] for row in children}
    parent["children"][0]["delegation"] = "new-delegation"
    assert client.get("/api/execution").json()["parents"][0]["children"][0][
        "github"
    ] == {"status": "not_requested"}
    world.change(1, generation=2, session="claude:board-owner-replacement")
    parent["generation"] = 2
    current = client.get("/api/execution").json()
    assert current["parents"] == []
    transferred = next(
        row for row in current["sessions"] if row["key"] == matched["session"]["key"]
    )
    assert {key: transferred[key] for key in matched["session"]} == matched["session"]
    world.live_parent(1, status="blocked")
    fresh = client.get("/api/execution").json()["parents"][0]
    assert fresh["herdr"]["session"]["state"] == "blocked"
    assert len(fresh["children"]) == len(parent["children"])
    assert all(child["github"]["status"] == "not_requested" for child in fresh["children"])


# Herdr join contract: a parent is shown only through its
# confirmed owner record or Herdr's own session reference naming exactly one
# terminal. The same reference in two terminals or disagreeing sources stays
# unmatched. Terminals with a known assignment never become unregistered
# sessions. A title naming the parent never joins.
@pytest.mark.parametrize(
    ("case", "method"),
    [
        ("owner", "owner"),
        ("owner_native", "owner_native"),
        ("native_twice", None),
        ("disagree", None),
    ],
)
def test_execution_herdr_joins_parents_only_by_unique_identity(
    world: World,
    client: TestClient,
    execution: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    method: str | None,
) -> None:
    identity = json.loads(world.labels.registry.read_text())["parents"]["o/r#1"][
        "session"
    ]
    engine, _, session = identity.partition(":")
    looked_up = []

    def transcript(engine: str, session_id: str, env: Any) -> None:
        looked_up.append(session_id)

    monkeypatch.setattr(execution.api.runtime, "_transcript_path", transcript)
    native = {"kind": "id", "agent": engine, "value": session}
    pane = world.live_parent(1, status="working")
    runtime = world.labels.read()
    repo = runtime["panes"]["w1:p1"]["cwd"]
    runtime["panes"][pane]["cwd"] = repo
    if case == "native_twice":
        # The confirmed terminal is gone; only Herdr's references remain.
        del runtime["panes"][pane]
    runtime["panes"]["w1:p1"]["terminal_title_stripped"] = (
        f"{world.assignments[1].name} · #1 · 親"
    )
    if case == "owner_native":
        runtime["panes"][pane]["agent_session"] = native
    if case in {"native_twice", "disagree"}:
        runtime["panes"]["w1:p1"]["agent_session"] = native
    if case == "native_twice":
        runtime["panes"]["w1:p3"] = {
            "pane_id": "w1:p3",
            "terminal_id": "term-c",
            "agent": engine,
            "agent_status": "blocked",
            "agent_session": native,
            "cwd": repo,
        }
    world.labels.write(runtime)
    before = (
        world.labels.registry.read_bytes(),
        world.store.path.read_bytes(),
        world.labels.read()["panes"],
    )
    response = client.get("/api/execution")
    assert response.status_code == 200
    data = response.json()
    assert data["herdr"]["status"] == "observed"
    sessions = {row["title"]: row["key"] for row in data["sessions"]}
    titled = f"{world.assignments[1].name} · #1 · 親"
    if method is not None:
        joined = data["parents"][0]["herdr"]
        assert (joined["status"], joined["method"]) == ("matched", method)
        assert joined["session"]["state"] == "working"
        assert joined["session"]["key"] not in sessions.values()
        # This pane resembles the parent by title alone.
        assert set(sessions) == {titled, "CI確認"}
        assert session in looked_up
    else:
        assert data["parents"] == []
        assert session not in looked_up
        assert set(sessions) == {"CI確認"}
    for private in (session, "board-terminal-1", "term-a", "term-c", "w1:"):
        assert private not in response.text
    private_output_absent(response.text, world.labels.env)
    calls = world.labels.read()["calls"]
    assert {tuple(call) for call in calls} <= {
        ("session", "list", "--json"),
        ("--session", "default", "agent", "list"),
    }
    assert (
        world.labels.registry.read_bytes(),
        world.store.path.read_bytes(),
        world.labels.read()["panes"],
    ) == before
    local = client.get("/api/execution").json()
    assert local["herdr"]["observed_at"] > data["herdr"]["observed_at"]
    assert local["parents"] == data["parents"]
    assert len(world.labels.read()["calls"]) > len(calls)


def test_v8_web_joins_two_parents_to_one_session_and_completes_its_questions(
    world: World, client: TestClient, execution: SimpleNamespace
) -> None:
    w = world
    w.migrate_sessions()
    w.share_session(7, 1)
    execution.snapshot["parents"].append(
        {
            **execution.snapshot["parents"][0],
            "parent": 7,
            "generation": 2,
            "children": [],
        }
    )
    prompt = {
        "operation": "受入条件を確認する",
        "options": "A 現状維持（推奨）",
        "while_waiting": "合意済みの検証を進める",
    }
    messages = w.board.messages
    requested = messages.ask_human(
        w.env(7), subject="対象あり", question_parent=7, **prompt
    )["post"]
    optional = messages.ask_human(w.env(1), subject="対象なし", **prompt)["post"]
    response = client.get("/api/changes?refresh_roster=true&include_questions=true")
    assert response.status_code == 200, response.text
    data = response.json()
    name = w.assignments[1].name
    assert [row["name"] for row in data["agents"]].count(name) == 1
    (entry,) = [row for row in data["agents"] if row["name"] == name]
    assert [row["parent"] for row in entry["parents"]] == [1, 7]
    assert [(q["sender"], q["question_subject"]) for q in data["questions"]] == [
        ({"name": name}, {"repo": "o/r", "parent": 7}),
        ({"name": name}, None),
    ]
    run_board_rendering(
        w,
        {
            **data,
            "sessionRoster": {"name": name, "parent": 7, "question": requested["id"]},
        },
    )

    panel = client.get("/api/execution")
    assert panel.status_code == 200, panel.text
    first, second = panel.json()["parents"]
    assert (first["parent"], second["parent"]) == (1, 7)
    assert first["herdr"]["status"] == second["herdr"]["status"] == "matched"
    assert first["herdr"]["session"]["key"] == second["herdr"]["session"]["key"]
    assert first["roster"]["name"] == second["roster"]["name"] == name

    answer = client.post(
        f"/api/posts/{requested['id']}/replies",
        headers=write_headers(client),
        json={"body": "Aで進めてください。"},
    )
    assert answer.status_code == 200, answer.text
    saved = answer.json()["post"]
    assert saved["resolves"] == requested["id"]
    assert saved["recipients"][0]["assignment_id"] == w.assignments[1].id
    assert saved["recipients"][0]["parent"] is None
    assert messages.inbox(w.env(7), unread=True)["posts"][0]["id"] == saved["id"]
    path = w.labels.root / "conversation-answer.txt"
    path.write_text("会話で確認しました。", encoding="utf-8")
    resolved = run_board(
        w.env(7),
        "resolve",
        "--post",
        optional["id"],
        "--source",
        "会話",
        "--body-file",
        str(path),
    )
    assert resolved.returncode == 0, resolved.stderr
    assert json.loads(resolved.stdout)["post"]["resolves"] == optional["id"]
    assert client.get("/api/changes?include_questions=true").json()["questions"] == []

    with w.store.read() as connection:
        private = connection.execute(
            "SELECT session_key FROM name_assignments WHERE id=?",
            (w.assignments[1].id,),
        ).fetchone()[0]
    for output in (response.text, panel.text, answer.text, resolved.stdout):
        private_output_absent(output, w.env())
        assert private not in output and "session_key" not in output
    for parent_arg in [(), ("--parent", "7")]:
        denied = run_board(
            w.env(),
            "question",
            *parent_arg,
            "--subject",
            private,
            "--operation",
            prompt["operation"],
            "--options",
            prompt["options"],
            "--while-waiting",
            prompt["while_waiting"],
        )
        assert denied.returncode == 2 and "private session" in denied.stderr
        assert not denied.stdout and private not in denied.stderr


def test_execution_session_summaries_follow_current_herdr_identity(
    world: World,
    web: SimpleNamespace,
    execution: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = execution.api.runtime
    state = world.labels.read()
    state["panes"]["w1:p1"].update(
        agent="codex",
        agent_session={"kind": "id", "value": "native-codex-test"},
    )
    state["panes"]["w1:p2"].update(agent="agy", agent_status="done")
    state["panes"]["w1:board-1"].update(
        terminal_title_stripped="担当セッション", cwd=state["panes"]["w1:p1"]["cwd"]
    )
    state["pane_pids"] = {"w1:board-1": 100, "w1:p2": 200}
    world.labels.write(state)
    scope = runtime.owner_token("/fake/herdr.sock")
    proc = tmp_path / "proc"
    coordination = importlib.import_module("herdr_labels.coordination")
    monkeypatch.setattr(
        coordination, "Path", lambda name: proc if name == "/proc" else Path(name)
    )
    saved = proc / "100"
    saved.mkdir(parents=True)
    # A saved Claude root still owns the foreground process named by the record.
    (saved / "stat").write_text("100 (claude) S 1 100 100 42 100 " + "0 " * 13 + "10")
    labels_dir = world.labels.registry.parent.parent / "herdr-labels"
    owner_pane = coordination.pane_record(labels_dir, scope, "board-terminal-1")
    owner_pane.parent.mkdir(exist_ok=True)
    owner_record = {
        "version": 1,
        "owner": runtime.owner_token("claude:board-owner-1"),
        "state": "active",
        "processes": [{"pid": 100, "start": "10"}],
    }
    # This agy terminal has neither a registry owner nor a native conversation ID.
    agy_tui = proc / "200"
    agy_tui.mkdir()
    (agy_tui / "stat").write_text("200 (agy) S 1 200 200 43 200 " + "0 " * 13 + "20")

    def conversation(tui: Any) -> str:
        assert (tui.pid, tui.start_ticks) == (200, "20")
        return "native-agy-test"

    monkeypatch.setattr(runtime.AgyTui, "conversation", conversation)

    # Use the real v2 owner index and its matching split records.
    registry = importlib.import_module("parent.state").Store(
        world.labels.registry.parent
    )
    with registry.locked():
        registry.migrate()

    env = {
        **world.env(),
        "HOME": str(tmp_path / "home"),
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude"),
        "CODEX_HOME": str(tmp_path / "codex"),
        "TEST_HIDDEN_VALUE": "private-execution-secret",
    }
    claude = Path(env["CLAUDE_CONFIG_DIR"]) / "projects/work/board-owner-1.jsonl"
    codex = (
        Path(env["CODEX_HOME"]) / "sessions/2026/11/22/rollout-native-codex-test.jsonl"
    )
    agy = (
        Path(env["HOME"])
        / ".gemini/antigravity-cli/brain/native-agy-test/.system_generated/logs/transcript.jsonl"
    )

    def append(path: Path, *events: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            for event in events:
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")

    parent_action = (
        "```text\n先にあるコード例\n```\n\n"
        "対象の[記録](https://example.test/check(2))を**確認**しました。\n\n追記"
    )
    split_pane = "端末 w1:`p1` を確認します"
    append(
        claude,
        {
            "type": "assistant",
            "timestamp": "2026-11-22T20:00:00+09:00",
            "message": {
                "content": [
                    {"type": "thinking", "thinking": "依存の状態を確認する"},
                    {"type": "text", "text": "途中報告 " * 70 + "w1:p1"},
                    {"type": "text", "text": parent_action},
                ]
            },
        },
        {
            "type": "assistant",
            "timestamp": "2026-11-22T20:01:00+09:00",
            "message": {"content": [{"type": "text", "text": split_pane}]},
        },
    )
    append(
        codex,
        {
            "type": "response_item",
            "payload": {
                "type": "reasoning",
                "id": "reason-1",
                "summary": [{"type": "summary_text", "text": "結果の要約"}],
                "content": "raw reasoning",
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "id": "msg-1",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "次に確認します"}],
            },
        },
        {
            "type": "event_msg",
            "payload": {
                "type": "item_completed",
                "item": {
                    "id": "msg-1",
                    "type": "AgentMessage",
                    "content": [{"type": "Text", "text": "重複のイベント"}],
                },
            },
        },
        {
            "type": "event_msg",
            "payload": {
                "type": "item_completed",
                "item": {
                    "id": "msg-2",
                    "type": "agent_message",
                    "text": "private-execution-secret",
                },
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "output_text", "text": "user transcript"}],
            },
        },
    )
    append(
        agy,
        {
            "type": "PLANNER_RESPONSE",
            "thinking": "要件を整理する",
            "content": "検証を始めます",
        },
        {
            "type": "CORTEX_STEP_TYPE_PLANNER_RESPONSE",
            "plannerResponse": {
                "thinking": "テストを比べる",
                "response": "記録を確認しました",
            },
        },
    )
    with TestClient(web.app.create_app(env), base_url="http://localhost") as client:
        owner_pane.write_text(json.dumps(owner_record))
        before = len(world.labels.read()["calls"])
        response = client.get("/api/execution").raise_for_status()
        observed = response.json()
        calls = world.labels.read()["calls"][before:]
        assert calls == [
            ["session", "list", "--json"],
            ["--session", "default", "agent", "list"],
            ["--session", "default", "pane", "process-info", "--pane", "w1:board-1"],
            ["--session", "default", "pane", "process-info", "--pane", "w1:p2"],
        ]
        assert observed["parents"][0]["herdr"]["status"] == "matched"
        parent_summary = observed["parents"][0]["summary"]
        messages = parent_summary["messages"]
        assert [step["text"] for step in messages] == [
            "依存の状態を確認する",
            None,
            parent_action,
            split_pane,
        ]
        assert [step["kind"] for step in messages] == ["reasoning", "action", "action", "action"]
        assert messages[1]["status"] == "hidden"
        assert messages[-1]["status"] == "visible"
        assert messages[0]["received_at"] == "2026-11-22T11:00:00+00:00"
        assert parent_summary["action"] == {
            "status": "visible",
            "text": "対象の記録を確認しました。",
            "truncated": False,
            "received_at": "2026-11-22T11:00:00+00:00",
            "hidden_after": 1,
            "unavailable_after": 0,
        }
        by_title = {row["title"]: row for row in observed["sessions"] if row["title"]}
        codex_steps = by_title["調査メモ"]["summary"]["messages"]
        assert [step["text"] for step in codex_steps] == [
            "結果の要約",
            "次に確認します",
            None,
        ]
        assert [step["kind"] for step in codex_steps] == ["reasoning", "action", "action"]
        assert codex_steps[-1]["status"] == "hidden"
        assert codex_steps[0]["time_status"] == "unavailable"
        assert by_title["調査メモ"]["summary"]["action"]["text"] == "次に確認します"
        assert by_title["調査メモ"]["summary"]["action"]["hidden_after"] == 1
        assert [
            (step["kind"], step["text"])
            for step in by_title["CI確認"]["summary"]["messages"]
        ] == [
            ("reasoning", "要件を整理する"),
            ("action", "検証を始めます"),
            ("reasoning", "テストを比べる"),
            ("action", "記録を確認しました"),
        ]
        for value in (
            "w1:p1",
            "native-agy-test",
            "native-codex-test",
            "private-execution-secret",
            "user transcript",
            "raw reasoning",
        ):
            assert value not in response.text

        append(agy, {"type": "PLANNER_RESPONSE", "content": "新しい途中報告"})
        polled = client.get("/api/execution").raise_for_status().json()
        assert polled["herdr"]["observed_at"] > observed["herdr"]["observed_at"]
        updated = next(
            row for row in polled["sessions"] if row["key"] == by_title["CI確認"]["key"]
        )
        assert updated["summary"]["messages"][-1]["text"] == "新しい途中報告"

        with registry.locked():
            registry.parents["o/r#1"].update(generation=2, session="claude:replacement-owner")
            registry.save()
        execution.snapshot["parents"][0]["generation"] = 2
        handoff = client.get("/api/execution").raise_for_status().json()
        assert handoff["parents"] == []
        old_session = next(
            row for row in handoff["sessions"] if row["title"] == "担当セッション"
        )
        assert old_session["summary"]["messages"] == []
        assert len(world.labels.read()["calls"]) > before + len(calls)

        # Saved PIDs are still present in both panes, with a second foreground
        # process of the same engine. The first process cannot identify either session.
        with registry.locked():
            registry.parents["o/r#1"].update(generation=3, session="claude:board-owner-1")
            registry.save()
        execution.snapshot["parents"][0]["generation"] = 3
        state = world.labels.read()
        state["panes"]["w1:p2"]["agent_session"] = {
            "kind": "id",
            "value": "native-agy-test",
        }
        state["responses"] = {
            "pane process-info": {
                "process_info": {
                    "foreground_processes": [
                        {"pid": pid, "name": engine}
                        for engine in ("claude", "agy")
                        for pid in (100, 200)
                    ],
                }
            }
        }
        world.labels.write(state)
        refreshed = client.get("/api/execution?refresh=true").raise_for_status().json()
        assert refreshed["parents"] == []
        by_title = {row["title"]: row for row in refreshed["sessions"] if row["title"]}
        assert by_title["担当セッション"]["summary"]["messages"] == []
        assert by_title["CI確認"]["summary"]["messages"] == []


@pytest.mark.parametrize(
    "private",
    [
        "/private/run-directory",
        "session_id=private",
        "01234567-89ab-cdef-0123-456789abcdef",
        "w1:p1",
    ],
)
def test_execution_revalidates_public_response_and_keeps_safe_cache(
    client: TestClient, execution: SimpleNamespace, private: str
) -> None:
    previous = client.get("/api/execution?refresh=true").json()
    message = execution.snapshot["parents"][0]["children"][0]["summary"]["message"]
    saved = message["text"]
    message["text"] = private
    for url in ("/api/execution", "/api/execution?refresh=true"):
        response = client.get(url)
        assert response.status_code == 503
        assert private not in response.text
    message["text"] = saved
    cached = client.get("/api/execution").json()
    assert cached.pop("github_refresh")["result"] == "failed"
    previous.pop("github_refresh")
    assert cached.pop("herdr")["observed_at"] > previous.pop("herdr")["observed_at"]
    assert cached == previous


def test_execution_scripts_render_and_poll_only_the_visible_tab(
    world: World, client: TestClient, execution: SimpleNamespace
) -> None:
    runtime = world.labels.read()
    runtime["panes"]["w1:board-1"]["terminal_title_stripped"] = "子の進行管理"
    runtime["panes"]["w1:board-2"]["agent_status"] = "working"
    runtime["panes"]["w1:board-3"]["agent_status"] = "blocked"
    runtime["panes"]["w1:p2"]["agent_status"] = "working"
    runtime["panes"]["w1:p1"]["agent_status"] = "done"
    world.labels.write(runtime)
    parent = execution.snapshot["parents"][0]
    execution.snapshot["parents"].extend(
        [
            {**parent, "parent": 2, "children": []},
            {**parent, "parent": 3, "children": []},
            {**parent, "parent": 5, "assignment": "handoff_pending", "children": []},
        ]
    )
    parent["children"].append({**deepcopy(parent["children"][6]), "child": 19})
    parent["children"].append(
        {**deepcopy(parent["children"][0]), "child": 20, "updates_stalled": True}
    )
    local = client.get("/api/execution").raise_for_status().json()
    assert [row["parent"] for row in local["parents"]] == [1, 2, 3]
    refreshed = client.get("/api/execution?refresh=true").json()
    world.post()
    post = client.get("/api/changes").raise_for_status().json()["posts"][0]
    result = subprocess.run(
        [
            "node",
            str(Path(__file__).with_name("board_execution.cjs")),
            str(Path(__file__).resolve().parents[3] / ".agents/ops/board/static"),
        ],
        input=json.dumps(
            {
                "local": local,
                "refreshed": refreshed,
                "post": post,
            }
        ),
        env=world.env(),
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# Exercise the Web projection at the producer/collector boundary. Register a
# matching run through the actual producer, then model one missing/mismatched
# contract field or a new reservation retaining the old run. Four expansions;
# the collector's field-by-field validation remains in its own tests.
@pytest.mark.parametrize(
    ("case", "expected_status", "expected_code"),
    [
        ("matching", "turn_completed", "contract_verified"),
        ("missing", "unknown", "contract_missing"),
        ("mismatch", "unknown", "contract_mismatch"),
        ("redelegated", "not_started", "reserved"),
    ],
)
def test_execution_reads_real_collector_records_without_changing_any_file(
    world: World,
    web: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    expected_status: str,
    expected_code: str,
) -> None:
    state = world.labels.registry.parent
    run = state / "private-worker-run"
    run.mkdir()
    worktree = state.parent / "private-worker-worktree"
    worktree.mkdir()
    delegation = "a" * 32
    branch = "codex/board-contract-fixture"
    runtime: dict[str, Any] = {
        "schema_version": 1,
        "run_id": "private-run-token",
        "run_dir": str(run),
        "session_root": str(run),
        "result": "completed",
        "turn_end_reason": "completed",
        "runner": None,
        "process": None,
        "started_at": 1793360000,
        "finished_at": 1793360200,
        "contract": {
            "task_id": delegation,
            "cwd": str(worktree),
            "branch": branch,
            "mode": "write",
            "settings": {
                "agent": "codex",
                "role": "implementation",
                "profile": None,
                "overrides": {},
                "selected": {"model": "gpt-6.1-sol", "effort": "max"},
            },
        },
        "runtime": {
            "session_id": "private-child-session",
            "turn_id": "private-turn",
            # Effective values are the CLI's report; private sources stay local.
            "effective": {
                "model": {
                    "status": "observed",
                    "value": "gpt-6.1-sol-latest",
                    "source": "/private/transcript.jsonl",
                },
                "effort": {"status": "unavailable", "value": None, "source": None},
            },
        },
    }
    (run / "result.json").write_text(json.dumps(runtime))
    (run / "session.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "session_id": "private-child-session",
                "last_turn_id": "private-turn",
                "latest_run": str(run),
            }
        )
    )
    late_pane = "記録を確認中 " * 60 + "w1:p1"
    child_action = "~~~text\n先にあるコード例\n~~~~\n\n[収集](https://example.test/observe)を再確認します。"
    split_session = "作業中 private-child-`session` の履歴を確認します"
    entries = (
        [
            ("agent_message", child_action),
            ("reasoning", "今後の調査方針を整理する"),
            ("agent_message", split_session),
            ("agent_message", late_pane),
        ]
        if case == "matching"
        else [("agent_message", "/private/hidden-output")]
    )
    raw = bytearray()
    receipts = []
    for index, (kind, text) in enumerate(entries):
        line = json.dumps(
            {
                "type": "item.completed",
                "item": {"id": f"message-{index}", "type": kind, "text": text},
            }
        ).encode()
        start = len(raw)
        raw.extend(line + b"\n")
        receipts.append(
            {
                "schema_version": 1,
                "event_start": start,
                "event_end": len(raw),
                "sha256": hashlib.sha256(line).hexdigest(),
                "received_at": (NOW + timedelta(seconds=index)).isoformat(),
            }
        )
    (run / "events.jsonl").write_bytes(raw)
    (run / "event-receipts.jsonl").write_text(
        "".join(json.dumps(receipt) + "\n" for receipt in receipts)
    )
    parents = json.loads(world.labels.registry.read_text())["parents"]
    parents["o/r#1"]["tasks"]["11"] = {
        "agent": "codex",
        "delegated": True,
        "delegation_id": delegation,
        "worktree": str(worktree),
        "branch": branch,
        "worker_runs": [],
    }
    world.labels.set_registry(parents)

    class FixtureGitHub:
        repo = "o/r"

        def authenticated_login(self) -> str:
            return self.get("user")["login"]

        def get(self, endpoint: str) -> dict[str, str]:
            assert endpoint == "user"  # Session construction only; no network.
            return {"login": "fixture-user"}

    parent_state = importlib.import_module("parent.state")
    parent_session = importlib.import_module("parent.session")
    manual = importlib.import_module("parent.manual_workers")
    with parent_state.Store(state).locked() as registry:
        session = parent_session.ParentSession(
            FixtureGitHub(), registry, 1, parents["o/r#1"]["session"]
        )
        manual.record_worker_run(session, 11, run)
        [record] = registry.parents["o/r#1"]["tasks"]["11"]["worker_runs"]
        assert set(record) == {
            "delegation_id",
            "run_dir",
            "kind",
            "recorded_at",
            "model",
            "model_reason",
        }
    if case == "missing":
        runtime["contract"].pop("branch")
    elif case == "mismatch":
        runtime["contract"]["branch"] = "codex/another-delegation"
    elif case == "redelegated":
        # delegate preserves prior worker_runs when reserving a new delegation.
        with parent_state.Store(state).locked() as registry:
            registry.parents["o/r#1"]["tasks"]["11"]["delegation_id"] = "b" * 32
            registry.save()
    (run / "result.json").write_text(json.dumps(runtime))
    paths = [world.labels.registry, world.store.path, *run.iterdir()]
    wal = Path(str(world.store.path) + "-wal")
    if wal.exists():
        paths.append(wal)
    before = {
        path: (path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_mode)
        for path in paths
    }

    def no_write(*args: Any, **kwargs: Any) -> None:
        pytest.fail("execution attempted a board transaction")

    monkeypatch.setattr(world.board.storage.Store, "transaction", no_write)
    prepare_execution_herdr(world)
    if case == "matching":
        # Keep the real collector and runner log, with an empty fake GitHub family.
        collector = importlib.import_module("worker_status.collector")
        monkeypatch.setattr(collector, "parent_snapshot", lambda *args: {})
    with TestClient(
        web.app.create_app(world.env()), base_url="http://localhost"
    ) as client:
        response = client.get("/api/execution")
        assert response.status_code == 200
        child = response.json()["parents"][0]["children"][0]
        assert child["status"] == expected_status
        assert expected_code in {row["code"] for row in child["evidence"]}
        if case == "matching":
            assert child["worker"] == {
                "agent": "codex",
                "source": "runner.result",
                "model": {"value": "gpt-6.1-sol-latest", "basis": "effective"},
                "effort": {"value": "max", "basis": "selected"},
            }
            assert child["run"]["kind"] == "registered"
            assert child["summary"]["message"]["status"] == "hidden"
            response = client.get("/api/execution?refresh=true").raise_for_status()
            assert "w1:p1" not in response.text
            summary = response.json()["parents"][0]["children"][0]["summary"]
            assert [entry["status"] for entry in summary["messages"]] == [
                "visible", "visible", "visible", "hidden",
            ]
            assert [entry["kind"] for entry in summary["messages"]] == [
                "action", "reasoning", "action", "action",
            ]
            assert [entry["text"] for entry in summary["messages"]][:3] == [
                child_action, "今後の調査方針を整理する", split_session,
            ]
            assert summary["action"] == {
                "status": "visible",
                "text": "収集を再確認します。",
                "truncated": False,
                "received_at": NOW.isoformat(),
                "hidden_after": 2,
                "unavailable_after": 0,
            }
            assert summary["messages"][-1] == summary["message"]
            assert summary["message"]["text"] is None
        for private in (
            str(run),
            str(worktree),
            run.name,
            "private-child-session",
            "private-run-token",
            "a" * 32,
            "b" * 32,
            branch,
            "/private/hidden-output",
            "/private/transcript.jsonl",
        ):
            assert private not in response.text
    assert {
        path: (path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_mode)
        for path in paths
    } == before


def test_execution_only_reads_runs_and_logs_for_live_assignments(
    world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prepare_execution_herdr(world)
    collector = importlib.import_module("worker_status.collector")
    runtime = importlib.import_module("board.runtime")
    inspect_run = collector.inspect_run
    runs, conversations, github_parents = [], [], []
    for number in (1, 2):
        run = tmp_path / f"test-run-{number}"
        run.mkdir()
        (run / "result.json").write_text("{}")
        path = tmp_path / f"board-owner-{number}.jsonl"
        event = (
            {"type": "assistant", "message": {"content": [{"type": "text", "text": "作業メモ"}]}}
            if number == 1
            else {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "再開しました"}],
                },
            }
        )
        path.write_text(json.dumps(event) + "\n")
        delegation = str(number) * 32
        world.change(
            number,
            tasks={
                "11": {
                    "delegated": True,
                    "delegation_id": delegation,
                    "worker_runs": [
                        {
                            "delegation_id": delegation,
                            "run_dir": str(run),
                            "kind": "initial",
                            "recorded_at": NOW.isoformat(),
                        }
                    ],
                }
            },
        )
    panes = world.labels.read()
    del panes["panes"]["w1:board-2"]
    world.labels.write(panes)
    saved = world.labels.registry.read_bytes()

    def read_run(path: Path, *args: Any, **kwargs: Any) -> dict[str, Any]:
        runs.append(path.name)
        result: dict[str, Any] = inspect_run(path, *args, **kwargs)
        return result

    def transcript(engine: str, session_id: str, env: Any) -> Path:
        conversations.append(session_id)
        return tmp_path / f"{session_id}.jsonl"

    def github(repo: str, number: int, store: Any, guard: Any) -> dict[int, Any]:
        github_parents.append(number)
        return {}

    monkeypatch.setattr(collector, "inspect_run", read_run)
    monkeypatch.setattr(collector, "parent_snapshot", github)
    monkeypatch.setattr(runtime, "_transcript_path", transcript)
    for url in ("/api/execution", "/api/execution?refresh=true"):
        data = client.get(url).raise_for_status().json()
        assert [row["parent"] for row in data["parents"]] == [1, 3]
        assert runs == ["test-run-1"]
        assert conversations == ["board-owner-1", "board-owner-3"]
        assert data["parents"][0]["summary"]["messages"][0]["text"] == "作業メモ"
        runs.clear()
        conversations.clear()
    assert github_parents == [1, 3]

    world.live_parent(2, status="working")
    data = client.get("/api/execution").raise_for_status().json()
    assert [row["parent"] for row in data["parents"]] == [1, 2, 3]
    assert runs == ["test-run-1", "test-run-2"]
    assert data["parents"][1]["summary"]["messages"][0]["text"] == "再開しました"
    assert world.labels.registry.read_bytes() == saved


def test_execution_rejects_new_private_text_from_an_excluded_parent(
    world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_execution_herdr(world)
    world.change(1, tasks={"11": {}})
    collector = importlib.import_module("worker_status.collector")
    original = collector.child_status
    private = "peer-run-private-name"

    def child_status(child: int, task: Any, row: Any, guard: Any, **kwargs: Any) -> dict[str, Any]:
        result: dict[str, Any] = original(child, task, row, guard, **kwargs)
        text = guard.text(f"子の記録 {private}")
        assert text["status"] == "visible"
        result["summary"]["message"].update(text)
        world.change(4, tasks={"12": {"worker_runs": [{"run_dir": private}]}})
        return result

    monkeypatch.setattr(collector, "child_status", child_status)
    response = client.get("/api/execution")
    assert response.status_code == 503
    assert private not in response.text


def test_roster_posts_threads_and_delivery_problems(
    world: World, client: TestClient
) -> None:
    root = world.post(to=["all"], body="@all 共有ファイルを変更します。")
    reply = world.board.messages.reply(
        world.env(2), post_id=root["id"], body="確認しました。", notifiers=world.routes
    )["post"]
    held = world.post(to=[world.assignments[4].name])
    failed = world.post(notifiers={})
    world.fake.accepting = False
    refused = world.post()
    result = client.get("/api/changes").json()
    assert result["reset"] is True
    assert [post["id"] for post in result["posts"]] == [
        refused["id"],
        failed["id"],
        held["id"],
        reply["id"],
        root["id"],
    ]
    roster = {row["parent"]: row for row in result["agents"]}
    assert set(roster) == {1, 2, 3}
    assert roster[2]["identifier"] is None
    assert roster[2]["engine"] == "codex"
    assert roster[2]["unread_count"] == 2
    assert roster[2]["last_activity"] == reply["created_at"]
    posts = {post["id"]: post for post in result["posts"]}
    assert posts[root["id"]]["broadcast"] is True
    assert [row["parent"] for row in posts[root["id"]]["recipients"]] == [2, 3]
    assert (
        posts[held["id"]]["recipients"][0]["delivery_message"] == "担当不在・配送保留"
    )
    assert (
        posts[failed["id"]]["recipients"][0]["delivery_reason"]
        == "notifier_unconfigured"
    )
    refused_row = posts[refused["id"]]["recipients"][0]
    assert refused_row["delivery_state"] == "delivery_failed"
    assert refused_row["delivery_message"] == "受信設定が accept ではありません"
    assert refused_row["attempts"] == 1 and refused_row["attempted_at"] is not None
    thread = client.get(f"/api/thread/{reply['id']}").json()
    assert thread["thread_id"] == root["id"]
    assert [post["id"] for post in thread["posts"]] == [root["id"], reply["id"]]
    assert thread["posts"][1]["in_reply_to"] == root["id"]
    # The other recipient still needs to respond to the broadcast question.
    assert thread["posts"][0]["recipients"][1]["response_state"] is None


def test_execution_unregistered_sessions_require_a_repository_directory(
    world: World,
    client: TestClient,
    execution: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo = tmp_path / "tennis-lab"
    worktree = repo / ".claude/worktrees/test-run"
    sibling = tmp_path / "tennis-lab-other"
    worktree.mkdir(parents=True)
    sibling.mkdir()
    escape = repo / "escape"
    escape.symlink_to(sibling, target_is_directory=True)
    monkeypatch.setattr(execution.api.runtime, "repo_root", lambda: repo)
    state = world.labels.read()
    long_title = "確" * 191 + " `foo`/`bar`"
    rows = [
        ("repo root", {"cwd": str(repo)}),
        (long_title, {"foreground_cwd": str(worktree), "cwd": str(sibling)}),
        ("確認" * 103 + f" {repo}", {"cwd": str(repo)}),
        ("別のリポジトリ", {"foreground_cwd": str(sibling), "cwd": str(repo)}),
        ("ディレクトリ不明", {}),
        ("相対パス", {"cwd": "tennis-lab"}),
        ("削除済み", {"cwd": str(repo / "missing")}),
        ("repo外へのリンク", {"cwd": str(escape)}),
    ]
    for number, (title, directories) in enumerate(rows):
        pane = f"w1:extra-{number}"
        state["panes"][pane] = {
            "pane_id": pane,
            "terminal_id": f"extra-terminal-{number}",
            "agent": "codex",
            "agent_status": "working",
            "terminal_title_stripped": title,
            "agent_session": {"kind": "id", "value": f"test-conversation-{number}"},
            **directories,
        }
    state["server_panes"] = {
        "default": [pane for pane in state["panes"] if pane not in ("w1:p1", "w1:p2")]
    }
    world.labels.write(state)
    read = []

    def transcript(engine: str, session_id: str, env: Any) -> None:
        read.append(session_id)

    monkeypatch.setattr(execution.api.runtime, "_transcript_path", transcript)
    response = client.get("/api/execution").raise_for_status()
    result = response.json()
    assert [row["parent"] for row in result["parents"]] == [1]
    assert [(row["title"], row["title_status"]) for row in result["sessions"]] == [
        ("repo root", "available"),
        ("確" * 191, "available"),
        ("", "redacted"),
    ]
    assert read == ["board-owner-1", *(f"test-conversation-{n}" for n in range(3))]
    for session in [result["parents"][0]["herdr"]["session"], *result["sessions"]]:
        assert set(session) <= {"key", "label", "engine", "state", "title", "title_status", "summary"}
    for value in ("cwd", str(repo), str(worktree), str(sibling), "test-conversation-"):
        assert value not in response.text


def test_stopped_parent_is_historical_recipient_but_not_live_roster_or_broadcast(
    world: World, web: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world
    parents = json.loads(w.labels.registry.read_text())["parents"]
    parents["o/r#7"] = w.labels.owner(identity="claude:stopped-owner")
    w.labels.set_registry(parents)
    before = w.labels.registry.read_bytes()
    monkeypatch.setattr(
        w.board.service.GitHub,
        "issue",
        lambda _github, number: {
            "title": f"[担当{number}] タスク",
            "labels": [{"name": "issue:parent"}],
        },
    )
    synced = w.board.service.sync_parent(w.env(), "o/r", 1)
    assert synced["additional_parents"][0]["parent"] == 7
    with w.store.read() as connection:
        assignment = w.board.names.for_parent(connection, "o/r", 7)
    w.fake.fail_once_for.add(assignment.id)
    broadcast = w.post(to=["all"])
    assert {row["parent"] for row in broadcast["recipients"]} == {2, 3}
    root = w.post(to=[assignment.name])
    status = w.own_state(root["id"])
    with TestClient(web.app.create_app(w.env()), base_url="http://127.0.0.1") as client:
        changes = client.get("/api/changes")
        assert changes.status_code == 200
        data = changes.json()
        thread = client.get(f"/api/thread/{root['id']}")
        assert thread.status_code == 200
    assert {row["parent"] for row in data["agents"]} == {1, 2, 3}
    for view in (status, data["posts"][0], thread.json()["posts"][0]):
        failed = next(row for row in view["recipients"] if row["parent"] == 7)
        assert failed["name"] == assignment.name
        assert failed["delivery_state"] == failed["state"] == "delivery_failed"
        assert failed["delivery_reason"] == "route_unavailable"
        assert failed["delivery_message"] == "通知経路が利用できません（未送信）"
        assert failed["retryable"] is True and failed["read_at"] is None
    with w.store.read() as connection:
        assert connection.execute(
            "SELECT state, reason, retryable FROM deliveries WHERE post_id=? AND assignment_id=?",
            (root["id"], assignment.id),
        ).fetchone() == ("delivery_failed", "route_unavailable", 1)
    assert w.labels.registry.read_bytes() == before


@pytest.mark.parametrize("broadcast", [False, True])
def test_saved_broadcast_is_returned_without_body_or_recipient_inference(
    world: World, client: TestClient, broadcast: bool
) -> None:
    # Both choices resolve to exactly the same recipients; neither body mentions all.
    root = world.post(
        to=["all"]
        if broadcast
        else [world.assignments[2].name, world.assignments[3].name],
    )
    reply = world.board.messages.reply(
        world.env(2), post_id=root["id"], body="確認しました。", notifiers=world.routes
    )["post"]
    posts = client.get("/api/changes").json()["posts"]
    assert posts[1]["broadcast"] is broadcast
    assert [row["parent"] for row in posts[1]["recipients"]] == [2, 3]
    assert posts[0]["broadcast"] is False  # A reply does not inherit all.
    thread = client.get(f"/api/thread/{reply['id']}").json()["posts"]
    assert [post["broadcast"] for post in thread] == [broadcast, False]
    assert all("mentions_all" not in post for post in posts + thread)


def test_rename_updates_roster_but_preserves_read_only_post_snapshots(
    world: World, client: TestClient
) -> None:
    w = world
    root = w.post()
    first = client.get("/api/changes").json()
    rename = importlib.import_module("board.renaming").rename
    result = rename(w.env(), parent=2)
    before = w.message_rows()
    changed = client.get("/api/changes", params={"cursor": first["cursor"]}).json()
    assert changed["posts"] == []
    recipient = next(row for row in changed["agents"] if row["parent"] == 2)
    assert recipient["name"] == result["new_name"]
    assert recipient["unread_count"] == 1
    thread = client.get(f"/api/thread/{root['id']}").json()["posts"]
    assert thread[0]["recipients"][0]["name"] == w.assignments[2].name
    assert thread[0]["recipients"][0]["assignment_id"] == w.assignments[2].id
    assert thread[0]["recipients"][0]["read_at"] is None
    historical = client.get(
        "/api/changes", params={"name": result["old_name"], "direction": "received"}
    ).json()
    assert [post["id"] for post in historical["posts"]] == [root["id"]]
    current = client.get(
        "/api/changes", params={"name": result["new_name"], "direction": "received"}
    ).json()
    assert current["posts"] == []
    assert w.message_rows() == before


def test_unassigned_roster_is_preserved(world: World, web: SimpleNamespace) -> None:
    parents = json.loads(world.labels.registry.read_text())["parents"]
    parents["o/r#7"] = world.labels.owner(identity="codex:unassigned-owner")
    world.labels.set_registry(parents)
    world.live_parent(7)
    with TestClient(
        web.app.create_app(world.env()), base_url="http://localhost"
    ) as client:
        rows = client.get("/api/changes").json()["agents"]
    unassigned = next(row for row in rows if row["parent"] == 7)
    assert unassigned["name"] is None
    assert unassigned["identifier"] is None
    assert unassigned["name_status"] == "unassigned"
    assert unassigned["unread_count"] == 0


def test_name_filters_include_only_matching_sent_and_received_posts(
    world: World, client: TestClient
) -> None:
    root = world.post()
    reply = world.board.messages.reply(
        world.env(2), post_id=root["id"], body="確認しました。", notifiers=world.routes
    )["post"]
    other = world.post(to=[world.assignments[3].name])
    name = world.assignments[2].name.lower()
    received = client.get(
        "/api/changes", params={"name": name, "direction": "received"}
    ).json()
    assert [post["id"] for post in received["posts"]] == [root["id"]]
    sent = client.get("/api/changes", params={"name": name, "direction": "sent"}).json()
    assert [post["id"] for post in sent["posts"]] == [reply["id"]]
    both = client.get("/api/changes", params={"name": name}).json()
    assert [post["id"] for post in both["posts"]] == [reply["id"], root["id"]]
    assert all(post["id"] != other["id"] for post in both["posts"])
    changed_filter = client.get(
        "/api/changes",
        params={"name": name, "direction": "sent", "cursor": received["cursor"]},
    ).json()
    assert changed_filter["reset"] is True
    assert [post["id"] for post in changed_filter["posts"]] == [reply["id"]]


def test_v8_web_recovers_attention_after_legacy_writer_releases_owner(
    world: World, web: SimpleNamespace
) -> None:
    w = world
    w.migrate_sessions()
    question = w.question_for_human()
    assignment = w.assignments[1]
    saved = w.message_rows()
    with TestClient(web.app.create_app(w.env()), base_url="http://localhost") as client:
        before = client.get("/api/changes", params={"include_questions": True}).json()
        assert before["posts"][0]["attention"]["waiting"] == "open"
        assert [row["id"] for row in before["questions"]] == [question["id"]]
        assert any(row["name"] == assignment.name for row in before["agents"])

        # Simulate an older owner writer that never calls the v8 board.
        w.change(1, status="released")
        with w.store.read() as connection:
            assert w.board.names.by_id(connection, assignment.id).retired_at is None
        after = client.get(
            "/api/changes",
            params={"include_questions": True, "cursor": before["cursor"]},
        ).json()
        assert after["changed_threads"] == [question["id"]]
        (historical,) = after["posts"]
        assert historical["attention"]["waiting"] == "history"
        assert historical["recipients"][0]["attention"]["waiting"] == "sender_retired"
        assert not after["questions"]
        assert all(row["name"] != assignment.name for row in after["agents"])
        assert client.get(f"/api/thread/{question['id']}").json()["posts"] == [
            historical
        ]
        with w.store.read() as connection:
            assert w.board.names.by_id(connection, assignment.id).retired_at is None

    clock = NOW + timedelta(days=2)
    assert (
        w.board.service.sync_parent(w.env(), "o/r", 1, now=clock)["status"] == "retired"
    )
    with w.store.read() as connection:
        assert w.board.names.by_id(connection, assignment.id).retired_at == (
            w.board.names.timestamp(clock)
        )
    assert w.message_rows() == saved


def test_attention_cursor_tracks_assignment_retirement_and_restoration(
    world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world
    monkeypatch.setattr(
        w.board.service.GitHub,
        "issue",
        lambda _github, _number: {"title": "Standalone issue", "labels": []},
    )
    w.fake.fail_once_for.add(w.assignments[2].id)
    root = w.post(kind="request")
    question = w.question_for_human()
    mixed = w.post(to=["human", w.assignments[3].name], kind="request")
    saved = w.message_rows()
    received = {"name": w.assignments[2].name, "direction": "received"}
    sent = {"name": w.assignments[2].name, "direction": "sent"}
    before = client.get("/api/changes", params=received).json()
    other = client.get("/api/changes", params=sent).json()
    assert [post["id"] for post in before["posts"]] == [root["id"]]
    assert before["posts"][0]["attention"] == {"waiting": "open", "issues": "open"}
    assert other["posts"] == []

    # The lifecycle sync retains the assignment across release and handoff.
    for status, session, generation in (
        ("released", "codex:board-owner-2", 1),
        ("handoff_pending", "codex:board-owner-2", 1),
        ("active", "codex:board-successor-2", 2),
    ):
        w.change(2, status=status, session=session, generation=generation)
        assert w.board.service.sync_parent(w.env(2), "o/r", 2)["status"] == "retained"
        unchanged = client.get(
            "/api/changes", params={**received, "cursor": before["cursor"]}
        ).json()
        assert unchanged["posts"] == [] and unchanged["changed_threads"] == []

    w.change(2, status="ended")
    assert (
        client.get(
            "/api/changes", params={**received, "cursor": before["cursor"]}
        ).json()["posts"]
        == []
    )
    assert w.board.service.sync_parent(w.env(2), "o/r", 2)["status"] == "retired"
    retired = client.get(
        "/api/changes", params={**received, "cursor": before["cursor"]}
    ).json()
    assert not retired["reset"] and retired["changed_threads"] == [root["id"]]
    (archived,) = retired["posts"]
    assert archived["id"] == root["id"]
    assert archived["attention"] == {"waiting": "history", "issues": "history"}
    assert archived["recipients"][0]["attention"] == {
        "waiting": "recipient_retired",
        "issues": "recipient_retired",
    }
    assert client.get(f"/api/thread/{root['id']}").json()["posts"] == [archived]
    excluded = client.get(
        "/api/changes", params={**sent, "cursor": other["cursor"]}
    ).json()
    assert not excluded["reset"] and excluded["posts"] == []
    assert excluded["changed_threads"] == [root["id"]]

    w.change(2, status="active", generation=3)
    assert w.board.service.sync_parent(w.env(2), "o/r", 2)["status"] == "retained"
    restored = client.get(
        "/api/changes", params={**received, "cursor": retired["cursor"]}
    ).json()
    assert not restored["reset"] and restored["changed_threads"] == [root["id"]]
    assert restored["posts"] == before["posts"]

    queries = {"include_questions": "true"}
    initial = client.get("/api/changes", params=queries).json()
    assert [row["id"] for row in initial["questions"]] == [question["id"]]
    w.change(1, status="ended")
    assert w.board.service.sync_parent(w.env(), "o/r", 1)["status"] == "retired"
    delta = client.get(
        "/api/changes", params={**queries, "cursor": initial["cursor"]}
    ).json()
    assert delta["questions"] == []
    assert [post["id"] for post in delta["posts"]] == [mixed["id"], question["id"]]
    mixed_view, human_view = delta["posts"]
    assert mixed_view["attention"]["waiting"] == "open"
    assert {
        row["name"]: row["attention"]["waiting"] for row in mixed_view["recipients"]
    } == {
        "human": "sender_retired",
        w.assignments[3].name: "open",
    }
    assert human_view["attention"]["waiting"] == "history"
    assert human_view["recipients"][0]["attention"]["waiting"] == "sender_retired"
    assert w.message_rows() == saved
    with w.store.read() as connection:
        assert w.board.activity.has_pending(connection, w.assignments[2].id)


def test_attention_cursor_tracks_recipient_presence_without_writing(
    world: World, web: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world
    monkeypatch.setattr(
        importlib.import_module("board.display"), "update", lambda _env, _ids: []
    )
    stopped, live = (w.assignments[parent] for parent in (2, 3))
    retired_post = w.post(to=[w.assignments[4].name], kind="request")
    w.change(2, status="handoff_pending")
    held = w.post(kind="request")
    w.change(2, status="active")
    w.fake.fail_once_for.add(stopped.id)
    failed = w.post(kind="request")
    w.fake.fail_once_for.update((stopped.id, live.id))
    mixed = w.post(to=[stopped.name, live.name], kind="request")
    human = w.question_for_human()
    assert held["recipients"][0]["delivery_state"] == "held"
    assert failed["recipients"][0]["delivery_state"] == "delivery_failed"
    w.migrate_sessions()

    runtime = w.labels.read()
    del runtime["panes"]["w1:board-1"], runtime["panes"]["w1:board-2"]
    w.labels.write(runtime)
    saved = saved_rows(w)
    registry_before = w.labels.registry.read_bytes()
    archived = {"waiting": "history", "issues": "history"}
    open_attention = {"waiting": "open", "issues": "open"}
    inactive_reason = {"waiting": "recipient_inactive", "issues": "recipient_inactive"}
    with TestClient(web.app.create_app(w.env()), base_url="http://127.0.0.1") as client:
        initial = client.get("/api/changes?include_questions=true").json()
        assert [row["name"] for row in initial["agents"]] == [live.name]
        initial_posts = {post["id"]: post for post in initial["posts"]}
        for post in (held, failed):
            view = initial_posts[post["id"]]
            assert view["attention"] == archived
            assert view["recipients"][0]["attention"] == inactive_reason
        retired = initial_posts[retired_post["id"]]
        assert retired["attention"] == archived
        assert retired["recipients"][0]["attention"] == {
            "waiting": "recipient_retired",
            "issues": "recipient_retired",
        }
        view = initial_posts[mixed["id"]]
        assert view["attention"] == open_attention
        assert {row["name"]: row["attention"] for row in view["recipients"]} == {
            stopped.name: inactive_reason,
            live.name: open_attention,
        }
        assert initial_posts[human["id"]]["attention"] == {
            "waiting": "open",
            "issues": None,
        }
        assert [question["id"] for question in initial["questions"]] == [human["id"]]
        assert client.get(f"/api/thread/{held['id']}").json()["posts"] == [
            initial_posts[held["id"]]
        ]

        pane = w.live_parent(2, status="blocked")
        cached = client.get("/api/changes", params={"cursor": initial["cursor"]}).json()
        assert cached["cursor"] == initial["cursor"] and cached["posts"] == []
        resumed = client.get(
            "/api/changes", params={"refresh_roster": True, "cursor": initial["cursor"]}
        ).json()
        changed_ids = [mixed["id"], failed["id"], held["id"]]
        assert not resumed["reset"] and resumed["cursor"] != initial["cursor"]
        assert resumed["changed_threads"] == sorted(changed_ids)
        assert [post["id"] for post in resumed["posts"]] == changed_ids
        assert all(post["attention"] == open_attention for post in resumed["posts"])

        runtime = w.labels.read()
        del runtime["panes"][pane]
        w.labels.write(runtime)
        stopped_again = client.get(
            "/api/changes", params={"refresh_roster": True, "cursor": resumed["cursor"]}
        ).json()
        assert (
            not stopped_again["reset"] and stopped_again["cursor"] != resumed["cursor"]
        )
        assert stopped_again["changed_threads"] == sorted(changed_ids)
        assert stopped_again["posts"] == [
            initial_posts[post_id] for post_id in changed_ids
        ]
    assert saved_rows(w) == saved
    assert w.labels.registry.read_bytes() == registry_before

    run_board_rendering(
        w,
        {
            "changes": [initial, resumed, stopped_again],
            "presence": {
                "held": held["id"],
                "failed": failed["id"],
                "retired": retired_post["id"],
                "mixed": mixed["id"],
                "human": human["id"],
            },
        },
    )


def test_cursor_reports_new_posts_and_old_recipient_changes(
    world: World, client: TestClient, web: SimpleNamespace
) -> None:
    root = world.post(notifiers={})
    initial = client.get("/api/changes").json()
    empty = client.get("/api/changes", params={"cursor": initial["cursor"]}).json()
    assert empty["posts"] == [] and empty["agents"] is None
    assert empty["cursor"] == initial["cursor"]
    assert empty["reset"] is False
    newest = world.post(kind="info")
    world.board.messages.ack(world.env(2), post_id=root["id"], state="accepted")
    updated = client.get("/api/changes", params={"cursor": initial["cursor"]}).json()
    assert [post["id"] for post in updated["posts"]] == [newest["id"], root["id"]]
    recipient = updated["posts"][1]["recipients"][0]
    assert (
        recipient["read_at"] is not None and recipient["response_state"] == "accepted"
    )
    assert recipient["delivery_state"] == "delivery_failed"
    assert recipient["attention"] == {
        "waiting": "responded",
        "issues": "read_or_answered",
    }
    assert updated["posts"][1]["attention"] == {
        "waiting": "history",
        "issues": "history",
    }
    assert updated["agents"] is not None
    # A lagging client can still receive all changes, even after another poll.
    again = client.get("/api/changes", params={"cursor": initial["cursor"]}).json()
    assert again["posts"] == updated["posts"]
    with TestClient(
        web.app.create_app(world.env()), base_url="http://localhost"
    ) as restarted:
        reset = restarted.get(
            "/api/changes", params={"cursor": updated["cursor"]}
        ).json()
    assert reset["reset"] is True and len(reset["posts"]) == 2

    world.board.messages.ack(world.env(2), post_id=root["id"], state="done")
    done = client.get("/api/changes", params={"cursor": updated["cursor"]}).json()
    assert done["changed_threads"] == [root["id"]]
    (finished,) = done["posts"]
    assert finished["recipients"][0]["response_state"] == "done"
    assert finished["attention"] == updated["posts"][1]["attention"]


def test_open_thread_changes_are_reported_outside_the_name_filter(
    world: World, client: TestClient
) -> None:
    root = world.post(to=["all"])
    world.board.messages.reply(
        world.env(2), post_id=root["id"], body="確認しました。", notifiers=world.routes
    )
    query = {"name": world.assignments[2].name, "direction": "sent"}
    initial = client.get("/api/changes", params=query).json()
    world.board.messages.reply(
        world.env(3),
        post_id=root["id"],
        body="こちらも確認しました。",
        notifiers=world.routes,
    )
    changed = client.get(
        "/api/changes", params={**query, "cursor": initial["cursor"]}
    ).json()
    assert changed["posts"] == []
    assert changed["changed_threads"] == [root["id"]]
    thread = client.get(f"/api/thread/{root['id']}").json()
    assert len(thread["posts"]) == 3
    assert thread["posts"][-1]["sender"]["parent"] == 3


def test_cursor_tracks_reaction_adds_removals_and_duplicate_noops(
    world: World, client: TestClient
) -> None:
    root = world.post()
    world.post(kind="info")  # A reaction to an older post must still be returned.
    first = client.get("/api/changes").json()
    assert all(post["reactions"] == [] for post in first["posts"])
    before = world.message_rows()
    previous = first
    for parent, remove, actor_count, mutated in (
        (2, False, 1, True),
        (2, False, 1, False),
        (1, False, 2, True),
        (2, True, 1, True),
        (2, True, 1, False),
        (1, True, 0, True),
    ):
        world.board.reactions.react(
            world.env(parent), post_id=root["id"], emoji="+1", remove=remove
        )
        response = client.get("/api/changes", params={"cursor": previous["cursor"]})
        assert response.status_code == 200
        changed = response.json()
        assert changed["reset"] is False and changed["agents"] is None
        thread = client.get(f"/api/thread/{root['id']}").json()["posts"][0]
        if actor_count:
            assert len(thread["reactions"][0]["reactors"]) == actor_count
        else:
            assert thread["reactions"] == []
        if not mutated:
            assert changed["posts"] == [] and changed["cursor"] == previous["cursor"]
            assert changed["changed_threads"] == []
        else:
            assert changed["cursor"] != previous["cursor"]
            assert [post["id"] for post in changed["posts"]] == [root["id"]]
            assert changed["posts"][0]["reactions"] == thread["reactions"]
            assert changed["changed_threads"] == [root["id"]]
        previous = changed
    assert world.message_rows() == before


def test_reaction_changes_refresh_threads_outside_the_name_filter(
    world: World, client: TestClient
) -> None:
    root = world.post()
    query = {"name": world.assignments[3].name, "direction": "sent"}
    initial = client.get("/api/changes", params=query).json()
    assert initial["posts"] == []
    world.board.reactions.react(world.env(2), post_id=root["id"], emoji="eyes")
    changed = client.get(
        "/api/changes", params={**query, "cursor": initial["cursor"]}
    ).json()
    assert changed["posts"] == []
    assert changed["changed_threads"] == [root["id"]]
    assert changed["cursor"] != initial["cursor"]
    thread = client.get(f"/api/thread/{root['id']}").json()
    assert thread["posts"][0]["reactions"][0]["reactors"][0]["parent"] == 2


def test_gets_and_disallowed_methods_leave_bytes_and_unread_unchanged(
    world: World, web: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_execution_herdr(world)
    post = world.post()
    paths = [world.store.path, Path(str(world.store.path) + "-wal")]
    before = {path: path.read_bytes() for path in paths if path.exists()}
    registry_before = world.labels.registry.read_bytes()
    connects = []
    connect = sqlite3.connect

    def read_connect(path: str, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        connects.append(path)
        assert path.endswith("?mode=ro") and kwargs["uri"] is True
        connection: sqlite3.Connection = connect(path, *args, **kwargs)
        return connection

    def no_write(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Web UI attempted a board transaction")

    monkeypatch.setattr(sqlite3, "connect", read_connect)
    monkeypatch.setattr(world.board.storage.Store, "transaction", no_write)
    with TestClient(
        web.app.create_app(world.env()), base_url="http://localhost"
    ) as client:
        for url in (
            "/",
            "/static/app.js",
            "/static/execution.js",
            "/static/style.css",
            "/api/changes",
            "/api/changes?refresh_roster=true",
            "/api/execution",
            f"/api/thread/{post['id']}",
        ):
            assert client.get(url).status_code == 200
        for method in ("POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "TRACE"):
            for url in (
                "/api/changes",
                "/api/execution",
                "/api/execution?refresh=true",
                f"/api/thread/{post['id']}",
                "/",
            ):
                response = client.request(method, url)
                assert response.status_code == 405
                assert response.headers["allow"] == "GET"
    assert connects
    assert all(path.read_bytes() == value for path, value in before.items())
    assert world.labels.registry.read_bytes() == registry_before
    with world.store.read() as connection:
        assert connection.execute(
            "SELECT read_at, response_state FROM recipients"
        ).fetchall() == [(None, None)]


def test_security_headers_hosts_assets_and_html_text(
    world: World, client: TestClient
) -> None:
    payload = '<script>window.boardXss=1\n<img src=x onerror="window.boardXss=2">'
    root = world.post(body=payload, subject="<b>件名")
    response = client.get("/api/changes")
    assert response.json()["posts"][0]["body"] == payload
    assert "<script>" not in response.text and "<img" not in response.text
    assert "\\u003cscript\\u003e" in response.text
    for url in (
        "/",
        "/api/changes",
        "/api/execution",
        f"/api/thread/{root['id']}",
        "/missing",
        "/static/missing.js",
    ):
        headers = client.get(url).headers
        assert "default-src 'none'" in headers["content-security-policy"]
        assert "script-src 'self'" in headers["content-security-policy"]
        assert "img-src 'self'" in headers["content-security-policy"]
        assert "connect-src 'self'" in headers["content-security-policy"]
        assert "'unsafe-inline'" not in headers["content-security-policy"]
        assert "https:" not in headers["content-security-policy"]
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["cache-control"] == "no-store"
    for host in ("evil.example", "localhost.evil.example", "testserver", "0.0.0.0"):
        refused = client.get("/api/changes", headers={"host": host})
        assert refused.status_code == 400
        assert "content-security-policy" in refused.headers
    assert client.get("/", headers={"host": "localhost:8790"}).status_code == 200
    for url in (
        "/static/index.html",
        "/static/names.txt",
        "/static/board.sqlite3",
        "/static/%2e%2e%2fstorage.py",
        "/docs",
        "/redoc",
        "/openapi.json",
    ):
        assert client.get(url).status_code == 404


def run_board_rendering(world: World, payload: dict[str, Any]) -> None:
    result = subprocess.run(
        [
            "node",
            str(Path(__file__).with_name("board_rendering.cjs")),
            str(
                Path(__file__).resolve().parents[3] / ".agents/ops/board/static/app.js"
            ),
        ],
        input=json.dumps(payload),
        env=world.env(),
        text=True,
        capture_output=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("human_sender", [False, True])
def test_human_posts_render_in_timeline_and_thread(
    world: World, client: TestClient, human_sender: bool
) -> None:
    if human_sender:
        response = client.post(
            "/api/posts",
            headers=write_headers(client),
            json={
                "kind": "question",
                "subject": "Human question",
                "body": f"@{world.assignments[2].name} Please check this post.",
            },
        )
        assert response.status_code == 200
    else:
        world.question_for_human(body="@human Please check this post.")
    (post,) = client.get("/api/changes").json()["posts"]
    if human_sender:
        assert response.json()["post"] == post
    run_board_rendering(world, post)


def test_delivery_attention_and_badges_follow_reads_responses_and_retries(
    world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world
    # Inbox display publication is separate from saved delivery and Web polling.
    monkeypatch.setattr(
        importlib.import_module("board.display"), "update", lambda _env, _ids: []
    )
    recipients = [w.assignments[parent].name for parent in (2, 3)]
    human = w.question_for_human(subject="人間への質問")
    w.fake.fail_once_for.update(w.assignments[parent].id for parent in (2, 3))
    multiple = w.post(to=recipients, kind="request", subject="折り返しの依頼")
    w.fake.fail_once_for.add(w.assignments[3].id)
    retry = w.post(to=recipients, kind="request", subject="再試行する依頼")
    w.board.messages.ack(w.env(2), post_id=retry["id"], state="accepted")
    held = w.post(to=[w.assignments[4].name], subject="一時不在の宛先")
    uncertain = w.post(
        kind="info",
        notifiers={
            "codex": lambda _notice: w.board.delivery.NotificationResult(
                False, "notification_uncertain"
            )
        },
    )
    initial = client.get("/api/changes").json()
    initial_posts = {post["id"]: post for post in initial["posts"]}
    assert initial_posts[held["id"]]["attention"]["issues"] == "history"
    assert initial_posts[uncertain["id"]]["recipients"][0]["retryable"] is False
    assert initial_posts[uncertain["id"]]["attention"]["waiting"] is None
    assert initial_posts[uncertain["id"]]["attention"]["issues"] == "open"
    original = initial_posts[multiple["id"]]
    assert [row["attention"]["issues"] for row in original["recipients"]] == [
        "open",
        "open",
    ]
    assert all(row["attempts"] == 1 for row in original["recipients"])

    cli_post = w.board.messages.read(w.env(2), multiple["id"])["post"]
    assert "attention" not in cli_post
    assert all("attention" not in row for row in cli_post["recipients"])
    calls = list(w.fake.calls)
    skip = w.board.redelivery.dispatch_post(
        w.env(), w.routes, post_id=multiple["id"], to=recipients[0]
    )["recipients"][0]
    assert skip["skip_reason"] == "already_read" and not skip["attempted"]
    assert w.fake.calls == calls
    w.board.messages.ack(w.env(2), post_id=multiple["id"], state="declined")
    first = client.get(
        "/api/changes",
        params={"cursor": initial["cursor"], "include_questions": "true"},
    ).json()
    (partial,) = first["posts"]
    assert not first["reset"] and partial["id"] == multiple["id"]
    assert partial["attention"] == {"waiting": "open", "issues": "open"}
    assert [row["attention"]["waiting"] for row in partial["recipients"]] == [
        "responded",
        "open",
    ]
    assert [row["attention"]["issues"] for row in partial["recipients"]] == [
        "read_or_answered",
        "open",
    ]
    reply = w.board.messages.reply(
        w.env(3),
        post_id=multiple["id"],
        body="依頼を確認しました。",
        notifiers=w.routes,
    )["post"]
    before_retry = len(w.fake.calls)
    retried = w.board.redelivery.dispatch_post(w.env(), w.routes, post_id=retry["id"])
    assert [row["skip_reason"] for row in retried["recipients"]] == [
        "already_notified",
        None,
    ]
    assert (
        w.board.redelivery.dispatch_post(w.env(), w.routes, post_id=retry["id"])[
            "status"
        ]
        == "no_targets"
    )
    assert [call.parent for call in w.fake.calls[before_retry:]] == [3]
    w.board.messages.ack(w.env(3), post_id=retry["id"], state="done")
    second = client.get(
        "/api/changes", params={"cursor": first["cursor"], "include_questions": "true"}
    ).json()
    assert not second["reset"]
    assert [post["id"] for post in second["posts"]] == [
        reply["id"],
        retry["id"],
        multiple["id"],
    ]
    reply_view, sent, archived = second["posts"]
    assert reply_view["attention"]["waiting"] is None
    assert sent["attention"] == {"waiting": "history", "issues": None}
    assert sent["recipients"][1]["response_state"] == "done"
    assert sent["recipients"][1]["attention"]["waiting"] == "responded"
    assert [row["attempts"] for row in sent["recipients"]] == [1, 2]
    assert archived["attention"] == {"waiting": "history", "issues": "history"}
    assert [row["response_state"] for row in archived["recipients"]] == [
        "declined",
        "answered",
    ]
    for old, current in zip(
        original["recipients"], archived["recipients"], strict=True
    ):
        assert current["attention"]["waiting"] == "responded"
        assert current["attention"]["issues"] == "read_or_answered"
        for field in ("delivery_state", "delivery_reason", "attempts", "attempted_at"):
            assert current[field] == old[field]
    thread = client.get(f"/api/thread/{multiple['id']}").json()
    assert thread["posts"][0] == archived

    run_board_rendering(
        w,
        {
            "initial": initial,
            "partial": first,
            "resolved": second,
            "thread": thread,
            "participant": recipients[1],
            "ids": {
                "human": human["id"],
                "multiple": multiple["id"],
                "retry": retry["id"],
                "held": held["id"],
                "uncertain": uncertain["id"],
            },
        },
    )


def test_board_rendering_keeps_cursor_state_after_late_reaction_response(
    world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        importlib.import_module("board.display"), "update", lambda _env, _ids: []
    )
    world.fake.fail_once_for.add(world.assignments[2].id)
    root = world.post(kind="request")["id"]
    headers = write_headers(client)
    initial = client.get("/api/changes").raise_for_status().json()
    reaction = (
        client.put(f"/api/posts/{root}/reactions/+1", headers=headers)
        .raise_for_status()
        .json()
    )
    assert reaction["post"]["attention"] == {"waiting": "open", "issues": "open"}
    world.change(2, status="ended")
    assert (
        world.board.service.sync_parent(world.env(2), "o/r", 2)["status"] == "retired"
    )

    def changes_since(previous: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = (
            client.get("/api/changes", params={"cursor": previous["cursor"]})
            .raise_for_status()
            .json()
        )
        return payload

    retired = changes_since(initial)
    (archived,) = retired["posts"]
    assert archived["attention"] == {"waiting": "history", "issues": "history"}
    assert archived["reactions"] == reaction["post"]["reactions"]
    empty = changes_since(retired)
    assert not empty["reset"] and empty["posts"] == []
    thread_url = f"/api/thread/{root}"
    before_reply = client.get(thread_url).raise_for_status().json()

    created = (
        client.post(
            "/api/posts",
            headers=headers,
            json={
                "kind": "request",
                "subject": "新しい依頼",
                "body": "次の作業を確認してください。",
                "to": [world.assignments[3].name],
            },
        )
        .raise_for_status()
        .json()
    )
    reply = (
        client.post(
            f"/api/posts/{root}/replies",
            headers=headers,
            json={"body": "人間から返信しました。"},
        )
        .raise_for_status()
        .json()
    )
    confirmed = changes_since(empty)
    after_reply = client.get(thread_url).raise_for_status().json()
    run_board_rendering(
        world,
        {
            "changes": [initial, retired, empty, confirmed],
            "root": root,
            "writes": {"reaction": reaction, "created": created, "reply": reply},
            "threads": [before_reply, after_reply],
        },
    )


def test_no_external_source_polling_without_explicit_roster_refresh(
    world: World, web: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = world.post()
    app = web.app.create_app(world.env())

    def fail(*args: Any, **kwargs: Any) -> None:
        pytest.fail("The web poll queried a registry or runtime source")

    monkeypatch.setattr(web.data, "agents", fail)
    monkeypatch.setattr(web.data, "registry", fail)
    monkeypatch.setattr(world.board.service, "registry", fail)
    monkeypatch.setattr(world.board.service, "_runtime_states", fail)
    with TestClient(app, base_url="http://localhost") as client:
        first = client.get("/api/changes").json()
        assert (
            client.get("/api/changes", params={"cursor": first["cursor"]}).status_code
            == 200
        )
        assert client.get(f"/api/thread/{root['id']}").status_code == 200
        assert (
            client.get("/api/changes", params={"direction": "sent"}).status_code == 200
        )


def test_explicit_roster_refresh_updates_registry_and_runtime_read_only(
    world: World, web: SimpleNamespace
) -> None:
    prepare_roster(world.board, world.labels)
    with TestClient(
        web.app.create_app(world.labels.env), base_url="http://localhost"
    ) as client:
        initial = client.get("/api/changes", params={"refresh_roster": "true"}).json()
        assert [(row["parent"], row["state"]) for row in initial["agents"]] == [
            (42, "working"),
            (43, "idle"),
        ]
        parents = json.loads(world.labels.registry.read_text())["parents"]
        parents["o/r#42"]["status"] = "released"
        parents["o/r#44"]["status"] = "active"
        world.labels.set_registry(parents)
        runtime = world.labels.read()
        runtime["panes"]["w1:p2"]["state"] = "blocked"
        world.labels.write(runtime)
        registry_before = world.labels.registry.read_bytes()
        db_before = world.store.path.read_bytes()
        owners = world.labels.registry.parent.parent / "herdr-labels/owners"
        owners_before = {path: path.read_bytes() for path in owners.iterdir()}

        cached = client.get("/api/changes", params={"cursor": initial["cursor"]}).json()
        assert cached["agents"] is None
        assert cached["roster_observed_at"] == initial["roster_observed_at"]
        assert world.labels.read()["calls"] == runtime["calls"]

        refreshed = client.get(
            "/api/changes",
            params={"cursor": initial["cursor"], "refresh_roster": "true"},
        ).json()
        assert refreshed["reset"] is False
        assert refreshed["posts"] == []
        assert [
            (row["parent"], row["engine"], row["state"]) for row in refreshed["agents"]
        ] == [
            (43, "codex", "blocked"),
        ]
        assert refreshed["roster_observed_at"] > initial["roster_observed_at"]
        assert len(world.labels.read()["calls"]) > len(runtime["calls"])
        # A repeated page load still observes current sources, even with no row changes.
        reloaded = client.get("/api/changes", params={"refresh_roster": "true"}).json()
        assert reloaded["agents"] == refreshed["agents"]
        assert reloaded["roster_observed_at"] > refreshed["roster_observed_at"]
        assert world.labels.registry.read_bytes() == registry_before
        assert world.store.path.read_bytes() == db_before
        assert all(path.read_bytes() == value for path, value in owners_before.items())
        assert world.labels.read()["panes"] == runtime["panes"]
        assert all(
            call
            in (
                ["session", "list", "--json"],
                ["--session", "default", "agent", "list"],
            )
            for call in world.labels.read()["calls"]
        )
        private_output_absent(json.dumps(reloaded), world.labels.env)


@pytest.mark.parametrize("fail_at_start", [False, True])
def test_herdr_outage_is_explicit_and_keeps_last_observed_roster(
    world: World, web: SimpleNamespace, fail_at_start: bool
) -> None:
    w = world
    w.fake.fail_once_for.add(w.assignments[2].id)
    post = w.post()
    runtime = w.labels.read()
    del runtime["panes"]["w1:board-2"]
    if fail_at_start:
        runtime["server_panes"] = {"default": []}
    w.labels.write(runtime)
    herdr = w.labels.root / "bin/herdr"
    available = herdr.read_text()
    unavailable = "#!/bin/sh\necho 'private runtime details' >&2\nexit 3\n"
    if fail_at_start:
        herdr.write_text(unavailable)

    with TestClient(web.app.create_app(w.env()), base_url="http://localhost") as client:
        initial = client.get("/api/changes").json()
        expected = "open" if fail_at_start else "history"
        assert initial["posts"][0]["attention"] == {
            "waiting": expected,
            "issues": expected,
        }
        assert (initial["roster_observed_at"] is None) == fail_at_start
        assert initial["roster_verified"] is not fail_at_start
        if fail_at_start:
            assert initial["agents"] is None
        else:
            assert [row["name"] for row in initial["agents"]] == [
                w.assignments[n].name for n in (1, 3)
            ]
        herdr.write_text(unavailable)
        before = w.labels.registry.read_bytes()
        response = client.get("/api/changes", params={"refresh_roster": "true"})
        assert response.status_code == 503
        assert "private runtime details" not in response.text
        delta = client.get("/api/changes", params={"cursor": initial["cursor"]}).json()
        assert delta["roster_verified"] is False
        assert delta["changed_threads"] == ([] if fail_at_start else [post["id"]])
        cached = client.get("/api/changes").json()
        assert cached["agents"] == initial["agents"]
        assert cached["roster_observed_at"] == initial["roster_observed_at"]
        assert cached["posts"][0]["attention"] == {"waiting": "open", "issues": "open"}
        assert delta["posts"] == ([] if fail_at_start else cached["posts"])

        herdr.write_text(available)
        response = client.get(
            "/api/changes",
            params={"cursor": cached["cursor"], "refresh_roster": "true"},
        )
        assert response.status_code == 200
        recovered = response.json()
        assert recovered["roster_observed_at"] is not None
        assert recovered["roster_verified"] is True
        assert recovered["agents"] == ([] if fail_at_start else initial["agents"])
        assert recovered["posts"][0]["attention"] == {
            "waiting": "history",
            "issues": "history",
        }
        assert w.labels.registry.read_bytes() == before
    if fail_at_start:
        run_board_rendering(
            w,
            {"changes": [None, cached, recovered], "roster_outage": post["id"]},
        )


def test_malformed_herdr_agent_list_keeps_live_recipient_open(
    world: World, client: TestClient
) -> None:
    world.fake.fail_once_for.add(world.assignments[2].id)
    post = world.post()
    initial = client.get("/api/changes").json()
    assert any(row["name"] == world.assignments[2].name for row in initial["agents"])
    runtime = world.labels.read()
    runtime["responses"] = {"agent list": {"agents": [None]}}
    world.labels.write(runtime)
    assert client.get("/api/changes?refresh_roster=true").status_code == 503
    cached = client.get("/api/changes").json()
    assert cached["roster_verified"] is False
    assert cached["agents"] == initial["agents"]
    assert cached["roster_observed_at"] == initial["roster_observed_at"]
    assert cached["posts"][0]["id"] == post["id"]
    assert cached["posts"][0]["attention"] == {"waiting": "open", "issues": "open"}


def test_failed_roster_refresh_is_explicit_and_preserves_last_observation(
    world: World, client: TestClient
) -> None:
    initial = client.get("/api/changes").json()
    saved = world.labels.registry.read_bytes()
    world.labels.registry.write_text("invalid registry with private details")
    response = client.get("/api/changes", params={"refresh_roster": "true"})
    assert response.status_code == 503
    assert "private details" not in response.text
    cached = client.get("/api/changes").json()
    assert cached["agents"] == initial["agents"]
    assert cached["roster_observed_at"] == initial["roster_observed_at"]
    world.labels.registry.write_bytes(saved)
    retry = client.get("/api/changes", params={"refresh_roster": "true"}).json()
    assert retry["agents"] == initial["agents"]
    assert retry["roster_observed_at"] > initial["roster_observed_at"]


@pytest.mark.parametrize(
    "params", [{"cursor": "bad"}, {"name": "/private/file"}, {"direction": "other"}]
)
def test_invalid_queries_have_no_input_in_errors(
    client: TestClient, params: dict[str, str]
) -> None:
    response = client.get("/api/changes", params=params)
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid board query."}
    assert client.get("/api/thread/invalid").status_code == 422
    assert client.get("/api/thread/" + "0" * 32).status_code == 404


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ("`cli.py`（`_state_dir`／`_issue_lock` 付近）", 200),
        ("Use `start`/`stop`.", 200),
        ("保存先：`／資料/x`", 503),
        ("```text\n/ `reports`/`plan` draft.txt\n```", 503),
        ("`` / `reports`/`plan` draft.txt ``", 503),
        ("Use `a`/`b`/file", 503),
        ("Use `a`/`b`.txt", 503),
    ],
    ids=[
        "legacy-identifier-separator",
        "sentence-ending",
        "private-path",
        "fenced-path",
        "long-span-path",
        "attached-path",
        "attached-extension",
    ],
)
def test_saved_post_is_checked_before_web_publication(
    world: World, client: TestClient, body: str, status: int
) -> None:
    other = world.post()
    saved_id = "1" * 32
    # Model an already saved row, independent of today's write validation.
    with world.store.transaction() as connection:
        connection.execute(
            """INSERT INTO posts (
                   id, created_at, sender_assignment_id, sender_name, sender_repo,
                   sender_parent, kind, broadcast, subject, body, thread_id
               )
               SELECT ?, created_at, sender_assignment_id, sender_name, sender_repo,
                      sender_parent, 'info', 0, 'Saved post', ?, ?
               FROM posts WHERE id=?""",
            (saved_id, body, saved_id, other["id"]),
        )

    changes = client.get("/api/changes", params={"refresh_roster": "true"})
    thread = client.get(f"/api/thread/{saved_id}")
    assert changes.status_code == thread.status_code == status
    if status == 503:
        assert (
            changes.json()
            == thread.json()
            == {
                "detail": "Board data unavailable or inconsistent; check the local configuration."
            }
        )
        return

    posts = {post["id"]: post["body"] for post in changes.json()["posts"]}
    assert posts == {saved_id: body, other["id"]: other["body"]}
    assert changes.json()["agents"]
    assert [(post["id"], post["body"]) for post in thread.json()["posts"]] == [
        (saved_id, body)
    ]


def test_private_sources_and_corrupt_database_never_leak_or_become_empty(
    world: World, client: TestClient, web: SimpleNamespace
) -> None:
    world.post()
    for url in ("/api/changes", "/"):
        response = client.get(url)
        private_output_absent(response.text, world.env())
        assert "board-owner-" not in response.text
        assert str(world.store.path) not in response.text
    with world.store.transaction() as connection:
        connection.execute(
            "UPDATE name_assignments SET identifier=? WHERE parent=1",
            ("/private/runtime.sock",),
        )
    rejected = client.get("/api/changes")
    assert rejected.status_code == 503
    assert "runtime.sock" not in rejected.text
    with world.store.transaction() as connection:
        connection.execute("UPDATE name_assignments SET identifier=NULL")
        connection.execute("PRAGMA user_version=999")
    before = world.store.path.read_bytes()
    assert client.get("/api/changes").status_code == 503
    assert world.store.path.read_bytes() == before


def test_web_binds_only_loopback_and_cli_imports_web_lazily(
    world: World,
    web: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uvicorn = importlib.import_module("uvicorn")
    resident = importlib.import_module("runtime.resident")
    errors = importlib.import_module("board.errors")
    # A generation launch, so the handover watcher runs (development launches
    # never hand over); moving ``active`` is what tl-runtime update does.
    home = tmp_path / "tl-runtime"
    home.mkdir()
    old, new = "000001-aaaaaaaaaaaa", "000002-bbbbbbbbbbbb"

    def activate(generation: str) -> None:
        (home / "active.next").symlink_to(f"generations/{generation}")
        (home / "active.next").replace(home / "active")

    activate(old)
    monkeypatch.setenv("TL_RUNTIME_HOME", str(home))
    monkeypatch.setenv("TL_RUNTIME_GENERATION", old)
    monkeypatch.setenv("TL_RUNTIME_SOURCE_SHA", "a" * 40)
    monkeypatch.delenv("TL_RUNTIME_GENERATION_FD", raising=False)
    monkeypatch.setattr(web.app, "HANDOVER_POLL_SECONDS", 0.01)
    env = world.env()
    lock = web.app.state_root(env) / "board/web.lock"
    served: list[dict[str, Any]] = []

    class Config:
        def __init__(self, app: Any, **options: Any) -> None:
            self.app = app
            self.options = options

    class Server:
        """Stands in for uvicorn's server: no port is opened."""

        def __init__(self, config: Config) -> None:
            self.config = config
            self.should_exit = False

        def run(self) -> None:
            served.append(
                {"app": type(self.config.app).__name__, **self.config.options}
            )
            # serve() holds the single-owner lock while it serves.
            with resident.single_owner(lock) as free:
                assert not free
            with pytest.raises(errors.BoardError, match="another board web resident"):
                web.app.serve(env)
            # A new active generation: the watcher drains this server.
            assert not self.should_exit
            activate(new)
            while not self.should_exit:
                time.sleep(0.01)

    def run(*args: object, **kwargs: object) -> None:
        raise AssertionError("serve() starts uvicorn.Server, not uvicorn.run")

    monkeypatch.setattr(uvicorn, "Config", Config)
    monkeypatch.setattr(uvicorn, "Server", Server)
    monkeypatch.setattr(uvicorn, "run", run)
    with time_limit(20):
        assert web.app.serve(env) == 0
        activate(old)
        assert web.app.serve(env, port=8791) == 0
    assert served == [
        {"app": "FastAPI", "host": "127.0.0.1", "port": 8790, "access_log": False},
        {"app": "FastAPI", "host": "127.0.0.1", "port": 8791, "access_log": False},
    ]
    # The lock ends with the resident, so a restarted unit can serve.
    with resident.single_owner(lock) as free:
        assert free
    code = """
import builtins, runpy, sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'fastapi', 'starlette', 'uvicorn'}:
        raise AssertionError('Core CLI imported web dependencies')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
sys.argv = ['board', 'agents']
runpy.run_module('board', run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=world.env(),
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert len(json.loads(result.stdout)["agents"]) == 3
    cli = importlib.import_module("board.__main__")
    assert cli.main(["web", "--port", "0"]) == 2
    assert cli.main(["web", "--port", "65536"]) == 2
    assert cli.main(["web", "--host", "0.0.0.0"]) == 2


def write_headers(client: TestClient) -> dict[str, str]:
    page = client.get("/")
    token = page.headers["x-csrf-token"]
    assert f'<meta name="board-csrf-token" content="{token}">' in page.text
    return {"Origin": str(client.base_url).rstrip("/"), "X-CSRF-Token": token}


def saved_rows(world: World) -> dict[str, list[tuple[Any, ...]]]:
    with world.store.read() as connection:
        return {
            name: connection.execute(f"SELECT * FROM {name}").fetchall()
            for name in (
                "posts",
                "recipients",
                "deliveries",
                "reactions",
                "name_assignments",
                "question_details",
            )
        }


def test_all_parent_questions_and_web_answer_close_only_the_target(
    world: World, client: TestClient
) -> None:
    w = world
    oldest = w.question_for_human(
        to=["human", w.assignments[3].name], subject="以前の質問"
    )
    w.board.messages.ack(w.env(3), post_id=oldest["id"], state="accepted")
    inactive = w.board.messages.ask_human(
        w.env(3),
        subject="引継ぎ中",
        operation="追加するか",
        options="現状維持",
        while_waiting="比較条件を確認する",
    )["post"]
    w.change(3, status="handoff_pending")
    w.post(to=["human"], kind="request", subject="人間への依頼")

    posts = []
    for parent, subject in ((2, "受入条件の変更"), (1, "入力の削除")):
        result = run_board(
            w.env(parent),
            "question",
            "--subject",
            subject,
            "--operation",
            "回答後に受入条件を確定する",
            "--options",
            f"A 現行を維持（推奨）。B は @{w.assignments[4].name} に相談",
            "--while-waiting",
            "合意済みテストを実行する",
        )
        assert result.returncode == 0, result.stderr
        post = json.loads(result.stdout)["post"]
        assert [(r["name"], r["delivery_state"]) for r in post["recipients"]] == [
            ("human", "available")
        ]
        assert post.get("question_details") == {
            "operation": "回答後に受入条件を確定する",
            "options": f"A 現行を維持（推奨）。B は @{w.assignments[4].name} に相談",
            "while_waiting": "合意済みテストを実行する",
        }
        assert post["body"] == ""
        posts.append(post)
    assert {bell.post_id for bell in w.fake.calls} == {oldest["id"]}

    before = saved_rows(w)
    listing = run_board(w.labels.env, "questions")
    assert listing.returncode == 0, listing.stderr
    questions = json.loads(listing.stdout)["questions"]
    expected = [oldest, *posts]
    assert [q["id"] for q in questions] == [post["id"] for post in expected]
    assert [q["sender"]["parent"] for q in questions] == [1, 2, 1]
    assert [q["subject"] for q in questions] == [post["subject"] for post in expected]
    public_output = listing.stdout
    for parent in (1, 2, 3):
        private_output_absent(public_output, w.env(parent))
    ages = [q["age_seconds"] for q in questions]
    assert ages == sorted(ages, reverse=True) and ages[0] > ages[-1] >= 0
    pending = importlib.import_module("board.questions").pending
    observed = datetime.fromisoformat(posts[-1]["created_at"]) + timedelta(seconds=3671)
    assert pending(w.labels.env, now=observed)["questions"][-1]["age_seconds"] == 3671
    url = "/api/changes"
    params = {
        "include_questions": "true",
        "name": w.assignments[1].name,
        "direction": "sent",
    }
    selected = client.get(url, params=params).json()
    assert [q["id"] for q in selected["questions"]] == [q["id"] for q in questions]
    assert "questions" not in client.get(url).json()
    assert saved_rows(w) == before

    question_id = posts[0]["id"]
    response = client.post(
        f"/api/posts/{question_id}/replies",
        headers=write_headers(client),
        json={"body": "Aで進めてください。"},
    )
    assert response.status_code == 200, response.text
    answer = response.json()["post"]
    assert answer["resolves"] == question_id
    w.assert_delivered(answer, [2])
    bell = w.fake.calls[-1]
    assert bell.sender_name == "human" and bell.owner_session == "codex:board-owner-2"
    assert answer["id"] in bell.bell
    with pytest.raises(w.board.errors.BoardError, match="sender or recipient"):
        w.board.messages.read(w.env(1), answer["id"])
    read = w.board.messages.read(w.env(2), answer["id"])
    assert read["post"]["body"] == "Aで進めてください。"
    root, saved_answer = client.get(f"/api/thread/{question_id}").json()["posts"]
    assert root["recipients"][0]["response_state"] == "answered"
    assert root["recipients"][0]["responded_at"] == saved_answer["created_at"]
    remaining = client.get(url, params={**params, "cursor": selected["cursor"]}).json()
    assert [q["id"] for q in remaining["questions"]] == [oldest["id"], posts[1]["id"]]
    assert client.get(f"/api/thread/{inactive['id']}").status_code == 200


def test_human_answer_survives_failed_bell_and_rejects_duplicate(
    world: World, client: TestClient
) -> None:
    root = world.question_for_human()
    world.fake.accepting = False
    url = f"/api/posts/{root['id']}/replies"
    headers = write_headers(client)
    first = client.post(url, headers=headers, json={"body": "承認します。"}).json()[
        "post"
    ]
    assert first["resolves"] == root["id"]
    recipient = first["recipients"][0]
    assert recipient["delivery_state"] == "delivery_failed"
    assert recipient["delivery_reason"] == "receiver_not_accepting"
    assert client.get("/api/changes?include_questions=true").json()["questions"] == []
    assert (
        world.board.messages.inbox(world.env(), unread=True)["posts"][0]["id"]
        == first["id"]
    )

    before = saved_rows(world)
    later = client.post(url, headers=headers, json={"body": "補足します。"})
    assert later.status_code == 409
    assert saved_rows(world) == before
    assert len(world.fake.calls) == 1
    thread = client.get(f"/api/thread/{root['id']}").json()["posts"]
    assert thread[1]["resolves"] == root["id"]
    assert thread[0]["recipients"][0]["responded_at"] == first["created_at"]


def test_simultaneous_web_answers_save_and_deliver_one_reply(
    world: World, client: TestClient
) -> None:
    question = world.question_for_human()
    url = f"/api/posts/{question['id']}/replies"
    headers = write_headers(client)
    start = Barrier(2)

    def answer(body: str) -> int:
        start.wait(timeout=5)
        return int(client.post(url, headers=headers, json={"body": body}).status_code)

    with time_limit(10), ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(answer, ("Aで進めます。", "Bを選びます。"))) == [
            200,
            409,
        ]
    root, reply = client.get(f"/api/thread/{question['id']}").json()["posts"]
    assert root["recipients"][0]["responded_at"] == reply["created_at"]
    assert reply["resolves"] == question["id"]
    assert [bell.post_id for bell in world.fake.calls] == [reply["id"]]


def test_human_posts_and_replies_reach_parent_inbox_and_fake_bells(
    world: World, client: TestClient
) -> None:
    w = world
    headers = write_headers(client)
    registry_before = w.labels.registry.read_bytes()
    response = client.post(
        "/api/posts",
        headers=headers,
        json={
            "subject": "人間からの質問",
            "body": f"宛先は@{w.assignments[2].name.lower()}です。`@{w.assignments[4].name}`は例です。",
            "kind": "question",
            "to": [w.assignments[3].name, w.assignments[2].name.upper()],
        },
    )
    assert response.status_code == 200, response.text
    root = response.json()["post"]
    assert root["sender"] == {
        "assignment_id": None,
        "name": "human",
        "repo": None,
        "parent": None,
    }
    w.assert_delivered(root, [2, 3])
    assert all(
        bell.sender_name == "human" and "None" not in bell.bell for bell in w.fake.calls
    )
    assert all(
        root["body"] not in bell.bell and root["subject"] not in bell.bell
        for bell in w.fake.calls
    )
    assert w.board.messages.inbox(w.env(2), unread=True)["posts"][0]["id"] == root["id"]
    answer = w.board.messages.reply(
        w.env(2), post_id=root["id"], body="回答します。", notifiers=w.routes
    )["post"]
    assert [row["name"] for row in answer["recipients"]] == ["human"]
    assert answer["recipients"][0]["delivery_state"] == "available"
    followup = client.post(
        f"/api/posts/{answer['id']}/replies",
        headers=headers,
        json={"body": f"@{w.assignments[3].name}も確認してください。"},
    )
    assert followup.status_code == 200, followup.text
    reply = followup.json()["post"]
    w.assert_delivered(reply, [2, 3])
    assert reply["sender"]["name"] == "human"
    assert reply["thread_id"] == root["id"] and reply["in_reply_to"] == answer["id"]
    assert client.get("/api/changes").json()["human"]["unread_count"] == 0
    thread = client.get(f"/api/thread/{root['id']}").json()["posts"]
    assert [row["id"] for row in thread] == [root["id"], answer["id"], reply["id"]]
    assert thread[1]["recipients"][0]["response_state"] == "answered"
    assert w.labels.registry.read_bytes() == registry_before
    with w.store.read() as connection:
        assert (
            connection.execute(
                "SELECT 1 FROM name_assignments WHERE lower(name)='human'"
            ).fetchall()
            == []
        )


@pytest.mark.parametrize(
    "body,to", [("@HuMaN 確認してください。", []), ("確認してください。", ["HUMAN"])]
)
def test_cli_human_recipient_unread_response_counts_and_read_api(
    world: World, client: TestClient, tmp_path: Path, body: str, to: list[str]
) -> None:
    body_file = tmp_path / "message.md"
    body_file.write_text(body, encoding="utf-8")
    initial = client.get("/api/changes").json()
    args = [
        "post",
        "--kind",
        "question",
        "--subject",
        "人間への質問",
        "--body-file",
        str(body_file),
    ]
    for name in to:
        args.extend(["--to", name])
    before = saved_rows(world)
    missing = run_board(world.env(), *args)
    assert missing.returncode == 2, "the new human question was saved without details"
    assert saved_rows(world) == before
    details = {
        "operation": "追加比較を始めるか\n選択肢と推奨\n判断の前提を確認",
        "options": "Aを推奨\n\nBの場合は翌日に開始",
        "while_waiting": "進行中のテストを実行\n  結果の整理",
    }
    for name, value in details.items():
        args.extend([f"--{name.replace('_', '-')}", value])
    result = run_board(world.env(), *args)
    assert result.returncode == 0, result.stderr
    post = json.loads(result.stdout)["post"]
    assert len(post["recipients"]) == 1
    recipient = post["recipients"][0]
    assert recipient["name"] == "human" and recipient["assignment_id"] is None
    assert recipient["repo"] is None and recipient["parent"] is None
    assert recipient["delivery_state"] == "available" and recipient["attempts"] == 0
    changed = client.get("/api/changes", params={"cursor": initial["cursor"]}).json()
    assert changed["human"]["unread_count"] == 1
    assert changed["human"]["awaiting_response_count"] == 1
    assert changed["cursor"] != initial["cursor"]
    assert [row["id"] for row in changed["posts"]] == [post["id"]]
    assert (
        client.get(
            "/api/changes", params={"name": "human", "direction": "received"}
        ).json()["posts"][0]["id"]
        == post["id"]
    )
    headers = write_headers(client)
    before = saved_rows(world)
    thread = client.get(f"/api/thread/{post['id']}")
    assert thread.status_code == 200
    saved = thread.json()["posts"][0]
    assert saved["question_details"] == details
    assert saved["body"] == body
    assert saved_rows(world) == before  # Viewing a thread still never marks it read.
    read = client.post(f"/api/posts/{post['id']}/read", headers=headers)
    assert read.status_code == 200, read.text
    receipt = read.json()["post"]["recipients"][0]
    assert receipt["read_at"] is not None and receipt["response_state"] is None
    assert receipt["delivery_state"] == "available"
    assert receipt["attention"] == {"waiting": "open", "issues": None}
    repeated = client.post(f"/api/posts/{post['id']}/read", headers=headers).json()
    assert repeated["post"]["recipients"][0]["read_at"] == receipt["read_at"]
    updated = client.get("/api/changes", params={"cursor": changed["cursor"]}).json()
    assert updated["human"]["unread_count"] == 0
    assert updated["human"]["awaiting_response_count"] == 1
    answered = client.post(
        f"/api/posts/{post['id']}/replies",
        headers=headers,
        json={"body": "確認しました。"},
    )
    assert answered.status_code == 200, answered.text
    counts = client.get("/api/changes").json()["human"]
    assert counts["unread_count"] == counts["awaiting_response_count"] == 0
    assert len(world.fake.calls) == 1 and world.fake.calls[0].parent == 1


def test_human_can_join_visible_parent_thread_and_react_without_reading_it(
    world: World, client: TestClient
) -> None:
    root = world.post()
    world.board.reactions.react(world.env(1), post_id=root["id"], emoji="+1")
    headers = write_headers(client)
    before = world.message_rows()
    bell_count = len(world.fake.calls)
    initial = client.get("/api/changes").json()
    url = f"/api/posts/{root['id']}/reactions/+1"
    added = client.put(url, headers=headers)
    assert added.status_code == 200, added.text
    reactors = added.json()["post"]["reactions"][0]["reactors"]
    assert len(reactors) == 2
    human = next(row for row in reactors if row["type"] == "human")
    assert human["assignment_id"] is None and human["name"] == "human"
    assert human["repo"] is human["parent"] is None
    assert (
        client.put(url, headers=headers).json()["post"]["reactions"][0]["reactors"]
        == reactors
    )
    changed = client.get("/api/changes", params={"cursor": initial["cursor"]}).json()
    assert changed["changed_threads"] == [root["id"]]
    assert changed["posts"] == [added.json()["post"]]
    removed = client.delete(url, headers=headers)
    assert removed.status_code == 200
    assert [
        row["type"] for row in removed.json()["post"]["reactions"][0]["reactors"]
    ] == ["parent"]
    assert client.delete(url, headers=headers).json() == removed.json()
    assert world.message_rows() == before and len(world.fake.calls) == bell_count
    reply = client.post(
        f"/api/posts/{root['id']}/replies",
        headers=headers,
        json={"body": "人間から補足します。"},
    )
    assert reply.status_code == 200, reply.text
    assert [row["parent"] for row in reply.json()["post"]["recipients"]] == [1]


@pytest.mark.parametrize(
    "method,suffix",
    [
        ("POST", ""),
        ("POST", "/replies"),
        ("POST", "/read"),
        ("PUT", "/reactions/eyes"),
        ("DELETE", "/reactions/eyes"),
    ],
)
@pytest.mark.parametrize(
    "failure",
    [
        "no_token",
        "wrong_token",
        "no_origin",
        "other_origin",
        "other_port",
        "null_origin",
        "bad_host",
        "duplicate_origin",
        "duplicate_token",
    ],
)
def test_rejected_web_writes_preserve_all_rows(
    world: World, client: TestClient, method: str, suffix: str, failure: str
) -> None:
    root = world.post()
    url = "/api/posts" + (f"/{root['id']}" + suffix if suffix else "")
    headers = write_headers(client)
    if failure == "no_token":
        del headers["X-CSRF-Token"]
    elif failure == "wrong_token":
        headers["X-CSRF-Token"] = "invalid"
    elif failure == "no_origin":
        del headers["Origin"]
    elif failure == "other_origin":
        headers["Origin"] = "http://evil.example"
    elif failure == "other_port":
        headers["Origin"] += ":8791"
    elif failure == "null_origin":
        headers["Origin"] = "null"
    elif failure == "bad_host":
        headers.update(Host="evil.example", Origin="http://evil.example")
    request_headers = list(headers.items())
    if failure == "duplicate_origin":
        request_headers.append(("Origin", headers["Origin"]))
    elif failure == "duplicate_token":
        request_headers.append(("X-CSRF-Token", headers["X-CSRF-Token"]))
    before = saved_rows(world)
    registry_before = world.labels.registry.read_bytes()
    calls = len(world.fake.calls)
    response = client.request(
        method,
        url,
        headers=request_headers,
        json={
            "kind": "info",
            "subject": "hello",
            "body": f"@{world.assignments[2].name} hello",
        },
    )
    assert response.status_code == (400 if failure == "bad_host" else 403)
    assert saved_rows(world) == before
    assert world.labels.registry.read_bytes() == registry_before
    assert len(world.fake.calls) == calls


@pytest.mark.parametrize(
    "value",
    [
        "/private/file",
        "~/secrets",
        r"C:\private\file",
        "session_id=private",
        "board-owner-2",
        "12345678-1234-1234-1234-123456789abc",
        "control\x01",
    ],
)
@pytest.mark.parametrize("field", ["subject", "body"])
def test_private_human_input_is_rejected_before_any_save(
    world: World, client: TestClient, value: str, field: str
) -> None:
    headers = write_headers(client)
    payload = {
        "kind": "info",
        "subject": "安全な件名",
        "body": f"@{world.assignments[2].name} 確認します。",
    }
    payload[field] = value
    before = saved_rows(world)
    response = client.post("/api/posts", headers=headers, json=payload)
    assert response.status_code == 503
    assert value not in response.text
    assert saved_rows(world) == before and world.fake.calls == []


def test_process_token_and_human_identity_do_not_depend_on_parent_environment(
    world: World, web: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def configured(env: dict[str, str]) -> dict[str, Any]:
        calls.append(env)
        return dict(world.routes)

    monkeypatch.setattr(web.app.notifiers, "configured", configured)
    env = {
        **world.labels.env,
        "CLAUDE_CODE_SESSION_ID": "unregistered-web-process",
        "CODEX_SESSION_ID": "ambiguous-process",
    }
    with (
        TestClient(web.app.create_app(env), base_url="http://localhost:8791") as one,
        TestClient(web.app.create_app(env), base_url="http://localhost:8791") as two,
    ):
        headers = write_headers(one)
        assert write_headers(one) == headers
        other = write_headers(two)
        assert other["X-CSRF-Token"] != headers["X-CSRF-Token"]
        payload = {
            "kind": "info",
            "subject": "Webから",
            "body": f"@{world.assignments[2].name} 確認してください。",
        }
        before = saved_rows(world)
        assert two.post("/api/posts", headers=headers, json=payload).status_code == 403
        assert saved_rows(world) == before
        response = one.post("/api/posts", headers=headers, json=payload)
        assert response.status_code == 200, response.text
        assert response.json()["post"]["sender"]["name"] == "human"
        assert len(world.fake.calls) == 1 and world.fake.calls[0].parent == 2
    assert calls == [env, env]


@pytest.mark.parametrize(
    "payload",
    [
        {"subject": "hello", "body": "hello"},
        {"kind": "info", "subject": "hello", "body": 42},
        {"kind": "info", "subject": "hello", "body": "hello", "sender": "human"},
        {"kind": "info", "subject": "hello", "body": "hello", "to": "all"},
    ],
)
def test_write_payload_validation_never_echoes_or_saves_input(
    world: World, client: TestClient, payload: dict[str, Any]
) -> None:
    before = saved_rows(world)
    response = client.post("/api/posts", headers=write_headers(client), json=payload)
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid board query."}
    assert saved_rows(world) == before


def test_human_broadcast_uses_all_active_parents_without_a_sender_session(
    world: World, client: TestClient
) -> None:
    response = client.post(
        "/api/posts",
        headers=write_headers(client),
        json={
            "kind": "info",
            "subject": "全員への連絡",
            "body": "@all 確認してください。",
        },
    )
    assert response.status_code == 200, response.text
    post = response.json()["post"]
    assert post["broadcast"] is True
    world.assert_delivered(post, [1, 2, 3])
    assert all(row["name"] != "human" for row in post["recipients"])


def test_human_receipts_reactions_and_counts_are_separate_from_parent_receipts(
    world: World, client: TestClient
) -> None:
    post = world.question_for_human(
        to=["human", world.assignments[2].name], body="@HuMaN 確認してください。"
    )
    assert [row["name"] for row in post["recipients"]] == [
        "human",
        world.assignments[2].name,
    ]
    assert [bell.parent for bell in world.fake.calls] == [2]
    headers = write_headers(client)
    before = world.message_rows()
    assert (
        client.put(
            f"/api/posts/{post['id']}/reactions/eyes", headers=headers
        ).status_code
        == 200
    )
    assert world.message_rows() == before
    human = client.get("/api/changes").json()["human"]
    assert human["unread_count"] == human["awaiting_response_count"] == 1
    read = client.post(f"/api/posts/{post['id']}/read", headers=headers).json()["post"]
    assert read["recipients"][0]["read_at"] is not None
    assert read["recipients"][1]["read_at"] is None
    world.board.messages.read(world.env(2), post["id"])
    human = client.get("/api/changes").json()["human"]
    assert human["unread_count"] == 0 and human["awaiting_response_count"] == 1
    assert len(world.fake.calls) == 1


@pytest.mark.parametrize(
    "body",
    ["@human @all 自分宛て", "`@all` の例だけ", "@Adam 未割当の名前", "/private/file"],
)
def test_invalid_human_post_or_reply_cannot_save_or_mark_the_original_read(
    world: World, client: TestClient, body: str
) -> None:
    root = world.question_for_human()
    headers = write_headers(client)
    before = saved_rows(world)
    for url, payload in (
        ("/api/posts", {"subject": "不正入力", "kind": "info", "body": body}),
        (f"/api/posts/{root['id']}/replies", {"body": body}),
    ):
        # A reply automatically has its original author as a recipient, so a
        # code-only mention is allowed there. Root posts still need a recipient.
        if "/replies" in url and body.startswith("`"):
            continue
        response = client.post(url, headers=headers, json=payload)
        assert response.status_code == 503
        assert saved_rows(world) == before
    assert world.fake.calls == []


@pytest.mark.parametrize(
    "suffix,allowed",
    [
        ("", "POST"),
        ("/replies", "POST"),
        ("/read", "POST"),
        ("/reactions/eyes", "DELETE, PUT"),
    ],
)
def test_write_paths_only_accept_their_declared_methods(
    world: World, client: TestClient, suffix: str, allowed: str
) -> None:
    root = world.post()
    url = "/api/posts" + (f"/{root['id']}" + suffix if suffix else "")
    headers = write_headers(client)
    before = saved_rows(world)
    for method in ("GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS", "TRACE"):
        if method in allowed.split(", "):
            continue
        response = client.request(method, url, headers=headers)
        assert response.status_code == 405
        assert response.headers["allow"] == allowed
    assert saved_rows(world) == before


def test_web_writes_do_not_initialize_or_migrate_a_database(
    world: World, client: TestClient
) -> None:
    headers = write_headers(client)
    payload = {
        "subject": "hello",
        "kind": "info",
        "body": f"@{world.assignments[2].name} hello",
    }
    with world.store.transaction() as connection:
        connection.execute("PRAGMA user_version=4")
    assert client.post("/api/posts", headers=headers, json=payload).status_code == 503
    with sqlite3.connect(world.store.path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 4
        assert connection.execute("SELECT COUNT(*) FROM posts").fetchone()[0] == 0
    world.store.path.unlink()
    assert client.post("/api/posts", headers=headers, json=payload).status_code == 503
    assert not world.store.path.exists() and world.fake.calls == []


@pytest.mark.parametrize("old_version", [5, 6])
def test_shared_board_web_requires_runtime_activation_and_keeps_legacy_questions(
    parent_env: ParentEnv,
    board: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    old_version: int,
) -> None:
    store = board.storage.Store(board.storage.directory(parent_env.env))
    store.directory.mkdir(parents=True)
    post_id = "1234" * 8
    with sqlite3.connect(store.path) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        for migration in board.storage.MIGRATIONS[:old_version]:
            migration(connection)
        connection.execute(f"PRAGMA user_version={old_version}")
        assignment = board.names.ensure_name(connection, "o/r", 1, "開発", now=NOW)
        connection.execute(
            "INSERT INTO posts VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                post_id,
                board.names.timestamp(NOW),
                assignment.id,
                assignment.name,
                "o/r",
                1,
                "question",
                0,
                "切替前の投稿",
                "共有DBの履歴。",
                None,
                post_id,
            ),
        )
        connection.execute(
            "INSERT INTO recipients(post_id,name) VALUES (?, 'human')", (post_id,)
        )
        connection.execute(
            "INSERT INTO deliveries(post_id,idempotency_key,state) VALUES (?, 'legacy-delivery', 'available')",
            (post_id,),
        )

    create_app = importlib.import_module("board.web").create_app
    with pytest.raises(
        board.errors.BoardError, match="requires migration during runtime activation"
    ):
        create_app(parent_env.env)
    register = parent_env.cli("register", ok=None)
    assert register.returncode == 1
    assert json.loads(register.stdout)["board_sync"]["status"] == "error"
    assert "requires migration during runtime activation" in register.stdout
    with sqlite3.connect(store.path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (old_version,)

    store.migrate_existing()
    result = json.loads(parent_env.cli("register").stdout)
    assert result["board_sync"]["status"] == "retained"
    with sqlite3.connect(store.path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (7,)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    with TestClient(create_app(parent_env.env), base_url="http://127.0.0.1") as client:
        current = client.get("/api/changes?include_questions=true")
        assert current.status_code == 200
        payload = current.json()
        assert [post["id"] for post in payload["posts"]] == [post_id]
        assert [post["id"] for post in payload["questions"]] == [post_id]
        assert payload["posts"][0]["body"] == "共有DBの履歴。"
        assert "question_details" not in payload["posts"][0]
        assert payload["posts"][0]["attention"] == {"waiting": "open", "issues": None}
        # An older process still using the same state rejects the newer schema.
        with monkeypatch.context() as old:
            old.setattr(board.storage, "SCHEMA_VERSION", old_version)
            with (
                pytest.raises(
                    board.errors.BoardError, match="unknown board schema version"
                ),
                store.read(),
            ):
                pass
            assert client.get("/api/changes").status_code == 503


def test_browser_human_conversation_workflow(
    world: World,
    web: SimpleNamespace,
    tmp_path: Path,
    execution: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Optional real Chromium check; enable with Playwright on NODE_PATH."""
    import os
    import socket
    import threading
    import time

    import uvicorn

    available = subprocess.run(
        ["node", "-e", "require.resolve('playwright')"],
        capture_output=True,
        check=False,
        timeout=15,
    )
    if available.returncode:
        unavailable = (
            pytest.fail if os.environ.get("CI_REQUIRE_BROWSER") == "1" else pytest.skip
        )
        unavailable("Install the optional Playwright package and set NODE_PATH")
    runtime = world.labels.read()
    runtime["panes"]["w1:board-1"].update(
        agent_status="working",
        terminal_title_stripped="子の進行管理",
        agent_session={"kind": "id", "agent": "claude", "value": "board-owner-1"},
    )
    runtime["panes"]["w1:board-2"]["agent_status"] = "blocked"
    del runtime["panes"]["w1:p1"]["cwd"]
    runtime["panes"]["w1:p2"].update(
        agent_status="idle",
        terminal_title_stripped="端末の操作確認",
        agent_session={"kind": "id", "value": "browser-unregistered"},
    )
    world.labels.write(runtime)
    now = datetime.now(UTC)
    when = now.isoformat()
    execution.live_clock = True
    parent = execution.snapshot["parents"][0]
    titles = (
        "収集処理の回帰テスト",
        "画面の構成案を確認",
        "学習ジョブの結果を確認",
        "再開条件の確認",
        "取得結果の比較",
        "スクリーンショットの準備",
        "READMEの記述を更新",
        "旧記録の対応を確認",
    )
    actions = {
        11: "pytestで収集処理の回帰テストを実行しています。",
        13: "学習ジョブのログで終了理由を確認しました。",
        14: "先行PRの確認が終わるまで待機します。",
    }
    for child, title in zip(parent["children"], titles, strict=True):
        child["title"]["text"] = title
        child["title"]["status"] = "visible"
        child["title"]["source"] = "parent_registry.task"
        child["observed_at"] = when
        child["last_activity_at"] = (now - timedelta(minutes=2)).isoformat()
        child["summary"]["message"]["received_at"] = child["last_activity_at"]
        child["summary"]["action"]["received_at"] = child["last_activity_at"]
        if child["child"] in actions:
            child["summary"]["message"]["text"] = actions[child["child"]]
            child["summary"]["action"]["text"] = actions[child["child"]]
    running = parent["children"][0]
    running["run"]["started_at"] = (now - timedelta(minutes=12)).isoformat()
    steps = running["summary"]["messages"]
    for step in steps:
        if step["received_at"]:
            step["received_at"] = when
    start = steps[0]
    steps[:0] = [
        {
            **start,
            "received_at": (now - timedelta(minutes=minutes)).isoformat(),
            "text": message,
        }
        for minutes, message in (
            (12, "変更対象のテストとREADMEを確認します。"),
            (10, "親と子それぞれの表示状態をテスト用データに揃えました。"),
            (8, "親の作業状態が10秒更新で追従することを確認します。"),
            (6, "取得が遅い間は直前の一覧と最終更新時刻を保持します。"),
            (4, "画面幅を変えて一覧と詳細を開きます。"),
        )
    ]
    stalled = deepcopy(running)
    stalled.update(child=20, updates_stalled=True)
    stalled["title"]["text"] = "結果の受信を確認"
    stalled["last_activity_at"] = (now - timedelta(minutes=7)).isoformat()
    stalled["summary"]["message"]["text"] = "取得結果の確認を始めます。"
    stalled["summary"]["message"]["received_at"] = stalled["last_activity_at"]
    stalled["summary"]["messages"] = [stalled["summary"]["message"]]
    stalled["summary"]["action"].update(
        text=stalled["summary"]["message"]["text"],
        received_at=stalled["last_activity_at"],
    )
    failed = parent["children"].pop(2)
    failed_action = {
        **failed["summary"]["message"],
        "text": "- 学習ジョブの**終了理由**をログで確認しました。",
    }
    failed["summary"]["message"] = {
        **failed_action,
        "status": "hidden",
        "text": None,
        "received_at": when,
    }
    failed["summary"]["messages"] = [failed_action, failed["summary"]["message"]]
    failed["summary"]["action"].update(
        text="学習ジョブの終了理由をログで確認しました。",
        received_at=failed_action["received_at"],
        hidden_after=1,
    )
    failed["last_activity_at"] = when
    archived = parent["children"].pop()
    parent["children"].append(stalled)
    execution.snapshot["parents"].extend(
        [
            {**parent, "parent": 2, "children": [failed, archived]},
            {**parent, "parent": 3, "children": []},
        ]
    )
    transcripts = {
        "board-owner-1": (
            "claude",
            "## 確認状況\n\n> - 一覧の**表示**と子の状態判定を確認しています。"
            "詳細を開いた際のスクロールとキーボード操作を確認し、更新後の表示をテストしています。"
            "\n\n| 確認項目 | 状況 |",
        ),
        "board-owner-2": ("codex", "学習結果の確認を依頼しました。"),
        "board-owner-3": ("claude", "次のレビュー依頼を待っています。"),
        "browser-unregistered": ("codex", "操作テストを終えました。"),
    }
    for session_id, (engine, action) in transcripts.items():
        event = (
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "text", "text": action},
                        {"type": "thinking", "thinking": "次の確認項目を整理する"},
                    ],
                },
            }
            if engine == "claude"
            else {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": action}],
                },
            }
        )
        records = [{**event, "timestamp": when}]
        if session_id == "board-owner-1":
            records.append(
                {
                    "type": "assistant",
                    "timestamp": (now + timedelta(seconds=1)).isoformat(),
                    "message": {
                        "content": [{"type": "text", "text": f"最新のメモ {tmp_path}"}]
                    },
                }
            )
        (tmp_path / f"{session_id}.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records)
        )
    monkeypatch.setattr(
        execution.api.runtime,
        "_transcript_path",
        lambda engine, session_id, env: tmp_path / f"{session_id}.jsonl",
    )
    with world.store.transaction() as connection:
        connection.executemany(
            "UPDATE name_assignments SET identifier=? WHERE repo='o/r' AND parent=?",
            [("掲示板の実況表示", 1), ("ボール学習の評価", 2), ("Web表示の改善", 3)],
        )
    root = world.question_for_human(
        to=["human", world.assignments[2].name],
        body='@human <img src=x onerror="alert(1)"> を文字として表示',
    )
    world.board.messages.reply(
        world.env(2),
        post_id=root["id"],
        body="元の質問を確認しました。",
        notifiers=world.routes,
    )
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            web.app.create_app(world.env(), notification_routes=world.routes),
            log_level="error",
            access_log=False,
        )
    )
    worker = threading.Thread(
        target=server.run, kwargs={"sockets": [sock]}, daemon=True
    )
    worker.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started and worker.is_alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.started
        result = subprocess.run(
            ["node", str(Path(__file__).with_name("board_browser.cjs"))],
            input=json.dumps(
                {
                    "url": f"http://127.0.0.1:{port}",
                    "rootId": root["id"],
                    "body": root["body"],
                    "sender": world.assignments[1].name,
                    "recipient": world.assignments[2].name,
                }
            ),
            env={**os.environ, "XDG_STATE_HOME": str(tmp_path / "browser-state")},
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    finally:
        server.should_exit = True
        worker.join(timeout=10)
        sock.close()
        assert not worker.is_alive()
