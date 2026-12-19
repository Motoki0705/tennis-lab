"""tl lead start / shown / status / finish on the real assignment registry.

Exercise real local locks, the shared board and publication-free ownership.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.support.agents_ops.lead_env import LeadEnv
from tests.support.agents_ops.lead_env import lead_env as lead_env


def launch(
    p: LeadEnv, *args: str, extra: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "lead", *args],
        cwd=p.repo,
        env={**p.env, **(extra or {})},
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )


def lead(
    p: LeadEnv, *args: str, code: int = 0, extra: dict[str, str] | None = None
) -> dict[str, Any]:
    done = launch(p, *args, extra=extra)
    assert done.returncode == code, done.stdout + done.stderr
    value = json.loads(done.stdout)
    assert isinstance(value, dict)
    return value


def plain_issue(p: LeadEnv, number: int = 1) -> None:
    """An ordinary issue: no role label, a free-form body, no sub-issues."""
    state = p.state()
    state["issues"][str(number)].update(
        title="ボール検出の誤検出を減らす",
        body="夜間の照明で誤検出が増える。原因を調べて直したい。",
        labels=[{"name": "enhancement"}],
    )
    p.save(state)


@pytest.mark.parametrize(
    ("command", "module"),
    [("board", "board.cli"), ("display", "herdr_labels.cli")],
)
def test_nested_commands_use_the_loaded_generation(
    monkeypatch: pytest.MonkeyPatch, command: str, module: str
) -> None:
    cli = importlib.import_module("lead.cli")
    calls: list[list[str]] = []

    def handler(args: list[str]) -> int:
        calls.append(args)
        return 9

    monkeypatch.setattr(importlib.import_module(module), "main", handler)
    assert cli.main([command, "--help"]) == 9
    assert calls == [["--help"]]


def test_any_open_issue_is_started_shown_and_finished(lead_env: LeadEnv) -> None:
    p = lead_env
    plain_issue(p)

    started = lead(p, "start", "1", "--repo", "o/r", "--summary", "誤検出を減らす")
    assert started["status"] == "started"
    assert started["board_name"]
    # The board's own CLI, reached through the lead entry, knows the lead by name.
    roster = launch(p, "board", "whoami")
    assert roster.returncode == 0, roster.stdout + roster.stderr
    assert started["board_name"] in roster.stdout

    before = lead(p, "status", "1", "--repo", "o/r")
    assert before["nothing_shown_for_minutes"] == 0
    assert before["workers"] == [] and before["latest_review"] is None

    lead(p, "shown", "1", "--repo", "o/r", "--what", "誤検出の比較動画")
    after = lead(p, "status", "1", "--repo", "o/r")
    assert after["first_shown_after_minutes"] == 0
    assert [item["what"] for item in after["shown"]] == ["誤検出の比較動画"]

    state = p.state()
    state["issues"]["1"].update(state="closed", state_reason="completed")
    p.save(state)
    note = "PR #8 は正式レビュー・マージ済み。"
    finished = lead(p, "finish", "1", "--repo", "o/r", "--note-file", p.note(note))
    assert finished["status"] == "finished"
    assert "applied_with_problems" not in finished
    assert all(call[call.index("--method") + 1] == "GET" for call in p.calls())
    assert p.state()["issues"]["1"]["body"] == state["issues"]["1"]["body"]
    assert lead(p, "status", "1", "--repo", "o/r")["finished_at"] is not None


def test_finished_issue_is_taken_over_explicitly_by_the_next_session(
    lead_env: LeadEnv,
) -> None:
    p = lead_env
    plain_issue(p)
    lead(p, "start", "1", "--repo", "o/r", "--summary", "最初の担当")
    lead(p, "finish", "1", "--repo", "o/r", "--note-file", p.note())
    other = {"CLAUDE_CODE_SESSION_ID": "private-session-b-unique"}

    refused = lead(
        p, "start", "1", "--repo", "o/r", "--summary", "続き", code=2, extra=other
    )
    assert refused["reason"] == "assignment_refused"
    assert "tl lead handoff 1 --accept" in refused["next"]

    accepted = lead(
        p,
        "handoff",
        "1",
        "--repo",
        "o/r",
        "--accept",
        "--summary",
        "続き",
        "--note-file",
        p.note("前の成果を確かめた。残りは評価。"),
        extra=other,
    )
    assert accepted["status"] == "accepted"
    # The takeover is a new round of work: it is timed from the takeover.
    assert lead(p, "status", "1", "--repo", "o/r", extra=other)["finished_at"] is None


def test_closed_issue_is_refused_without_local_state(
    lead_env: LeadEnv,
) -> None:
    p = lead_env
    state = p.state()
    state["issues"]["1"].update(state="closed", state_reason="completed")
    p.save(state)

    refused = lead(p, "start", "1", "--repo", "o/r", "--summary", "閉じたIssue", code=2)

    assert refused["status"] == "refused"
    assert refused["reason"] == "assignment_refused"
    assert lead(p, "status", "1", "--repo", "o/r", code=2)["reason"] == "not_started"


def test_issue_owned_by_another_session_is_refused(lead_env: LeadEnv) -> None:
    p = lead_env
    plain_issue(p)
    lead(p, "start", "1", "--repo", "o/r", "--summary", "先の担当")

    other = {"CLAUDE_CODE_SESSION_ID": "private-session-b-unique"}
    refused = lead(
        p, "start", "1", "--repo", "o/r", "--summary", "後の担当", code=2, extra=other
    )

    assert refused["reason"] == "assignment_refused"


def test_handoff_moves_the_issue_to_the_accepting_session(
    lead_env: LeadEnv,
) -> None:
    p = lead_env
    plain_issue(p)
    lead(p, "start", "1", "--repo", "o/r", "--summary", "引継ぎ前")
    original = p.state()["issues"]["1"]["body"]
    note = p.note("ここまでの成果と、次にやること。")

    pending = lead(p, "handoff", "1", "--repo", "o/r", "--note-file", note)
    assert pending["status"] == "handoff_pending"
    assert p.state()["issues"]["1"]["body"] == original
    other = {"CLAUDE_CODE_SESSION_ID": "private-session-b-unique"}
    accepted = lead(
        p,
        "handoff",
        "1",
        "--repo",
        "o/r",
        "--accept",
        "--summary",
        "引継ぎ後",
        "--note-file",
        note,
        extra=other,
    )

    assert accepted["status"] == "accepted"
    assert p.state()["issues"]["1"]["body"] == original


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("initial", ["active", "handoff_pending"])
def test_existing_assignment_keeps_history_through_cutover(
    lead_env: LeadEnv, version: int, initial: str
) -> None:
    """Existing private records have no lead.json. No bulk conversion is needed."""
    p = lead_env
    plain_issue(p)
    store = importlib.import_module("registry.state").Store(
        Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    )
    evidence = {
        "tasks": {"2": {"payload": ["保持", 12345]}},
        "reviews": [{"verdict": "kept"}],
        "unknown_field": {"opaque": True},
    }
    prior = {
        "session": "claude:" + p.env["CLAUDE_CODE_SESSION_ID"],
        "status": initial,
        "generation": 4,
        "display_summary": "旧要約",
        **evidence,
    }
    unrelated = {**prior, "session": "claude:unrelated", "status": "active"}
    with store.locked():
        store.parents["o/r#1"] = prior
        store.parents["o/r#2"] = unrelated
        store.save()
    if version == 2:
        with store.locked():
            store.migrate()
    scope = ("1", "--repo", "o/r")
    old = lead(p, "status", *scope)
    assert (old["assignment"], old["generation"], old["started_at"]) == (
        initial,
        4,
        None,
    )
    assert lead(p, "assignments")["assignments"] == [
        {"repo": "o/r", "issue": 1, "generation": 4, "status": initial}
    ]
    other = {"CLAUDE_CODE_SESSION_ID": "private-session-b-unique"}
    note = p.note("保存済み作業を確認")
    take = ("handoff", *scope, "--accept", "--summary", "新要約", "--note-file", note)
    if initial == "active":
        lead(p, *take, extra=other, code=2)
        started = lead(p, "start", *scope)
        assert lead(p, "start", *scope)["started_at"] == started["started_at"]
        assert lead(p, "status", *scope)["generation"] == 4
        lead(p, "handoff", *scope, "--note-file", note)
    lead(p, *take, extra=other)
    lead(p, *take, extra=other)
    assert lead(p, "assignments")["assignments"] == []
    assert lead(p, "status", *scope, extra=other)["generation"] == 5
    lead(p, "finish", *scope, "--note-file", note, extra=other)
    current = lead(p, "status", *scope, extra=other)
    assert current["last_note"]["action"] == "finish"
    assert current["assignment"] == "released"
    with store.snapshot():
        assert store.version == version
        assert store.parents["o/r#2"] == unrelated
        row = store.parents["o/r#1"]
        assert all(row[key] == value for key, value in evidence.items())
        assert [e["action"] for e in row["lead_notes"]].count("accept") == 1


def test_unfinished_job_prevents_recovery(lead_env: LeadEnv) -> None:
    p = lead_env
    store = importlib.import_module("registry.state").Store(
        Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    )
    job = {
        "session": "claude:other",
        "generation": 2,
        "status": "active",
        "tasks": {},
        "reviews": [],
        "dispatch": {"jobs": {"1": {"phase": "running"}}},
    }
    with store.locked():
        store.parents["o/r#1"] = job
        store.save()
    refused = lead(
        p,
        "handoff",
        "1",
        "--repo",
        "o/r",
        "--accept",
        "--recover",
        "--summary",
        "後任",
        "--note-file",
        p.note(),
        code=2,
    )
    assert "終了を確認" in refused["detail"]
    assert store.read_record("o/r#1") == job
    assert not p.calls()
    # Once the former generation has recorded termination, the same takeover
    # succeeds and archives the execution without replaying it.
    with store.locked():
        row = store.parents["o/r#1"]
        row["dispatch"]["jobs"]["1"]["phase"] = "ended"
        row["assignment_origin"] = "dispatcher"
        store.save()
    lead(
        p,
        "handoff",
        "1",
        "--repo",
        "o/r",
        "--accept",
        "--recover",
        "--summary",
        "後任",
        "--note-file",
        p.note(),
    )
    row = store.read_record("o/r#1")
    assert row["generation"] == 3 and "dispatch" not in row
    assert row["dispatch_history"] == [{"jobs": {"1": {"phase": "ended"}}}]


@pytest.mark.parametrize("failure", ["session", "record"])
def test_retry_after_ownership_commit_repairs_local_files(
    lead_env: LeadEnv, failure: str
) -> None:
    p = lead_env
    script = """
from lead import assignment,cli
from lib import state_files
import os

def failed(*args, **kwargs):
    raise OSError("test publication failure")

if os.environ["FAIL_AFTER_COMMIT"]=="session":
    state_files.PreparedStateWrite.publish=failed
else:
    assignment.write_json=failed
raise SystemExit(cli.main())
"""
    scope = ("1", "--repo", "o/r")
    start = ("start", *scope, "--summary", "再試行の検証")
    result = subprocess.run(
        [sys.executable, "-c", script, *start],
        cwd=p.repo,
        env={**p.env, "FAIL_AFTER_COMMIT": failure},
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert failure in json.loads(result.stdout)["applied_with_problems"]
    assert lead(p, "assignments")["assignments"] == [
        {"repo": "o/r", "issue": 1, "generation": 1, "status": "active"}
    ]
    fixed = lead(p, *start)
    assert "applied_with_problems" not in fixed
    after = lead(p, "status", *scope)
    assert after["started_at"] == fixed["started_at"]
    assert after["display_summary"] == "再試行の検証"
    assert after["generation"] == 1
