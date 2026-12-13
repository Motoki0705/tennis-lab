"""tl lead start / shown / status / finish on the real assignment registry.

Design (tests/README.md):

* Contract: a lead takes any open issue, whatever its labels or body; the
  registry that the board reads then names the lead; ``finish`` releases it; a
  refusal by the registry stays a refusal and keeps the registry's answer;
  ``shown`` makes the time to the first real thing readable from ``status``.
* Regressions to catch: a role label or a body format becoming a precondition
  again; a refused or half-applied registration reported as started; the first
  start time lost when the same lead starts again.
* Layer: e2e. The lead entry, the registry CLI it forwards to and the native
  registry are real; GitHub is the fake ``gh`` of the parent fixture.
* Reused: ``parent_env`` (isolated state, repository, fake ``gh``).
* Cost: 5 cases of 3 to 6 CLI launches. One registry launch takes 2 to 4 s, so a
  case takes 5 to 10 s, above the 5 s guideline; the launches are the contract
  under test and cannot be shared between cases.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

from tests.e2e.agents_ops.test_parent_session import ParentEnv
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env


def launch(
    p: ParentEnv, *args: str, extra: dict[str, str] | None = None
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
    p: ParentEnv, *args: str, code: int = 0, extra: dict[str, str] | None = None
) -> dict[str, Any]:
    done = launch(p, *args, extra=extra)
    assert done.returncode == code, done.stdout + done.stderr
    value = json.loads(done.stdout)
    assert isinstance(value, dict)
    return value


def plain_issue(p: ParentEnv, number: int = 1) -> None:
    """An ordinary issue: no role label, a free-form body, no sub-issues."""
    state = p.state()
    state["issues"][str(number)].update(
        title="ボール検出の誤検出を減らす",
        body="夜間の照明で誤検出が増える。原因を調べて直したい。",
        labels=[{"name": "enhancement"}],
    )
    p.save(state)


def test_any_open_issue_is_started_shown_and_finished(parent_env: ParentEnv) -> None:
    p = parent_env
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

    finished = lead(p, "finish", "1", "--repo", "o/r", "--note-file", p.note())
    assert finished["status"] == "finished"
    assert lead(p, "status", "1", "--repo", "o/r")["finished_at"] is not None


def test_finished_issue_is_taken_over_explicitly_by_the_next_session(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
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


def test_closed_issue_is_refused_with_the_registry_answer(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    state = p.state()
    state["issues"]["1"].update(state="closed", state_reason="completed")
    p.save(state)

    refused = lead(p, "start", "1", "--repo", "o/r", "--summary", "閉じたIssue", code=2)

    assert refused["status"] == "refused"
    assert refused["reason"] == "assignment_refused"
    assert refused["registry"]["applied"] == "none"
    assert lead(p, "status", "1", "--repo", "o/r", code=2)["reason"] == "not_started"


def test_issue_owned_by_another_session_is_refused(parent_env: ParentEnv) -> None:
    p = parent_env
    plain_issue(p)
    lead(p, "start", "1", "--repo", "o/r", "--summary", "先の担当")

    other = {"CLAUDE_CODE_SESSION_ID": "private-session-b-unique"}
    refused = lead(
        p, "start", "1", "--repo", "o/r", "--summary", "後の担当", code=2, extra=other
    )

    assert refused["reason"] == "assignment_refused"
    assert refused["registry"]["applied"] == "none"


def test_handoff_moves_the_issue_to_the_accepting_session(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    plain_issue(p)
    lead(p, "start", "1", "--repo", "o/r", "--summary", "引継ぎ前")
    note = p.note("ここまでの成果と、次にやること。")

    pending = lead(p, "handoff", "1", "--repo", "o/r", "--note-file", note)
    assert pending["status"] == "handoff_pending"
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
