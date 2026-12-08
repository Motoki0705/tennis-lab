"""The public parent CLI and detached process with real git and fake HTTP/agent."""

from __future__ import annotations

import fcntl
import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from tests.e2e.agents_ops.test_parent_session import (
    FAKE_PARENT_REVIEWER,
    ParentEnv,
    review_setup,
    run_git,
)
from tests.e2e.agents_ops.test_parent_session import (
    parent_env as parent_env,
)
from tests.support.agents_ops.capacity_admission import late_capacity_runner
from tests.support.agents_ops.model_pins import REVIEW_AGENT


def prepared(p: ParentEnv, *, count: int = 1) -> tuple[list[int], Path, Path]:
    (p.repo / "AGENTS.md").write_text("# Test repository rules\n")
    run_git(p.repo, "add", "AGENTS.md")
    run_git(p.repo, "commit", "-m", "base review rules")
    numbers = review_setup(p, independent=True, pr_count=count)
    state = p.state()
    for pr in state["prs"]:
        pr.update(
            mergeable=True,
            labels=[],
            statusCheckRollup=[
                {
                    "__typename": "CheckRun",
                    "name": "Python",
                    "status": "COMPLETED",
                    "conclusion": "SUCCESS",
                }
            ],
        )
    p.save(state)
    return numbers, *fake_reviewer(p)


def fake_reviewer(p: ParentEnv) -> tuple[Path, Path]:
    fake = p.root / "reviewer"
    fake.write_text(f"#!{sys.executable}\n" + FAKE_PARENT_REVIEWER)
    fake.chmod(0o755)
    output = p.root / "review-output.json"
    output.write_text(
        json.dumps({"summary": "確認済み", "blockers": [], "minors": [], "unchecked": []})
    )
    calls = p.root / "review-calls.jsonl"
    calls.touch()
    p.env.update(
        AGENT_AUTO_MERGE="1",
        REVIEW_AGENT_CALLS=str(calls),
        REVIEW_AGENT_OUTPUT=str(output),
    )
    return fake, calls


def request(
    p: ParentEnv, numbers: list[int], fake: Path, *, parent: int | str = 1,
    instruction: str | None = None, **extra: str
) -> dict[str, Any]:
    result = p.cli(
        "review-request",
        "--prs",
        *map(str, numbers),
        *p.review_flags(),
        *(("--instruction", instruction) if instruction else ()),
        "--agent-exec",
        str(fake),
        "--wait",
        parent=str(parent),
        extra=extra,
    )
    return cast(dict[str, Any], json.loads(result.stdout))


def progression_path(p: ParentEnv, value: dict[str, Any]) -> Path:
    return (
        Path(p.env["XDG_STATE_HOME"])
        / "tennis-lab-agents/parent-sessions/progressions"
        / str(value["review_run_id"])
        / "state.json"
    )


def pending_python() -> dict[str, Any]:
    return {
        "__typename": "CheckRun",
        "name": "Python",
        "status": "IN_PROGRESS",
        "conclusion": None,
    }


def join_controller(state_file: Path) -> None:
    with state_file.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)


def run_review_controller(
    p: ParentEnv, state_file: Path, *, boundary: str
) -> subprocess.CompletedProcess[str]:
    entry = """
import os
import sys
from lib.ops_review import merge_gate_impl, progression

boundary = sys.argv[2]
if boundary == 'publication_retry':
    progression.GITHUB_RETRY_DELAYS = (0, 0)

from lib.ops_review import parent_review_impl

save = parent_review_impl.save

def interrupt(path, value):
    review = path.parent.name == 'review-1'
    if review and path.name == 'result.json' and boundary == 'result.json':
        os._exit(75)
    save(path, value)
    if review and (path.name, boundary) in {
        ('execution.json', 'execution.json'), ('result.json', 'saved_result')
    }:
        os._exit(75)

parent_review_impl.save = interrupt
sys.argv[1:] = ['--state', sys.argv[1]]
sys.exit(merge_gate_impl.main())
"""
    return subprocess.run(
        [sys.executable, "-c", entry, str(state_file), boundary],
        cwd=p.repo,
        env=p.env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def interrupt_review(p: ParentEnv, state_file: Path, *, when: str) -> None:
    process = run_review_controller(p, state_file, boundary=when)
    assert process.returncode == 75, process.stdout + process.stderr


@pytest.mark.parametrize("base", ["main", "trunk"])
def test_public_request_detached_review_merge_completion(
    parent_env: ParentEnv, base: str
) -> None:
    p = parent_env
    numbers, fake, calls = prepared(p)
    # A regular package can shadow the ops review namespace in CLI processes.
    foreign = p.repo / "review"
    foreign.mkdir()
    (foreign / "__init__.py").write_text(
        "raise RuntimeError('foreign review package loaded')\n"
    )
    if base == "trunk":
        remote = p.state()
        remote["default_branch"] = base
        for pr in remote["prs"]:
            pr["base"]["ref"] = base
            pr["base"]["repo"]["default_branch"] = base
        p.save(remote)
        run_git(p.repo, "branch", "-m", "main", base)
    focus = "移行時の既存データを重点確認する。" if base == "trunk" else None
    result = request(p, numbers, fake, instruction=focus)
    assert result["status"] == "completed", result
    # No additional parent operation was needed between request and notification.
    assert result["prs"][0]["stage"] == "completed"
    assert len(calls.read_text().splitlines()) == 1
    # The controller launches the reviewer of the frozen policy (agents.conf).
    review = json.loads(calls.read_text())
    launch = review["args"]
    assert review["context"]["instruction"] == (
        focus or "親・子の要件、PRの差分と検証結果を確認してください。"
    )
    assert launch[launch.index("--agent") + 1] == REVIEW_AGENT
    assert launch[launch.index("--profile") + 1] == "review"
    merged = [c for c in p.calls() if c[:2] == ["pr", "merge"]]
    assert len(merged) == 1 and "--match-head-commit" in merged[0]
    assert p.state()["issues"]["10"]["state_reason"] == "completed"
    before = calls.read_bytes()
    status = json.loads(
        p.cli("merge-status", extra={"CLAUDE_CODE_SESSION_ID": ""}).stdout
    )
    assert status["status"] == "completed"
    assert calls.read_bytes() == before
    assert len([c for c in p.comments(100) if "broad_review" in c["body"]]) == 1


@pytest.mark.parametrize("minor_only", [False, True])
def test_ready_request_reviews_and_merges_without_waiting_for_ci(
    parent_env: ParentEnv, minor_only: bool,
) -> None:
    p = parent_env
    numbers, fake, calls = prepared(p)
    minor = {"prs": numbers, "title": "説明を短くする", "detail": "同じ説明が二箇所にある。"}
    if minor_only:
        Path(p.env["REVIEW_AGENT_OUTPUT"]).write_text(
            json.dumps({
                "summary": "確認済み",
                "blockers": [],
                "minors": [minor],
                "unchecked": ["任意の追加計測は未実施。"],
            })
        )
    remote = p.state()
    (pr,) = remote["prs"]
    pr["statusCheckRollup"] = [pending_python()]
    p.save(remote)
    head = pr["head"]["sha"]
    inspected = json.loads(p.cli("review-inspect", "--prs", str(numbers[0])).stdout)
    assert inspected["review_candidates"] == numbers
    assert inspected["prs"][0]["draft"] is False
    assert "excluded_reason" not in inspected["prs"][0]

    result = request(p, numbers, fake)
    assert result["status"] == "completed", result
    (line,) = calls.read_text().splitlines()
    launched = json.loads(line)
    assert launched["args"][launched["args"].index("--mode") + 1] == "read-only"
    assert launched["context"]["prs"][0]["pr"]["statusCheckRollup"] == [
        pending_python()
    ]
    assert launched["context"]["prs"][0]["pr"]["head"]["sha"] == head
    assert "change-0.txt" in launched["files"][str(numbers[0])]
    assert "+new 0" in launched["diffs"][str(numbers[0])]

    saved = json.loads(progression_path(p, result).read_text())
    assert saved["review"]["stage"] == "accepted"
    assert saved["decisions"] == []
    assert [event["kind"] for event in result["events"]] == ["completed"]
    assert saved["review"]["result"]["minors"] == ([minor] if minor_only else [])
    (comment,) = p.comments(numbers[0])
    if minor_only:
        assert "\n### Minor\n\n- 説明を短くする" in comment["body"]
        assert "\n### 未確認\n\n- 任意の追加計測は未実施。" in comment["body"]
    else:
        assert "\n### Minor" not in comment["body"]
    (merged,) = result["prs"]
    assert merged["stage"] == "completed" and merged["merge_head"] == head


@pytest.mark.parametrize(
    ("draft", "reason", "message"),
    [
        (True, "draft", "Mark it ready for review"),
        (None, "draft_status_unknown", "draft status is unavailable"),
    ],
)
def test_review_inspect_and_request_explain_draft_exclusion(
    parent_env: ParentEnv, draft: bool | None, reason: str, message: str
) -> None:
    p = parent_env
    (number,), fake, calls = prepared(p)
    remote = p.state()
    remote["prs"][0]["draft"] = draft
    p.save(remote)
    inspected = json.loads(p.cli("review-inspect", "--prs", str(number)).stdout)
    assert inspected["review_candidates"] == []
    (item,) = inspected["prs"]
    assert item["draft"] is draft
    assert item["excluded_reason"] == reason

    rejected = p.cli(
        "review-request",
        "--prs",
        str(number),
        *p.review_flags(),
        "--instruction",
        "受入条件を確認する。",
        "--agent-exec",
        str(fake),
        ok=False,
    )
    assert rejected.returncode == 2
    assert f"PR #{number}" in rejected.stderr and message in rejected.stderr
    assert calls.read_text() == ""
    assert p.state()["prs"][0]["draft"] is draft
    assert p.state()["issues"]["10"]["body"] == remote["issues"]["10"]["body"]


@pytest.mark.parametrize(
    ("review", "message"),
    [
        ({"schema_version": 99}, "unknown or malformed saved review request"),
        (
            {"schema_version": 2, "authorization": {"generation": 1}},
            "malformed execution authorization",
        ),
    ],
    ids=["unknown-schema", "invalid-authorization"],
)
def test_review_request_refuses_invalid_saved_peer_review(
    parent_env: ParentEnv, review: dict[str, Any], message: str
) -> None:
    p = parent_env
    (number,), fake, calls = prepared(p)
    p.cli("state-migrate")
    directory = Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    state = importlib.import_module("parent.state")
    key = "o/r#2"
    peer: dict[str, Any] = {
        "session": "codex:peer",
        "status": "active",
        "generation": 1,
        "tasks": {},
        "reviews": [],
    }
    with state.Store(directory).locked() as store:
        store.parents[key] = peer
        store.save()
    peer["reviews"].append({"request": {**review, "prs": [{"number": number}]}})
    path = directory / "parents" / (state.digest(key) + ".json")
    state.Store.write_json(path, peer)
    index = directory / "registry.json"
    before = (index.read_bytes(), path.read_bytes())

    rejected = p.cli(
        "review-request",
        "--prs",
        str(number),
        *p.review_flags(),
        "--instruction",
        "受入条件を確認する。",
        "--agent-exec",
        str(fake),
        "--wait",
        ok=False,
    )
    assert rejected.returncode == 2
    assert "registry_format: " + message in rejected.stderr
    assert not list((directory / "progressions").glob("*/state.json"))
    assert not calls.read_bytes()
    assert (index.read_bytes(), path.read_bytes()) == before


def test_public_blocker_receipt_handoff_hold_and_withdraw(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    numbers, fake, calls = prepared(p)
    Path(p.env["REVIEW_AGENT_OUTPUT"]).write_text(
        json.dumps(
            {
                "summary": "修正が必要",
                "blockers": [
                    {
                        "prs": [999, *numbers, 999],
                        "title": "誤動作",
                        "trigger": "HEADを更新して受入を実行する。",
                        "failure": "検証していない版を警告なしで受理する。",
                        "detail": "修正して確認する。",
                    }
                ],
                "minors": [
                    {"prs": numbers, "title": "整理候補", "detail": "将来の読みやすさのため。"}
                ],
                "unchecked": ["任意のローカル計測は未実施。"],
            }
        )
    )
    result = request(p, numbers, fake)
    assert result["status"] == "parent_wait"
    path = progression_path(p, result)
    join_controller(path)
    run = result["review_run_id"]
    registry = path.parents[2] / "registry.json"
    before = registry.read_bytes(), path.read_bytes()
    status = json.loads(p.cli("merge-status", "--run-id", run).stdout)
    (target,) = status["prs"]
    assert target["stage"] == "parent_wait"
    assert target["resume_stage"] == "blocker_wait"
    (notice,) = status["progression_notifications"]
    assert notice["kind"] == "parent_wait" and notice["acknowledged"] is False
    assert notice["reason"] == "blocker_creator_missing"
    assert notice["delivery"]["state"] == "route_unavailable"
    assert json.loads(p.cli("status").stdout)["progression_notifications"] == [notice]
    assert (registry.read_bytes(), path.read_bytes()) == before
    (finding,) = status["review"]["result"]["blockers"]
    assert [entry["title"] for entry in status["review"]["result"]["minors"]] == ["整理候補"]
    assert status["review"]["result"]["unchecked"] == ["任意のローカル計測は未実施。"]
    assert finding["prs"] == numbers and finding["related_prs"] == [999]
    assert finding["trigger"] == "HEADを更新して受入を実行する。"
    assert finding["failure"] == "検証していない版を警告なしで受理する。"
    saved = json.loads(
        (progression_path(p, result).parent / "review-1/result.json").read_text()
    )
    assert saved["blockers"] == [finding]
    comment = p.comments(numbers[0])[0]["body"]
    assert "\n### Blocker\n\n- 誤動作" in comment
    assert f"**発生条件** {finding['trigger']}" in comment
    assert f"**失敗の現れ方** {finding['failure']}" in comment
    assert "\n### Minor\n\n- 整理候補" in comment
    assert f"対象 PR #{numbers[0]}。参照 PR #999。" in comment
    assert p.comments(999) == []
    assert not any(c[:2] == ["pr", "merge"] for c in p.calls())
    note = p.note("保存済みのレビューと指摘を引き継ぐ。")
    p.cli("handoff", "--note-file", note)
    p.env["CLAUDE_CODE_SESSION_ID"] = "fixture-review-successor"
    p.cli("handoff", "--accept", "--note-file", note)
    assert json.loads(p.cli("status").stdout)["progression_notifications"] == [
        {**notice, "generation": notice["generation"] + 1}
    ]
    inbox = json.loads(
        p.cli("receive-worker", "--run-id", run, "--timeout", "0").stdout
    )
    received = inbox["event"]
    assert received["kind"] == "parent_wait" and received["run_id"] == run
    assert received["blocker_responses"] == status["blocker_responses"]
    assert inbox["next_actions"][0]["required_input"]["option"] == "--blocker-decisions"
    replay = json.loads(p.cli("receive-worker", "--result-id", received["id"]).stdout)
    assert replay["status"] == "already_received" and replay["event"] == received
    held = json.loads(
        p.cli("merge-hold", "--run-id", run, "--reason", "親の判断に切り替える").stdout
    )
    assert held["hold"]["reason"] == "親の判断に切り替える"
    Path(p.env["REVIEW_AGENT_OUTPUT"]).write_text(
        json.dumps({"summary": "修正確認済み", "blockers": [], "minors": [], "unchecked": []})
    )
    rejected = p.cli(
        "merge-continue", "--rereview", "--instruction-file", p.note("再依頼"), ok=False
    )
    assert "unrecognized arguments" in rejected.stderr
    result = json.loads(
        p.cli(
            "merge-continue",
            "--blocker-decisions",
            p.spec(
                {
                    "schema_version": 1,
                    "decisions": [
                        {
                            "pr": numbers[0],
                            "id": "B1",
                            "action": "withdraw",
                            "reason": "対象仕様と再現条件を確認し、指摘を取り下げる。",
                        }
                    ],
                }
            ),
            "--wait",
            entry=(
                "-c",
                """
from lib.ops_review.progression_backend import ProgressionGitHub
from parent import command_attempt
from parent.cli_impl import main
from parent.state import Store

login = ProgressionGitHub.authenticated_login
changed = False

def login_during_registry_change(client):
    global changed
    if client._store is not None and not changed:
        changed = True
        with client.io_scope():
            token = command_attempt.ACTIVE.set(None)
            try:
                with Store(client._store.directory).locked() as peer:
                    peer.parents["o/r#1"]["launch_policy"] = {
                        "schema_version": 1, "max_parallel_children": 3, "reason": "同時更新"
                    }
                    peer.save()
            finally:
                command_attempt.ACTIVE.reset(token)
    return login(client)

ProgressionGitHub.authenticated_login = login_during_registry_change
raise SystemExit(main())
""",
            ),
        ).stdout
    )
    assert result["status"] == "completed", result
    join_controller(path)
    (target,) = result["prs"]
    assert target["stage"] == "completed"
    assert len(result["decisions"]) == 1
    registry_state = importlib.import_module("parent.state").Store(path.parents[2])
    assert registry_state.read_record("o/r#1")["launch_policy"]["max_parallel_children"] == 3
    status = json.loads(p.cli("merge-status", "--run-id", run).stdout)
    assert "hold" not in status
    notices = status["progression_notifications"]
    assert [(record["kind"], record["acknowledged"]) for record in notices] == [
        ("parent_wait", True),
        ("completed", False),
    ]
    assert (
        json.loads(p.cli("status").stdout)["progression_notifications"] == notices[1:]
    )
    assert len(calls.read_text().splitlines()) == 1
    completed = json.loads(p.cli("receive-worker", "--timeout", "0").stdout)["event"]
    assert completed["kind"] == "completed"
    assert completed["merges"][0]["pr"] == numbers[0]
    assert completed["blocker_responses"][0]["response"]["status"] == "withdrawn"
    capture = importlib.import_module("decision_logs.capture")
    records = capture.status(path.parents[2], "o/r", 1)["records"]
    decisions = [
        row["record"]["data"] for row in records if row["record"]["kind"] == "decision"
    ]
    reasons = {row["next_actions"][0]["summary"]: row["reason"] for row in decisions}
    assert reasons["parent.merge-hold"] == "親の判断に切り替える"
    assert reasons["parent.merge-continue"] == (
        "PR #100 B1 (withdraw) — 対象仕様と再現条件を確認し、指摘を取り下げる。"
    )
    inspected = json.loads(p.cli("review-inspect", "--prs", "100").stdout)
    assert inspected["prs"][0]["excluded_reason"] == "not_open"
    assert inspected["prs"][0]["history"][0]["changes"]["100"]["files"] == 0


def test_abandon_closed_followup_keeps_blockers_and_accepts_the_merged_pr(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    (first,), fake, calls = prepared(p)
    p.env["PARENT_MERGE_ADVANCE_BASE"] = "1"
    shipped = request(p, [first], fake)
    assert shipped["status"] == "completed"
    join_controller(progression_path(p, shipped))
    remote = p.state()
    branch = remote["prs"][0]["head"]["ref"]
    tree = p.repo / ".claude/worktrees/pr-0"
    run_git(tree, "merge", "--ff-only", "main")
    (tree / "change-0.txt").write_text("Unshipped follow-up\n")
    run_git(tree, "commit", "-am", "Add a follow-up")
    followup = first + 1
    remote["prs"].append(p.pr(followup, 10, run_git(tree, "rev-parse", "HEAD"), branch))
    remote["prs"][-1].update(mergeable=True, labels=[], merged=False)
    p.save(remote)
    Path(p.env["REVIEW_AGENT_OUTPUT"]).write_text(
        json.dumps(
            {
                "summary": "Unresolved follow-up finding",
                "blockers": [
                    {
                        "prs": [followup],
                        "title": "Defect",
                        "trigger": "Run the updated workflow",
                        "failure": "The command reports the wrong result",
                        "detail": "Test fails.",
                    }
                ],
                "minors": [],
                "unchecked": [],
            }
        )
    )
    parked = request(p, [followup], fake)
    path = progression_path(p, parked)
    join_controller(path)
    assert parked["status"] == "parent_wait"
    run = parked["review_run_id"]
    note = "The follow-up is withdrawn. The merged implementation remains in scope."
    abandon = (
        "merge-abandon",
        "--run-id",
        run,
        "--pr",
        str(followup),
        "--reason",
        note,
    )
    saved = path.read_bytes()
    refused = p.cli(*abandon, ok=False)
    assert "closed without merging" in refused.stdout + refused.stderr
    assert path.read_bytes() == saved

    remote = p.state()
    remote["prs"][-1].update(state="closed", merged=True)
    p.save(remote)
    refused = p.cli(*abandon, ok=False)
    assert "closed without merging" in refused.stdout + refused.stderr
    assert path.read_bytes() == saved
    remote["prs"][-1]["merged"] = False
    p.save(remote)
    pending = json.loads(path.read_text())
    target = pending["targets"][str(followup)]
    target.update(
        resume_stage="repair_pending",
        worker={"kind": "manual", "child": 10, "delegation_id": "fixture"},
        attempts=[{"id": "pending-repair", "details": {"blocker_round": 1}}],
    )
    path.write_text(json.dumps(pending))
    registry = importlib.import_module("parent.state").Store(path.parents[2])
    with registry.locked():
        registry.parents["o/r#1"]["tasks"]["10"]["repair_attempts"] = {
            "pending-repair": {"launch_state": "reserved"}
        }
        registry.save()
    refused = p.cli(*abandon, ok=False)
    assert "termination is unconfirmed" in refused.stderr
    with registry.locked():
        registry.parents["o/r#1"]["tasks"]["10"]["repair_attempts"]["pending-repair"][
            "launch_state"
        ] = "capacity_deferred"
        registry.save()
    withdrawn = json.loads(p.cli(*abandon).stdout)
    assert withdrawn["status"] == withdrawn["prs"][0]["stage"] == "withdrawn"
    assert withdrawn["prs"][0]["withdrawal"]["head"] == remote["prs"][-1]["head"]["sha"]
    (finding,) = withdrawn["blocker_responses"]
    assert finding["finding"]["id"] == "B1"
    assert finding["response"] == {
        "status": "pr_withdrawn",
        "reason": note,
        "source": "parent",
    }
    saved = path.read_bytes()
    p.cli(*abandon)
    assert path.read_bytes() == saved
    assert json.loads(p.cli("merge-parked").stdout)["runs"] == []
    received = json.loads(
        p.cli("receive-worker", "--run-id", run, "--timeout", "0").stdout
    )
    assert received["event"]["kind"] == "pr_withdrawn"
    assert received["event"]["blocker_responses"] == withdrawn["blocker_responses"]

    template = json.loads(p.cli("acceptance-template").stdout)
    assert "verify-result --child 10 --pr" in template["facts"]["blocked"]
    assert template["facts"]["verified_prs"] == []
    p.cli(
        "verify-result",
        "--child",
        "10",
        "--pr",
        str(first),
        "--evidence-file",
        p.note("Verified the shipped implementation and its regression tests."),
    )
    template = json.loads(p.cli("acceptance-template").stdout)
    assert template["facts"]["verified_prs"] == [first]
    spec = template["input"]
    for criterion in spec["acceptance"]:
        criterion.update(
            state="met",
            evidence="The verified merged implementation satisfies this requirement.",
        )
    assert (
        json.loads(p.cli("release", "--ended", "--spec", p.spec(spec)).stdout)[
            "assignment"
        ]
        == "ended"
    )
    assert len(calls.read_text().splitlines()) == 2
    assert [call[2] for call in p.calls() if call[:2] == ["pr", "merge"]] == [
        str(first)
    ]

    capture = importlib.import_module("decision_logs.capture")
    records = [
        r["record"] for r in capture.status(registry.directory, "o/r", 1)["records"]
    ]
    assert any(
        r["kind"] == "decision"
        and r["data"]["reason"] == note
        and r["data"]["next_actions"][0]["summary"] == "parent.merge-abandon"
        for r in records
    )


def test_withdraw_final_pending_pr_delivers_the_completed_merges(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    (first, second), fake, _ = prepared(p, count=2)
    remote = p.state()
    remote["prs"][1]["mergeable"] = False
    p.save(remote)
    result = request(p, [first, second], fake)
    path = progression_path(p, result)
    join_controller(path)
    state = json.loads(path.read_text())
    assert state["targets"][str(first)]["stage"] == "completed"
    assert state["targets"][str(second)]["stage"] == "parent_wait"
    run = result["review_run_id"]
    remote = p.state()
    remote["prs"][1].update(state="closed", merged=False)
    p.save(remote)
    reason = "The conflicting change was withdrawn."
    abandoned = json.loads(
        p.cli(
            "merge-abandon",
            "--run-id",
            run,
            "--pr",
            str(second),
            "--reason-file",
            "-",
            stdin=reason,
        ).stdout
    )
    assert abandoned["status"] == "completed"
    assert [e["kind"] for e in abandoned["events"][-2:]] == [
        "pr_withdrawn",
        "completed",
    ]
    receive = ("receive-worker", "--run-id", run, "--timeout", "0")
    events = [json.loads(p.cli(*receive).stdout)["event"] for _ in range(2)]
    by_kind = {event["kind"]: event for event in events}
    assert set(by_kind) == {"pr_withdrawn", "completed"}
    assert [m["pr"] for m in by_kind["completed"]["merges"]] == [first]
    p.cli("merge-abandon", "--run-id", run, "--pr", str(second), "--reason", reason)
    assert p.cli(*receive, ok=False).returncode == 124
    capture = importlib.import_module("decision_logs.capture")
    records = capture.status(path.parents[2], "o/r", 1)["records"]
    assert any(
        r["record"]["kind"] == "decision" and r["record"]["data"]["reason"] == reason
        for r in records
    )


def test_merge_hold_refuses_running_legacy_controller(parent_env: ParentEnv) -> None:
    p = parent_env
    numbers, fake, _ = prepared(p)
    result = request(p, numbers, fake, AGENT_AUTO_MERGE="0")
    run = result["review_run_id"]
    path = progression_path(p, result)
    join_controller(path)
    running = json.loads(path.read_text())
    running["status"] = "running"
    running["review"].update(
        stage="accepted",
        result={
            "summary": "No blockers",
            "blockers": [],
            "minors": [],
            "unchecked": [],
        },
    )
    running["targets"][str(numbers[0])].update(stage="dependency_wait")
    path.write_text(json.dumps(running))
    instruction = ("merge-hold", "--run-id", run, "--reason", "依存先の結論を確認する")

    # A pinned legacy controller holds only the original progression lock.
    with path.with_suffix(".lock").open("a") as legacy_lock:
        fcntl.flock(legacy_lock, fcntl.LOCK_EX)
        refused = p.cli(*instruction, ok=None)
        assert refused.returncode == 2, refused.stdout
        assert "without merge-hold support" in refused.stderr
        assert "hold" not in json.loads(p.cli("merge-status", "--run-id", run).stdout)

    gate = importlib.import_module("lib.ops_review.merge_gate_impl")
    with gate.running_controller(path):
        held = json.loads(p.cli(*instruction).stdout)
        assert held["hold"]["reason"] == "依存先の結論を確認する"
    assert not any(call[:2] == ["pr", "merge"] for call in p.calls())


@pytest.mark.parametrize("lease_order", ["already_waiting", "after_admission"])
def test_partial_continue_reports_a_sibling_pr_lease_conflict(
    parent_env: ParentEnv, lease_order: str
) -> None:
    p = parent_env
    numbers, fake, calls = prepared(p, count=2)
    first, peer = numbers
    remote = p.state()
    for pr in remote["prs"]:
        pr["mergeable"] = False  # Reviewable, but parked at the merge gate.
    p.save(remote)
    requested = request(p, numbers, fake)
    directory = Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    state_file = directory / "progressions" / requested["review_run_id"] / "state.json"
    for _ in numbers:
        event = json.loads(
            p.cli(
                "receive-worker",
                "--run-id",
                requested["review_run_id"],
                "--timeout",
                "10",
            ).stdout
        )["event"]
        assert event["kind"] == "parent_wait"
    with state_file.with_suffix(".lock").open("a") as controller:
        fcntl.flock(controller, fcntl.LOCK_EX)  # join the controller
    paused = json.loads(p.cli("merge-status").stdout)
    assert {pr["stage"] for pr in paused["prs"]} == {"parent_wait"}
    args = (
        "merge-continue",
        "--prs",
        str(first),
        "--wait",
        "--instruction-file",
        p.note("先に一方を続ける。"),
    )
    if lease_order == "already_waiting":
        registry = importlib.import_module("parent.state").Store(directory)
        with registry.locked():
            row = registry.parents["o/r#1"]
            task = row["tasks"]["11"]
            task.update(
                delegation_id="b" * 32,
                manual_followup={
                    "delegation_id": "b" * 32,
                    "state": "waiting",
                    "wait": {"kind": "ci", "pr": peer},
                    "owner": row["session"],
                    "generation": row["generation"],
                },
            )
            registry.save()
        lease = importlib.import_module("lib.ops_review.review_locks").pr_lease
        with lease(directory, "o/r", peer):
            result = p.cli(*args, ok=False)
        assert "#11: worker follow-up is active" in result.stderr
        assert json.loads(state_file.read_text())["decisions"] == []
    else:
        # The ordinary CLI admits the continuation. Interpose only at launch
        # so the sibling's lease is acquired after saving "running".
        entry = """
import json
import subprocess
import sys
from lib.ops_review import merge_gate_impl as gate, review_locks
from parent.cli_impl import main
from runtime.context import child_command

def start(path):
    assert gate.read(path)["status"] == "running"
    with review_locks.pr_lease(path.parents[2], "o/r", int(sys.argv[1])):
        # The entry, not its file path (refused with 78): the controller
        # itself stops at the sibling's lease and reports parent_wait.
        controller = subprocess.run(
            child_command("merge-gate", "--state", str(path)).argv,
            capture_output=True, text=True, check=False, timeout=5,
        )
        assert controller.returncode == 1, controller.stderr
        assert json.loads(controller.stdout)["status"] == "parent_wait"

gate.start = start
sys.exit(main(sys.argv[2:]))
"""
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                entry,
                str(peer),
                "--repo",
                "o/r",
                "--parent",
                "1",
                *args,
            ],
            cwd=p.repo,
            env=p.env,
            text=True,
            capture_output=True,
            check=True,
            timeout=10,
        )
        observed = json.loads(result.stdout)
        assert observed["status"] == "parent_wait"
        event = observed["events"][-1]
        assert event["id"] == paused["events"][-1]["id"] + 1
        assert event["kind"] == "parent_wait" and event["pr"] == peer
        assert "active progression" in event["reason"]
        assert observed["prs"][0]["stage"] == "parent_wait"
        assert observed["prs"][1] == paused["prs"][1]
        # Once the lease is released, the same partial continuation can run.
        retried = json.loads(p.cli(*args).stdout)
        assert retried["events"][-1]["pr"] == first
    assert len(calls.read_text().splitlines()) == 1
    assert not any(call[:2] == ["pr", "merge"] for call in p.calls())


@pytest.mark.parametrize("control", ["auto", "human", "legacy_ci_wait"])
def test_public_human_controls_and_explicit_resume(
    parent_env: ParentEnv, control: str
) -> None:
    p = parent_env
    numbers, fake, calls = prepared(p)
    state = p.state()
    if control == "human":
        state["prs"][0]["labels"].append({"name": "needs-human"})
    elif control == "legacy_ci_wait":
        # Let review finish before the gate parks the PR.
        state["prs"][0].update(mergeable=False, statusCheckRollup=[pending_python()])
    p.save(state)
    result = request(
        p, numbers, fake, AGENT_AUTO_MERGE="0" if control == "auto" else "1"
    )
    assert result["status"] == "parent_wait", result
    assert not any(c[:2] == ["pr", "merge"] for c in p.calls())
    if control == "legacy_ci_wait":
        path = progression_path(p, result)
        join_controller(path)
        saved = json.loads(path.read_bytes())
        target = saved["targets"][str(numbers[0])]
        assert saved["review"]["stage"] == "accepted"
        assert target["stage"] == "parent_wait"
        old_ci = {"status": "pending", "reasons": ["ci_python_pending"]}
        target.update(
            resume_stage="ci_wait",
            reason="ci_timeout",
            ci=old_ci,
            ci_head=target["head_sha"],
            ci_since=1000,
        )
        path.write_text(json.dumps(saved))
        before = path.read_bytes()
        status = json.loads(p.cli("merge-status").stdout)
        (target,) = status["prs"]
        assert (target["stage"], target["resume_stage"]) == ("parent_wait", "gate_wait")
        assert target["stage_migration"] == {
            "field": "resume_stage",
            "from": "ci_wait",
            "to": "gate_wait",
        }
        assert target["reason"] == "ci_timeout" and target["ci"] == old_ci
        assert path.read_bytes() == before
    state = p.state()
    state["prs"][0].update(labels=[], mergeable=True)
    p.save(state)
    result = json.loads(
        p.cli(
            "merge-continue",
            "--instruction-file",
            p.note("制御を確認して続行。"),
            "--wait",
        ).stdout
    )
    assert result["status"] == "completed", result
    if control == "legacy_ci_wait":
        (target,) = result["prs"]
        assert target["ci"] == old_ci
        assert target["stage"] == "completed" and "resume_stage" not in target
    assert len(calls.read_text().splitlines()) == 1


def measure(p: ParentEnv, *, count: int, peers: int) -> dict[str, Any]:
    from tests.support.agents_ops.merge_gate_reads import (
        add_unrelated_parents,
        api_endpoints,
        endpoint_counts,
    )

    numbers, fake, calls = prepared(p, count=count)
    unrelated = add_unrelated_parents(p, peers)
    offset = len(p.calls())
    result = request(p, numbers, fake)
    assert result["status"] == "completed", result
    endpoints = api_endpoints(
        [
            c
            for c in p.calls()[offset:]
            if "--method" in c and c[c.index("--method") + 1] == "GET"
        ]
    )
    assert not any(e.startswith("repos/o/r/issues?") for e in endpoints)
    assert not any(
        e.partition("?")[0] == f"repos/o/r/issues/{n}"
        or e.startswith(f"repos/o/r/issues/{n}/")
        for n in unrelated
        for e in endpoints
    )
    assert len(calls.read_text().splitlines()) == 1
    return {
        "prs": count,
        "unrelated_issues": len(unrelated),
        "get_count": len(endpoints),
        "endpoint_counts": endpoint_counts(endpoints),
    }


def test_github_get_count_depends_on_targets_not_repository_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.e2e.agents_ops.test_parent_session import parent_env as factory

    measurements = []
    for count, peers in [(1, 0), (1, 30), (3, 30)]:
        root = tmp_path / f"measure-{count}-{peers}"
        root.mkdir()
        with monkeypatch.context() as patch:
            p = factory.__wrapped__(root, patch)
            measurements.append(measure(p, count=count, peers=peers))
    assert measurements[0]["get_count"] == measurements[1]["get_count"]
    assert (
        measurements[1]["get_count"]
        < measurements[2]["get_count"]
        < 3 * measurements[1]["get_count"]
    )
    (tmp_path / "measurements.json").write_text(json.dumps(measurements, indent=2))
    print(json.dumps(measurements))


@pytest.mark.parametrize(
    "fault", ["runtime_failure", "cleanup", "output", "launched_capacity_exit"]
)
def test_failed_or_incomplete_reviewer_does_not_merge(
    parent_env: ParentEnv, fault: str
) -> None:
    p = parent_env
    numbers, fake, calls = prepared(p)
    env = {}
    if fault == "runtime_failure":
        env["REVIEW_AGENT_FINAL_EXIT"] = "3"
    elif fault == "cleanup":
        env["REVIEW_UNCONFIRMED_CLEANUP"] = "1"
    elif fault == "launched_capacity_exit":
        env.update(
            REVIEW_AGENT_FINAL_EXIT="75", REVIEW_RUNTIME_REASON="capacity_blocked"
        )
    else:
        Path(p.env["REVIEW_AGENT_OUTPUT"]).write_text("unstructured answer")
    result = request(p, numbers, fake, **env)
    assert result["status"] == "parent_wait"
    assert result["review"]["stage"] == "parent_wait"
    assert not any(c[:2] == ["pr", "merge"] for c in p.calls())
    assert len(calls.read_text().splitlines()) == 1
    repeated = request(p, numbers, fake)
    assert repeated["status"] == "parent_wait"
    assert len(calls.read_text().splitlines()) == 1
    if fault == "launched_capacity_exit":
        continued = json.loads(
            p.cli(
                "merge-continue",
                "--instruction-file",
                p.note("空き容量が戻った。起動済みのレビューは照合する。"),
                "--wait",
            ).stdout
        )
        assert continued["status"] == "parent_wait"
        assert continued["review_usage"]["confirmed_launches"] == 1
        assert len(calls.read_text().splitlines()) == 1


def test_effective_review_settings_are_observations(parent_env: ParentEnv) -> None:
    p = parent_env
    numbers, fake, _ = prepared(p)
    result = request(p, numbers, fake, REVIEW_EFFECTIVE_UNAVAILABLE="1")
    assert result["status"] == "completed", result
    assert (
        result["review"]["result"]["runtime"]["effective"]["model"]["status"]
        == "unavailable"
    )


@pytest.mark.parametrize(
    "change",
    [
        "owner",
        "generation",
        "revoked",
        "closing_targets",
        "default_branch",
        "unknown_default",
    ],
)
def test_progression_rechecks_owner_authority_and_target(
    parent_env: ParentEnv, change: str
) -> None:
    p = parent_env
    numbers, fake, _ = prepared(p)
    initial = request(p, numbers, fake, AGENT_AUTO_MERGE="0")
    directory = Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    Store = importlib.import_module("parent.state").Store

    if change in {"owner", "generation"}:
        with Store(directory).locked() as store:
            row = store.parents["o/r#1"]
            row["session"] = "claude:other" if change == "owner" else row["session"]
            row["generation"] += 1
            store.save()
    elif change == "revoked":
        p.cli("basis-revoke", "--reason-file", p.note("実行根拠を取り消す。"))
    else:
        remote = p.state()
        if change == "closing_targets":
            remote["prs"][0]["body"] += "\nCloses #2"
        elif change == "default_branch":
            remote["prs"][0]["base"]["repo"]["default_branch"] = "trunk"
        else:
            remote["prs"][0]["base"]["repo"].pop("default_branch")
        p.save(remote)
    response = p.cli(
        "merge-continue",
        "--run-id",
        initial["review_run_id"],
        "--instruction-file",
        p.note("続行を検査する。"),
        "--wait",
        ok=None,
    )
    if change in {"closing_targets", "default_branch", "unknown_default"}:
        value = json.loads(response.stdout)
        assert (
            value["prs"][0]["reason"] == "PR has no registered creating Codex worker"
        ), value
    else:
        assert response.returncode == 2
    assert not any(c[:2] == ["pr", "merge"] for c in p.calls())


def test_machine_notifications_do_not_claim_parent_verification(
    parent_env: ParentEnv,
) -> None:
    from tests.e2e.agents_ops.test_decision_capture import captured

    p = parent_env
    numbers, fake, _ = prepared(p)
    result = request(p, numbers, fake)
    join_controller(progression_path(p, result))
    directory = Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    entries = captured(directory)
    results = [
        r
        for r in entries
        if r["kind"] == "result" and "Automatic progression" in r["data"]["summary"]
    ]
    assert results
    assert all(r["data"]["observer"] == "machine" for r in results)


def test_controller_and_pr_leases_prevent_duplicate_effects(tmp_path: Path) -> None:
    controller_lock = importlib.import_module(
        "lib.ops_review.merge_gate_impl"
    ).controller_lock
    progression = importlib.import_module("lib.ops_review.progression")
    new_state, save = progression.new_state, progression.save
    targets = importlib.import_module("lib.ops_review.review_locks").targets

    request_value = {
        "schema_version": 4,
        "review_run_id": "parent-1-" + "1" * 32,
        "repo": "o/r",
        "parent_issue": 1,
        "prs": [{"number": 11}],
    }
    state = new_state(request_value, owner="test", generation=1)
    path = tmp_path / "progressions" / state["id"] / "state.json"
    path.parent.mkdir(parents=True)
    save(path, state)
    with (
        controller_lock(path),
        pytest.raises(ValueError, match="already running"),
        controller_lock(path),
    ):
        pytest.fail("duplicate controller admitted")
    with (
        targets(tmp_path, state),
        pytest.raises(ValueError, match="active"),
        targets(tmp_path, state),
    ):
        pytest.fail("duplicate PR admitted")
    other = {**state, "id": "parent-1-" + "2" * 32}
    with pytest.raises(ValueError, match="unfinished"), targets(tmp_path, other):
        pytest.fail("interrupted lease reused")


def test_interrupted_reviewer_never_relaunches(parent_env: ParentEnv) -> None:
    p = parent_env
    numbers, fake, calls = prepared(p)
    result = request(p, numbers, fake, AGENT_AUTO_MERGE="0")
    directory = (
        Path(p.env["XDG_STATE_HOME"])
        / "tennis-lab-agents/parent-sessions/progressions"
        / result["review_run_id"]
        / "review-1"
    )
    directory.mkdir()
    (directory / "execution.json").write_text(
        json.dumps({"status": "running", "agent_invocations": 1})
    )
    continued = json.loads(
        p.cli(
            "merge-continue",
            "--instruction-file",
            p.note("中断から再開する。"),
            "--wait",
        ).stdout
    )
    assert "recovery_required" in continued["review"]["error"]
    assert calls.read_text() == ""
    assert not any(c[:2] == ["pr", "merge"] for c in p.calls())


def test_capacity_refusal_preserves_the_formal_review_invocation(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    numbers, fake, calls = prepared(p)
    runner, low = late_capacity_runner(p.root, fake)
    refused = request(p, numbers, runner)
    assert refused["status"] == "parent_wait"
    review_dir = (
        Path(p.env["XDG_STATE_HOME"])
        / "tennis-lab-agents/parent-sessions/progressions"
        / refused["review_run_id"]
        / "review-1"
    )
    record = json.loads((review_dir / "agent-runtime/result.json").read_text())
    assert record["agent_spawned"] is False
    assert record["turn_end_reason"] == "capacity_blocked"
    assert calls.read_text() == ""
    assert (
        json.loads((review_dir / "execution.json").read_text())["agent_invocations"]
        == 0
    )

    low.unlink()
    continued = json.loads(
        p.cli(
            "merge-continue",
            "--instruction-file",
            p.note("空き容量が戻った。同じレビューを続ける。"),
            "--wait",
        ).stdout
    )
    assert continued["status"] == "completed", continued
    assert continued["review_run_id"] == refused["review_run_id"]
    assert continued["review_usage"]["launch_intents"] == 2
    assert continued["review_usage"]["confirmed_launches"] == 1
    assert len(calls.read_text().splitlines()) == 1
    assert (
        json.loads((review_dir / "execution.json").read_text())["agent_invocations"]
        == 1
    )
    assert json.loads((review_dir / "agent-runtime/result.json").read_text()) == record


def test_private_review_text_is_not_published_or_rereviewed(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    numbers, fake, calls = prepared(p)
    Path(p.env["REVIEW_AGENT_OUTPUT"]).write_text(
        json.dumps(
            {"summary": "Checked " + str(p.repo), "blockers": [], "minors": [], "unchecked": []}
        )
    )
    result = request(p, numbers, fake)
    run = result["review_run_id"]
    receipt = json.loads(
        p.cli("receive-worker", "--run-id", run, "--timeout", "30").stdout
    )
    assert receipt["event"]["kind"] == "completed"
    result = json.loads(p.cli("merge-status", "--run-id", run).stdout)
    assert result["status"] == "completed", result
    assert [event["kind"] for event in result["events"]] == [
        "publication_warning", "completed"
    ]
    assert result["review"]["result"]["publication_errors"]
    assert not p.comments(100)
    assert len(calls.read_text().splitlines()) == 1


def test_saved_minor_publication_recovers_before_merge(parent_env: ParentEnv) -> None:
    p = parent_env
    numbers, fake, calls = prepared(p)
    (number,) = numbers
    Path(p.env["REVIEW_AGENT_OUTPUT"]).write_text(
        json.dumps(
            {
                "summary": "Reviewed",
                "blockers": [],
                "minors": [
                    {"prs": numbers, "title": "Shorten docs", "detail": "Repeated."}
                ],
                "unchecked": [],
            }
        )
    )
    result = request(p, numbers, fake, AGENT_AUTO_MERGE="0")
    state_file = progression_path(p, result)
    join_controller(state_file)
    interrupt_review(p, state_file, when="saved_result")
    assert (state_file.parent / "review-1/result.json").is_file()
    earlier_events = len(json.loads(state_file.read_text())["events"])
    assert p.comments(number) == []
    assert p.state()["prs"][0]["state"] == "open"

    remote = p.state()
    remote["review_comment_faults"] = {str(number): ["unavailable", "response_lost"]}
    p.save(remote)
    recovered = run_review_controller(p, state_file, boundary="publication_retry")
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    result = json.loads(recovered.stdout)
    assert result["status"] == "completed"
    assert result["decisions"] == []
    assert [e["kind"] for e in result["events"][earlier_events:]] == ["completed"]
    assert "publication_errors" not in result["review"]["result"]
    assert len(calls.read_text().splitlines()) == 1
    (comment,) = p.comments(number)
    assert "\n### Minor\n\n- Shorten docs" in comment["body"]
    history = p.calls()
    posts = [
        i
        for i, args in enumerate(history)
        if f"repos/o/r/issues/{number}/comments" in args and "POST" in args
    ]
    assert len(posts) == 2
    assert posts[-1] < next(
        i for i, args in enumerate(history) if args[:2] == ["pr", "merge"]
    )


def test_saved_terminal_review_recovers_after_controller_error(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    numbers, fake, calls = prepared(p)
    Path(p.env["REVIEW_AGENT_OUTPUT"]).write_text(
        json.dumps(
            {
                "minors": [],
                "unchecked": [],
                "summary": "fix",
                "blockers": [
                    {
                        "prs": numbers,
                        "title": "problem",
                        "trigger": "Submit a valid result",
                        "failure": "The accepted data is discarded",
                        "detail": "verify fix",
                    }
                ],
            }
        )
    )
    result = request(p, numbers, fake, AGENT_AUTO_MERGE="0")
    state_file = progression_path(p, result)
    join_controller(state_file)
    interrupt_review(p, state_file, when="result.json")
    review_dir = state_file.parent / "review-1"
    assert (
        json.loads((review_dir / "execution.json").read_text())["status"] == "running"
    )
    runtime = json.loads((review_dir / "agent-runtime/result.json").read_text())
    assert runtime["result"] == "completed" and runtime["cleanup_complete"]
    assert not (review_dir / "result.json").exists()
    assert p.comments(numbers[0]) == []
    retry = p.cli(
        "merge-continue",
        "--run-id",
        result["review_run_id"],
        "--retry-review",
        "1",
        "--instruction-file",
        p.note("recover"),
        ok=False,
    )
    assert "review runtime completed" in retry.stderr
    recovered = json.loads(
        p.cli(
            "merge-continue", "--instruction-file", p.note("recover"), "--wait"
        ).stdout
    )
    assert recovered["review"]["result"]["blockers"]
    assert (
        json.loads((review_dir / "result.json").read_text())
        == recovered["review"]["result"]
    )
    assert len(p.comments(numbers[0])) == 1
    assert len(calls.read_text().splitlines()) == 1

    assert "merge" not in [c[1] for c in p.calls() if c[:1] == ["pr"]]
    join_controller(state_file)
    adopted_state = state_file.read_bytes()
    before_adoption = json.loads(adopted_state)
    before_adoption["review"] = {"round": 1, "stage": "running"}
    target = before_adoption["targets"][str(numbers[0])]
    target.pop("blocker_resolution")
    target.update(stage="gate_wait")
    target.pop("resume_stage")
    state_file.write_text(json.dumps(before_adoption))
    rejected = p.cli(
        "merge-continue",
        "--run-id",
        result["review_run_id"],
        "--retry-review",
        "1",
        "--instruction-file",
        p.note("recovery after saving the result"),
        ok=False,
    )
    assert "without a saved result" in rejected.stderr
    state_file.write_bytes(adopted_state)
    final = json.loads(
        p.cli(
            "merge-continue",
            "--blocker-decisions",
            p.spec(
                {
                    "schema_version": 1,
                    "decisions": [
                        {
                            "pr": numbers[0],
                            "id": "B1",
                            "action": "withdraw",
                            "reason": "Agreed expected behavior",
                        }
                    ],
                }
            ),
            "--wait",
        ).stdout
    )
    assert final["status"] == "completed"
    replay = request(p, numbers, fake)
    assert replay["review_run_id"] == result["review_run_id"]
    assert len(calls.read_text().splitlines()) == 1


@pytest.mark.parametrize("boundary", ["result.json", "saved_result", "failed_round"])
def test_withdraw_one_pr_and_recover_remaining_review(
    parent_env: ParentEnv, boundary: str
) -> None:
    p = parent_env
    (first, second), fake, calls = prepared(p, count=2)
    if boundary == "failed_round":
        result = request(
            p,
            [first, second],
            fake,
            REVIEW_AGENT_FINAL_EXIT="1",
            REVIEW_RUNTIME_ERROR_MESSAGE="Codex backend 503 Service Unavailable",
        )
        path = progression_path(p, result)
        join_controller(path)
        assert json.loads(path.read_text())["status"] == "parent_wait"
    else:
        Path(p.env["REVIEW_AGENT_OUTPUT"]).write_text(
            json.dumps(
                {
                    "summary": "Finding on the first PR only",
                    "blockers": [
                        {
                            "prs": [first],
                            "title": "Defect in A",
                            "trigger": "Run A with valid input",
                            "failure": "A returns an incorrect result without warning",
                            "detail": "Fails the A contract.",
                        }
                    ],
                    "minors": [],
                    "unchecked": [],
                }
            )
        )
        result = request(p, [first, second], fake, AGENT_AUTO_MERGE="0")
        path = progression_path(p, result)
        join_controller(path)
        interrupt_review(p, path, when=boundary)
        interrupted = json.loads(path.read_text())
        # The owner has already reconciled the controller failure to parent_wait.
        interrupted["status"] = interrupted["review"]["stage"] = "parent_wait"
        path.write_text(json.dumps(interrupted))
    original_request = path.parent / "review-1/request.json"
    saved_materials = original_request.read_bytes()
    assert [pr["number"] for pr in json.loads(saved_materials)["prs"]] == [
        first,
        second,
    ]
    remote = p.state()
    remote["prs"][0].update(state="closed", merged=False)
    p.save(remote)
    identifier = result["review_run_id"]
    p.cli(
        "merge-abandon",
        "--run-id",
        identifier,
        "--pr",
        str(first),
        "--reason",
        "Close the first PR and continue its sibling.",
    )
    retry = ("--retry-review", "1") if boundary == "failed_round" else ()
    p.cli(
        "merge-continue",
        "--run-id",
        identifier,
        *retry,
        "--instruction-file",
        p.note("Continue the remaining PR."),
        "--wait",
    )
    join_controller(path)
    state = json.loads(path.read_text())
    assert state["status"] == "completed", state
    assert state["targets"][str(first)]["stage"] == "withdrawn"
    assert state["targets"][str(second)]["stage"] == "completed"
    assert original_request.read_bytes() == saved_materials
    assert len(calls.read_text().splitlines()) == (2 if retry else 1)
    assert set(state["review"]["result"]["reviewed_heads"]) == (
        {str(second)} if retry else {str(first), str(second)}
    )
    if not retry:
        (finding,) = state["targets"][str(first)]["withdrawal"]["blocker_responses"]
        assert finding["response"]["status"] == "pr_withdrawn"
