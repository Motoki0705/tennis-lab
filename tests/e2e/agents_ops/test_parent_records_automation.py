"""The parent operations that take one child from assignment through acceptance."""

from __future__ import annotations

import importlib
import json
import shlex
from typing import Any, cast

from tests.e2e.agents_ops.test_manual_worker_runs import state_dir
from tests.e2e.agents_ops.test_parent_delegation import install_runner
from tests.e2e.agents_ops.test_parent_session import ParentEnv, run_git
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.e2e.agents_ops.test_progression_cli import fake_reviewer, prepared, request
from tests.e2e.agents_ops.test_worker_followup import prepare_service
from tests.support.agents_ops.decision_logs import journal, result


def test_publication_maintenance_failure_and_timeout_are_visible(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    p.cli("register")
    record = result()
    journal.Journal(state_dir(p), "o/r", 1).capture(record["id"], record)
    invocation = "a" * 32
    interrupted = p.cli(
        "maintain-publications",
        parent=None,
        ok=False,
        extra={"INVOCATION_ID": invocation},
        entry=(
            "-c",
            """
from parent import cli_impl, publication_maintenance

def interrupted(*args, **kwargs):
    raise SystemExit(143)

publication_maintenance.publish_decision_boundary = interrupted
raise SystemExit(cli_impl.main())
""",
        ),
    )
    assert interrupted.returncode == 143
    stopped = json.loads(p.cli("status").stdout)
    assert (
        stopped["publication_maintenance"]["sweep"]["error"]
        == "maintenance_interrupted"
    )
    p.cli(
        "maintain-publications",
        "--service-exit",
        parent=None,
        extra={"INVOCATION_ID": invocation, "SERVICE_RESULT": "timeout"},
    )
    timed_out = json.loads(p.cli("status").stdout)
    sweep = timed_out["publication_maintenance"]["sweep"]
    assert sweep["status"] == "failed" and sweep["error"] == "service_timeout"
    assert sweep["stage"] == "decision_logs" and sweep["parent"] == 1
    assert sweep["checked"] == 0 and sweep["unchecked"] == 1
    assert timed_out["remaining_publications"][0]["unpublished_count"] > 0

    partial = p.cli(
        "maintain-publications",
        parent=None,
        ok=False,
        entry=(
            "-c",
            """
from threading import Event
from parent import cli_impl, publication_maintenance

publication_maintenance.SWEEP_BUDGET_SECONDS = 0.75
publication_maintenance.publish_decision_boundary = lambda *args, **kwargs: Event().wait()
raise SystemExit(cli_impl.main())
""",
        ),
    )
    assert partial.returncode == 2
    partial_report = json.loads(partial.stdout)
    assert partial_report["remaining"] == []
    assert partial_report["maintenance"]["status"] == "partial"
    assert partial_report["maintenance"]["unchecked"] == 1
    assert partial_report["maintenance"]["error"] == "maintenance_budget_exhausted"

    failed = p.cli(
        "maintain-publications",
        parent=None,
        ok=False,
        extra={"INVOCATION_ID": "b" * 32},
        entry=(
            "-c",
            """
from parent import cli_impl, publication_maintenance
from worker_logs.journal import PublicationError

def unavailable(*args, **kwargs):
    raise PublicationError("git_failed", "private diagnostic")

publication_maintenance.publish_decision_boundary = unavailable
raise SystemExit(cli_impl.main())
""",
        ),
    )
    assert failed.returncode == 2
    assert json.loads(failed.stdout)["remaining"][0]["error"] == "git_failed"
    observed = json.loads(p.cli("status").stdout)
    assert observed["publication_maintenance"]["sweep"]["parent_error"] == "git_failed"
    assert observed["remaining_publications"] == timed_out["remaining_publications"]
    assert "private diagnostic" not in json.dumps(observed)


def follow(response: dict[str, Any], command: str) -> tuple[str, ...]:
    hint = next(hint for hint in response["next_actions"] if hint["command"] == command)
    assert hint["purpose"]
    words = shlex.split(hint["shell"])
    assert words[:6] == ["tl", "parent", "--repo", "o/r", "--parent", "1"]
    return tuple(words[6:])


def child_input(template: dict[str, Any], key: str = "worker") -> dict[str, Any]:
    spec = cast(dict[str, Any], template["input"])
    spec["key"] = key
    spec["spec"]["summary"] = "実装結果とIssue終了を確認する"
    spec["spec"]["sections"].update(
        {
            "このタスクの目的": "検証済みの成果を受け取る。",
            "具体的な変更内容・対象範囲": "feature.txt を追加する。",
            "対象外": "他ファイルの変更。",
            "Acceptance checklist": (
                "- [ ] 対象HEADの検証が通る。\n  文脈: 子の成果を確認する。"
                "\n  下流への影響: 検証から受入へ進む。\n  検証方法・証拠: 回帰7件。"
            ),
        }
    )
    return spec


def test_child_can_merge_and_finish_while_audit_publication_fails(
    parent_env: ParentEnv,
) -> None:
    p = prepare_service(parent_env)
    install_runner(p)
    (p.repo / "AGENTS.md").write_text("# Fixture rules\n")
    run_git(p.repo, "add", "AGENTS.md")
    run_git(p.repo, "commit", "-m", "add fixture review rules")
    source = p.repo / ".agents/ops/worker_logs/reconciliation.py"
    with source.open("a") as stream:
        stream.write(
            "\n\n"
            "def continue_workers(*args, **kwargs):\n"
            "    raise OSError('offline publication endpoint unavailable')\n"
        )
    state = p.state()
    replace_section = importlib.import_module("parent.policy").replace_section
    state["issues"]["1"]["body"] = replace_section(
        state["issues"]["1"]["body"],
        "全体の完了条件",
        "- [ ] 対象HEADの回帰とマージ後のIssue終了を確認する。",
    )
    p.save(state)
    inbox = json.loads(p.cli("inbox").stdout)
    registered = json.loads(p.cli(*follow(inbox, "register")).stdout)
    agreement = json.loads(p.cli(*follow(registered, "agreement-template")).stdout)
    assert "対象HEADの回帰" in agreement["input"]["acceptance"]
    assert agreement["input"]["human_confirmation"] == ""
    agreement["input"]["human_confirmation"] = (
        "「この完了条件で進めてください」 test human"
    )
    agreed = json.loads(
        p.cli(*follow(agreement, "agree"), stdin=json.dumps(agreement["input"])).stdout
    )
    template = json.loads(p.cli(*follow(agreed, "create-child-template")).stdout)
    assert template["input"]["spec"]["parent"] == {"number": 1, "identifier": "開発"}
    created = json.loads(
        p.cli(
            *follow(template, "create-child"), stdin=json.dumps(child_input(template))
        ).stdout
    )
    worktree = p.worktree("worker")
    (worktree / "feature.txt").write_text("first implementation\n")
    run_git(worktree, "add", "feature.txt")
    run_git(worktree, "commit", "-m", "implement child")
    head = run_git(worktree, "rev-parse", "HEAD")
    report = {
        "schema_version": 2,
        "state": "done",
        "wait": None,
        "pr": 100,
        "head": head,
        "verification": [{"status": "passed", "summary": "fixture回帰7件に合格"}],
    }
    p.env.update(
        MANUAL_STATE_DIR=str(state_dir(p)),
        MANUAL_RUNNER_CALLS=str(p.root / "runner-calls.jsonl"),
        MANUAL_FINAL_SEQUENCE=json.dumps(
            ["完了\n\nPARENT_RESULT " + json.dumps(report, ensure_ascii=False)]
        ),
    )
    delegate = json.loads(
        p.cli(
            *follow(created, "delegate"),
            "--branch",
            "codex/worker",
            "--worktree",
            str(worktree),
            "--reason",
            "既存の回帰を優先するため委任する。",
        ).stdout
    )
    assert delegate["launch_state"] == "started"
    assert delegate["publication_error"] == "publication_failed"
    receipt = json.loads(p.cli(*follow(delegate, "receive-worker")).stdout)
    received = receipt["event"]
    assert received["kind"] == "worker_result" and received["head"] == head
    pr = p.pr(100, 10, head=head, branch="codex/worker")
    pr["body"] += "\n\n## 検証\n終了時にIssueのstateを確認する。"
    pr.update(mergeable=True, labels=[])
    state = p.state()
    state["prs"] = [pr]
    p.save(state)
    fake, calls = fake_reviewer(p)
    review = json.loads(
        p.cli(
            *follow(receipt, "review-request"),
            "--agent-exec",
            str(fake),
            "--reason",
            "差分と既存の回帰を正式に照合する。",
            entry=(
                "-c",
                """
from decision_logs import parent_commands
from parent import cli_impl

begin = parent_commands.begin

def unavailable_issue(number):
    raise OSError("audit issue snapshot unavailable")

def begin_without_snapshot(args, store, repo, parent, issue):
    return begin(args, store, repo, parent, unavailable_issue)

parent_commands.begin = begin_without_snapshot
raise SystemExit(cli_impl.main())
""",
            ),
        ).stdout
    )
    assert review["status"] == "requested", review
    assert review["publication_error"] == "publication_failed"
    wait_args = follow(review, "receive-worker")
    assert wait_args[:3] == ("receive-worker", "--run-id", review["review_run_id"])
    assert any(
        hint["command"] == "receive-worker" and hint["arguments"] == {"timeout": 300}
        for hint in review["next_actions"]
    )
    merged = json.loads(p.cli(*wait_args).stdout)
    merge = merged["event"]
    assert merge["kind"] == "completed" and merge["merges"][0]["head"] == head
    prompt = json.loads(calls.read_text())["prompt"]
    assert "fixture回帰7件に合格" in prompt
    assert "終了時にIssueのstateを確認する。" in prompt
    template = json.loads(p.cli(*follow(merged, "acceptance-template")).stdout)
    assert template["facts"]["blocked"] is None
    assert template["facts"]["targets"] == [
        {"number": 10, "state": "closed", "state_reason": "completed"}
    ]
    assert template["facts"]["pending_workers"] == []
    assert template["facts"]["merged_prs"][0]["post_merge"]["head"] == head
    spec = template["input"]
    for item in spec["acceptance"]:
        item.update(
            state="met", evidence="PR #100の回帰7件と、Issue #10の終了を確認した。"
        )
    ended = json.loads(
        p.cli(*follow(template, "release"), stdin=json.dumps(spec)).stdout
    )
    assert ended["next_actions"][0]["command"] == "assignments"
    assert ended["assignment"] == "ended"
    assert ended["completion"]["acceptance"] == "completed"
    assert any(
        r["key"] == "completion" and r["state"] == "published"
        for r in ended["notifications"]
    )
    assert ended["publication_exit"]["remaining"]
    assert ended["publication_exit"]["recovery"]["actor"].endswith(
        "publications.service"
    )
    capture = importlib.import_module("decision_logs.capture")
    records = capture.status(state_dir(p), "o/r", 1, retry=True)["records"]
    decisions = [r["record"] for r in records if r["record"]["kind"] == "decision"]
    data = [r["data"] for r in decisions]
    reasons = {r["next_actions"][0]["summary"]: r["reason"] for r in data}
    assert reasons["parent.delegate"] == "既存の回帰を優先するため委任する。"
    assert reasons["parent.review-request"] == "差分と既存の回帰を正式に照合する。"
    review_decision = next(
        row
        for row in decisions
        if row["data"]["next_actions"][0]["summary"] == "parent.review-request"
    )
    assert [e["kind"] for e in review_decision["data"]["basis"]] == ["unavailable"]
    (input_id,) = review_decision["data"]["inputs"]
    input_record = next(
        row["record"] for row in records if row["record"]["id"] == input_id
    )
    assert (
        input_record["kind"] == "result" and input_record["data"]["action_id"] is None
    )
    log = importlib.import_module("decision_logs.journal").Journal(
        state_dir(p), "o/r", 1
    )
    ready = {
        row["record"]["id"] for row in log.preview_publication(retry=True)["payloads"]
    }
    assert {review_decision["id"], input_id} <= ready
    assert "PR #100の回帰7件" in reasons["parent.release"]


def test_missing_verification_reaches_review_without_accepting_the_artifact(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    policy = importlib.import_module("parent.policy")
    remote = p.state()
    parent = remote["issues"]["1"]
    parent["body"] = policy.replace_section(
        parent["body"], "全体の完了条件", "- [ ] 受入証拠を照合する。"
    )
    p.save(remote)
    numbers, fake, calls = prepared(p)
    remote = p.state()
    remote["prs"][0]["body"] = "Closes #10\n\n## 未実施\n回帰テストは未実施。"
    p.save(remote)
    reviewed = request(p, numbers, fake)
    assert reviewed["status"] == "completed"
    assert (
        "対象HEADの構造化された検証結果は未確認。"
        in json.loads(calls.read_text())["prompt"]
    )
    result = json.loads(p.cli("reconcile").stdout)
    assert result["tasks"][0]["artifacts_accepted"] is False
    template = json.loads(p.cli("acceptance-template").stdout)
    assert "current result verification missing" in template["facts"]["blocked"]
    spec = template["input"]
    for outcome in spec["acceptance"]:
        outcome.update(state="met", evidence="対象PRを確認した。")
    rejected = p.cli("release", "--ended", "--spec", p.spec(spec), ok=False)
    assert "current result verification missing" in rejected.stderr
    capture = importlib.import_module("decision_logs.capture")
    records = capture.status(state_dir(p), "o/r", 1)["records"]
    assert not any(
        row["record"]["kind"] == "result"
        and row["record"]["data"]["summary"].startswith("parent.review-request: PRs=")
        for row in records
    )
