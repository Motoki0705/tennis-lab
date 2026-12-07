"""The parent operations that take one child from assignment through acceptance."""

from __future__ import annotations

import importlib
import json

from tests.e2e.agents_ops.test_manual_worker_runs import state_dir
from tests.e2e.agents_ops.test_parent_delegation import install_runner
from tests.e2e.agents_ops.test_parent_session import ParentEnv, run_git
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.e2e.agents_ops.test_progression_cli import fake_reviewer
from tests.e2e.agents_ops.test_worker_followup import prepare_service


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
    p.agreed()
    p.child("worker")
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
            "delegate",
            "--child",
            "10",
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
    received = json.loads(p.cli("receive-worker", "--timeout", "15").stdout)["event"]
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
            "review-request",
            "--prs",
            "100",
            "--agent-exec",
            str(fake),
            "--reason",
            "差分と既存の回帰を正式に照合する。",
        ).stdout
    )
    assert review["status"] == "requested", review
    assert review["publication_error"] == "publication_failed"
    merge = json.loads(
        p.cli(
            "receive-worker", "--run-id", review["review_run_id"], "--timeout", "20"
        ).stdout
    )["event"]
    assert merge["kind"] == "completed" and merge["merges"][0]["head"] == head
    prompt = json.loads(calls.read_text())["prompt"]
    assert "fixture回帰7件に合格" in prompt
    assert "終了時にIssueのstateを確認する。" in prompt
    template = json.loads(p.cli("acceptance-template").stdout)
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
    ended = json.loads(p.cli("release", "--ended", "--spec", p.spec(spec)).stdout)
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
    records = capture.status(state_dir(p), "o/r", 1)["records"]
    decisions = [
        r["record"]["data"] for r in records if r["record"]["kind"] == "decision"
    ]
    reasons = {r["next_actions"][0]["summary"]: r["reason"] for r in decisions}
    assert reasons["parent.delegate"] == "既存の回帰を優先するため委任する。"
    assert reasons["parent.review-request"] == "差分と既存の回帰を正式に照合する。"
    assert "PR #100の回帰7件" in reasons["parent.release"]
