"""Recover a paused progression through the public parent CLI."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import Any

from tests.e2e.agents_ops.test_knowledge_merge import (
    RECORD,
    acceptance_evidence,
    execution_evidence,
    merge_request,
    pr_with_paths,
    successful_run,
)
from tests.e2e.agents_ops.test_manual_worker_runs import latest, manual, run, store
from tests.e2e.agents_ops.test_manual_worker_runs import reserved as reserved
from tests.e2e.agents_ops.test_parent_session import ParentEnv, run_git
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.e2e.agents_ops.test_progression_cli import (
    fake_reviewer,
    join_controller,
    prepared,
    progression_path,
    request,
)


def conflicted(p: ParentEnv) -> None:
    remote = p.state()
    remote["prs"][0]["mergeable"] = False
    p.save(remote)


def revise_agreement(p: ParentEnv) -> None:
    p.cli(
        "agree",
        "--spec",
        p.spec(
            {
                "purpose": "変更後の目的",
                "scope": "現在の子Issue",
                "behavior": "再合意した要件を実装する",
                "acceptance": "変更後の受入条件で検証する",
                "human_confirmation": "変更後の条件で進めてください。",
            }
        ),
    )


def rebind_spec(p: ParentEnv, *, child: int = 10, **fields: Any) -> dict[str, Any]:
    pr = p.state()["prs"][0]
    basis = json.loads(p.cli("status").stdout)["execution_basis"]
    digest = import_module("parent.policy").digest
    return {
        "schema_version": 1,
        "execution_basis_sha256": digest(basis),
        "reason": "現行の条件とPRを照合した。",
        "prs": [
            {
                "number": pr["number"],
                "head_sha": pr["head"]["sha"],
                "base_sha": pr["base"]["sha"],
                "base_ref": pr["base"]["ref"],
                "issues": [child],
                **fields,
            }
        ],
    }


def test_revised_agreement_requires_an_explicit_rebind(parent_env: ParentEnv) -> None:
    p = parent_env
    numbers, fake, calls = prepared(p)
    conflicted(p)
    initial = request(p, numbers, fake)
    assert initial["status"] == "parent_wait"
    assert initial["review"]["result"]["verdict"] == "approve"
    path = progression_path(p, initial)
    join_controller(path)
    before = path.read_bytes()
    revise_agreement(p)

    rejected = p.cli(
        "merge-continue",
        "--run-id",
        initial["review_run_id"],
        "--instruction-file",
        p.note("再合意された条件で続行する。"),
        ok=False,
    )
    assert "progression execution authority changed" in rejected.stderr
    assert path.read_bytes() == before

    remote = p.state()
    remote["prs"][0]["mergeable"] = True
    p.save(remote)
    spec = rebind_spec(p, child=10)
    spec["review_instruction"] = "再合意した全体の受入条件を確認する。"
    result = json.loads(
        p.cli(
            "merge-rebind",
            "--run-id",
            initial["review_run_id"],
            "--spec",
            p.spec(spec),
        ).stdout
    )
    assert result["status"] == "parent_wait"
    assert result["review"] == {
        "stage": "requested",
        "round": 2,
        "rebind_heads": {str(numbers[0]): spec["prs"][0]["head_sha"]},
    }
    assert result["review_history"][0]["result"]["verdict"] == "approve"
    assert len(calls.read_text().splitlines()) == 1
    assert not any(call[:2] == ["pr", "merge"] for call in p.calls())

    Path(p.env["REVIEW_AGENT_OUTPUT"]).write_text(
        json.dumps(
            {
                "verdict": "major",
                "summary": "変更後の受入条件の不具合",
                "major": [
                    {"prs": numbers, "title": "新条件の修正", "detail": "修正と再検証"}
                ],
            }
        )
    )
    resumed = json.loads(
        p.cli(
            "merge-continue",
            "--run-id",
            initial["review_run_id"],
            "--instruction-file",
            p.note("再合意の根拠で続行する。"),
            "--wait",
        ).stdout
    )
    assert resumed["review_run_id"] == initial["review_run_id"]
    assert resumed["review"]["result"]["verdict"] == "major"
    assert len(calls.read_text().splitlines()) == 2
    assert not any(call[:2] == ["pr", "merge"] for call in p.calls())
    join_controller(path)

    tree = p.repo / ".claude/worktrees/pr-0"
    (tree / "fix.txt").write_text("corrected for the revised requirement\n")
    run_git(tree, "add", "fix.txt")
    run_git(tree, "commit", "-m", "Address the new requirement")
    remote = p.state()
    fixed_head = remote["prs"][0]["head"]["sha"] = run_git(tree, "rev-parse", "HEAD")
    p.save(remote)
    done = json.loads(
        p.cli(
            "merge-continue",
            "--run-id",
            initial["review_run_id"],
            "--instruction-file",
            p.note("修正と変更後の受入条件の検証を確認した。"),
            "--wait",
        ).stdout
    )
    assert done["status"] == "completed"
    assert done["prs"][0]["merge_head"] == fixed_head
    assert len(calls.read_text().splitlines()) == 2
    assert p.state()["issues"]["10"]["state_reason"] == "completed"


def test_gate_recovers_retargeted_pr_with_verified_creator(reserved: ParentEnv) -> None:
    p = reserved
    fake, calls = fake_reviewer(p)
    worktree = p.repo / ".claude/worktrees/worker"
    (p.repo / "AGENTS.md").write_text("# Test repository rules\n")
    run_git(p.repo, "add", "AGENTS.md")
    run_git(p.repo, "commit", "-m", "base review rules")
    run_git(worktree, "merge", "--ff-only", "main")
    (worktree / "fix.txt").write_text("the worker's implementation\n")
    run_git(worktree, "add", "fix.txt")
    run_git(worktree, "commit", "-m", "Implement the worker target")
    run(p)
    worker_run = latest(p)
    registry = store(p)
    with registry.locked():
        # This PR's older progression predates its worker record being linked.
        task = registry.parents["o/r#1"]["tasks"].pop("10")
        registry.save()
    n = 42
    pr = p.pr(n, 10, run_git(worktree, "rev-parse", "HEAD"), branch="codex/worker")
    pr["base"]["ref"] = "stacked"
    pr.update(
        mergeable=True,
        labels=[],
        statusCheckRollup=[
            {
                "__typename": "CheckRun",
                "name": "Python",
                "status": "COMPLETED",
                "conclusion": "SUCCESS",
            },
        ],
    )
    remote = p.state()
    remote["prs"] = [pr]
    p.save(remote)
    initial = request(p, [n], fake)
    path = progression_path(p, initial)
    join_controller(path)
    before = path.read_bytes()
    target = json.loads(before)["targets"][str(n)]
    assert target["stage"] == "parent_wait"
    assert target["reason"] == "PR has no registered creating Codex worker"
    assert (
        target["attempts"][0]["details"]["reason"]
        == "PR base is not the repository default branch"
    )
    assert not any(call[:2] == ["pr", "merge"] for call in p.calls())

    calls_before = p.calls()
    registry_before = registry.read_data()
    parked = json.loads(p.cli("merge-parked", parent=None).stdout)
    assert parked["errors"] == []
    assert len(parked["runs"]) == 1
    row = parked["runs"][0]
    assert row["review_run_id"] == initial["review_run_id"]
    assert row["prs"] == [
        {
            "number": n,
            "reason": target["reason"],
            "operations": [
                "merge-status",
                "inspect-worker",
                "merge-rebind",
                "merge-continue",
            ],
        }
    ]
    assert json.loads(p.cli("merge-parked", parent="2").stdout)["runs"] == []
    assert registry.read_data() == registry_before
    assert path.read_bytes() == before
    assert p.calls() == calls_before

    remote = p.state()
    remote["prs"][0]["base"]["ref"] = "main"
    p.save(remote)
    recorded = json.loads(
        manual(
            p,
            "record-worker-run",
            "--child",
            "10",
            "--existing-pr",
            str(n),
            "--run-dir",
            str(worker_run),
        ).stdout
    )
    assert recorded["pr"] == n
    assert recorded["delegation_id"] == task["delegation_id"]
    spec = rebind_spec(p, worker_child=10)
    args = (
        "merge-rebind",
        "--run-id",
        initial["review_run_id"],
        "--spec",
        p.spec(spec),
    )
    lease = import_module("lib.ops_review.review_locks").pr_lease
    with lease(registry.directory, "o/r", n):
        blocked = p.cli(*args, ok=False)
    assert "already has an active progression" in blocked.stderr
    assert path.read_bytes() == before
    invalid = {**spec, "prs": [{**spec["prs"][0], "base_ref": "stacked"}]}
    refused = p.cli(*args[:-1], p.spec(invalid), ok=False)
    assert "current HEAD/base differs" in refused.stderr
    assert path.read_bytes() == before
    p.spec(spec)
    rebound = json.loads(manual(p, *args).stdout)
    assert rebound["status"] == "parent_wait"
    assert rebound["review"]["round"] == 1
    assert rebound["rebindings"][0]["review_restarted"] is False
    worker = json.loads(path.read_bytes())["targets"][str(n)]["worker"]
    assert worker["delegation_id"] == task["delegation_id"]
    assert worker["child"] == 10
    assert not any(call[:2] == ["pr", "merge"] for call in p.calls())

    rebound_bytes = path.read_bytes()
    remote = p.state()
    remote["prs"][0]["closing_refs"] = [["o/r", 2]]
    p.save(remote)
    changed = p.cli(
        "merge-continue",
        "--run-id",
        initial["review_run_id"],
        "--instruction-file",
        p.note("現在の閉鎖先を照合する。"),
        ok=False,
    )
    assert "GitHub closing targets differ" in changed.stderr
    assert path.read_bytes() == rebound_bytes
    remote["prs"][0].pop("closing_refs")
    p.save(remote)

    done = json.loads(
        manual(
            p,
            "merge-continue",
            "--run-id",
            initial["review_run_id"],
            "--instruction-file",
            p.note("baseの変更と作成workerを確認した。"),
            "--wait",
        ).stdout
    )
    assert done["status"] == "completed"
    assert done["review_run_id"] == initial["review_run_id"]
    assert p.state()["issues"]["10"]["state_reason"] == "completed"
    assert len(calls.read_text().splitlines()) == 1
    assert json.loads(p.cli("merge-parked").stdout)["runs"] == []


def test_review_preflight_collects_readiness_and_planned_closing_errors(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    numbers, _, _ = prepared(p)
    remote = p.state()
    remote["prs"][0].update(draft=True, body="Refs #10")
    p.save(remote)
    start = json.loads(p.cli("review-preflight", "--issues", "10").stdout)
    assert start["work_issues"] == [10]
    wrong = p.cli("review-preflight", "--issues", "1", ok=False)
    assert (
        "planned closing Issues outside the current work targets: [1]" in wrong.stdout
    )
    before = store(p).read_data()
    response = p.cli(
        "review-preflight", "--issues", "10", "--prs", str(numbers[0]), ok=False
    )
    result = json.loads(response.stdout)
    assert response.returncode == 2
    assert any("is a draft" in error for error in result["prs"][0]["errors"])
    assert "review requires related open PRs" in result["prs"][0]["errors"]
    assert (
        "planned closing Issues not declared by selected PRs: [10]" in result["errors"]
    )
    assert p.state() == remote
    assert store(p).read_data() == before


def test_knowledge_preflight_reports_evidence_and_linkage_together(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    prepared(p)
    remote = p.state()
    pr = pr_with_paths(p, 100, [RECORD])
    pr["body"] = "Refs #2"
    remote["prs"] = [pr]
    p.save(remote)
    before = store(p).read_data()
    result = p.cli(
        "review-preflight",
        "--operation",
        "merge-knowledge",
        "--prs",
        "100",
        "--evidence-file",
        p.note(acceptance_evidence(pr, summary="未確認の結果")),
        ok=False,
    )
    report = json.loads(result.stdout)
    assert result.returncode == 2
    assert any("unverified or incomplete" in error for error in report["errors"])
    assert any(
        "missing the '## 実行証拠' section" in error
        for error in report["prs"][0]["errors"]
    )
    assert any(
        "reference the work Issue and its implementation PR" in error
        for error in report["prs"][0]["errors"]
    )
    assert store(p).read_data() == before
    assert p.state() == remote


def test_knowledge_rebind_uses_current_acceptance(parent_env: ParentEnv) -> None:
    p = parent_env
    prepared(p)
    remote = p.state()
    pr = pr_with_paths(p, 100, [RECORD])
    execution_evidence(pr)
    successful_run(p, remote, pr)
    remote["prs"] = [pr]
    p.save(remote)
    initial = merge_request(p, pr, AGENT_AUTO_MERGE="0")
    assert initial["status"] == "parent_wait"
    join_controller(progression_path(p, initial))
    revise_agreement(p)
    spec = rebind_spec(p)
    proof = acceptance_evidence(pr, summary="改訂後の条件で現HEADの記録を照合した。")
    spec["knowledge_evidence"] = json.loads(proof)
    rebound = json.loads(
        p.cli(
            "merge-rebind",
            "--run-id",
            initial["review_run_id"],
            "--spec",
            p.spec(spec),
        ).stdout
    )
    assert rebound["review"] == {"stage": "not_required", "round": 0}
    assert json.loads(rebound["evidence"]) == json.loads(proof)
    done = json.loads(
        p.cli(
            "merge-continue",
            "--run-id",
            initial["review_run_id"],
            "--instruction-file",
            p.note(proof),
            "--wait",
        ).stdout
    )
    assert done["status"] == "completed"
    assert done["review_run_id"] == initial["review_run_id"]
    assert p.state()["issues"]["10"]["state_reason"] == "completed"
