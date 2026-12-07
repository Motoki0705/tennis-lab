"""Recover a paused progression through the public parent CLI."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.agents_ops.test_knowledge_merge import (
    RECORD,
    acceptance_evidence,
    execution_evidence,
    merge_request,
    pr_with_paths,
)
from tests.e2e.agents_ops.test_manual_worker_runs import latest, manual, run, store
from tests.e2e.agents_ops.test_manual_worker_runs import reserved as reserved
from tests.e2e.agents_ops.test_parent_records_automation import follow
from tests.e2e.agents_ops.test_parent_session import ParentEnv, run_git
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.e2e.agents_ops.test_progression_cli import (
    fake_reviewer,
    join_controller,
    prepared,
    progression_path,
    request,
)
from tests.support.agents_ops.runtime_dev import use_repository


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
    state = p.state()
    state["prs"][0]["body"] += "\n\n## 検証\n元HEADでの回帰が成功した。"
    p.save(state)
    conflicted(p)
    initial = request(p, numbers, fake)
    assert initial["status"] == "parent_wait"
    assert initial["review"]["result"]["blockers"] == []
    path = progression_path(p, initial)
    join_controller(path)
    before = path.read_bytes()
    revise_agreement(p)

    rejected = p.cli(
        "merge-continue",
        "--instruction-file",
        p.note("再合意された条件で続行する。"),
        ok=False,
    )
    assert "progression execution authority changed" in rejected.stderr
    assert path.read_bytes() == before
    refusal = json.loads(rejected.stderr)
    assert refusal["error"] == "review_rebind_required"
    assert refusal["facts"]["run_id"] == initial["review_run_id"]

    remote = p.state()
    tree = p.repo / ".claude/worktrees/pr-0"
    (tree / "new-head.txt").write_text("revised implementation\n")
    run_git(tree, "add", "new-head.txt")
    run_git(tree, "commit", "-m", "Implement the revised agreement")
    remote["prs"][0]["head"]["sha"] = run_git(tree, "rev-parse", "HEAD")
    remote["prs"][0]["body"] = "Closes #10"
    remote["prs"][0]["mergeable"] = True
    p.save(remote)
    template = json.loads(p.cli(*follow(refusal, "merge-rebind")).stdout)
    assert path.read_bytes() == before
    spec = template["input"]
    expected = rebind_spec(p, child=10)
    assert spec["prs"] == expected["prs"]
    assert spec["execution_basis_sha256"] == expected["execution_basis_sha256"]
    spec["reason"] = expected["reason"]
    spec["review_instruction"] = "再合意した全体の受入条件を確認する。"
    result = json.loads(
        p.cli(
            *follow(template, "merge-rebind"),
            stdin=json.dumps(spec),
        ).stdout
    )
    assert result["status"] == "parent_wait"
    assert result["review"] == {
        "stage": "requested",
        "round": 2,
        "rebind_heads": {str(numbers[0]): spec["prs"][0]["head_sha"]},
    }
    assert result["review_history"][0]["result"]["blockers"] == []
    assert len(calls.read_text().splitlines()) == 1
    assert not any(call[:2] == ["pr", "merge"] for call in p.calls())

    Path(p.env["REVIEW_AGENT_OUTPUT"]).write_text(
        json.dumps(
            {
                "minors": [],
                "unchecked": [],
                "summary": "変更後の受入条件の不具合",
                "blockers": [
                    {"prs": numbers, "title": "新条件の修正", "detail": "修正と再検証"}
                ],
            }
        )
    )
    resumed = json.loads(
        p.cli(
            *follow(result, "merge-continue"),
            "--wait",
            stdin="再合意の根拠で続行する。",
        ).stdout
    )
    assert resumed["review_run_id"] == initial["review_run_id"]
    assert resumed["review"]["result"]["blockers"]
    assert len(calls.read_text().splitlines()) == 2
    original, new = (json.loads(line) for line in calls.read_text().splitlines())
    assert "元HEADでの回帰が成功した。" in original["prompt"]
    assert "元HEADでの回帰が成功した。" not in new["prompt"]
    assert new["context"]["prs"][0]["pr"]["head"]["sha"] == spec["prs"][0]["head_sha"]
    assert not any(call[:2] == ["pr", "merge"] for call in p.calls())
    join_controller(path)

    (tree / "fix.txt").write_text("corrected for the revised requirement\n")
    run_git(tree, "add", "fix.txt")
    run_git(tree, "commit", "-m", "Address the new requirement")
    remote = p.state()
    fixed_head = remote["prs"][0]["head"]["sha"] = run_git(tree, "rev-parse", "HEAD")
    reviewed_head = spec["prs"][0]["head_sha"]
    remote["prs"][0]["advance_base_after_pull_reads"] = {
        "sha": reviewed_head,
        "remaining": 3,
    }
    p.save(remote)
    blocked = json.loads(
        p.cli(
            "merge-continue",
            "--run-id",
            initial["review_run_id"],
            "--blocker-decisions",
            p.spec(
                {
                    "schema_version": 1,
                    "decisions": [
                        {
                            "pr": numbers[0],
                            "id": "R2-B1",
                            "action": "confirm_fix",
                            "head_sha": fixed_head,
                            "reason": "受入条件の修正を確認する。",
                            "verification": [
                                {"status": "passed", "summary": "回帰テストに合格"}
                            ],
                        }
                    ],
                }
            ),
            "--wait",
        ).stdout
    )
    assert blocked["status"] == "parent_wait"
    assert "comparison changed" in blocked["prs"][0]["reason"]
    assert blocked["prs"][0]["rebound_head"] == fixed_head
    assert blocked["prs"][0]["head_sha"] == fixed_head
    assert blocked["prs"][0]["merge_base_sha"] != reviewed_head
    assert len(blocked["prs"][0]["attempts"]) == len(initial["prs"][0]["attempts"])
    assert not any(call[:2] == ["pr", "merge"] for call in p.calls())
    join_controller(path)

    spec = rebind_spec(p)
    spec["review_instruction"] = "main の前進後の比較を確認する。"
    rebound = json.loads(
        p.cli(
            "merge-rebind", "--run-id", initial["review_run_id"], "--spec", p.spec(spec)
        ).stdout
    )
    assert rebound["review"]["round"] == 3
    Path(p.env["REVIEW_AGENT_OUTPUT"]).write_text(
        json.dumps({"summary": "新比較を確認", "blockers": [], "minors": [], "unchecked": []})
    )
    done = json.loads(
        p.cli(
            "merge-continue",
            "--run-id",
            initial["review_run_id"],
            "--instruction-file",
            p.note("新しい比較で続行する。"),
            "--wait",
        ).stdout
    )
    assert done["status"] == "completed"
    assert done["prs"][0]["merge_head"] == fixed_head
    assert len(calls.read_text().splitlines()) == 3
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
    n = 42
    head = run_git(worktree, "rev-parse", "HEAD")
    run(p, MANUAL_PLANNING_FINAL=f"成果PR https://github.com/o/r/pull/{n}\nHEAD {head}")
    worker_run = latest(p)
    registry = store(p)
    with registry.locked():
        # This PR's older progression predates its worker record being linked.
        task = registry.parents["o/r#1"]["tasks"].pop("10")
        registry.save()
    pr = p.pr(n, 10, head, branch="codex/worker")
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
                "worker-diagnostics",
                "merge-abandon (closed without merge)",
                "merge-rebind",
                "merge-continue",
            ],
            "repair_usage": {
                "repairs": 0,
                "not_started": 1,
                "verification_waits": 0,
                "verification_resumes": 0,
            },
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


def test_existing_pr_worker_rejects_a_run_from_another_issue(
    reserved: ParentEnv,
) -> None:
    p = reserved
    head = run_git(p.repo / ".claude/worktrees/worker", "rev-parse", "HEAD")
    run(p, MANUAL_PLANNING_FINAL=f"成果PR https://github.com/o/r/pull/42\nHEAD {head}")
    worker_run = latest(p)
    p.child("other-work")
    registry = store(p)
    with registry.locked():
        registry.parents["o/r#1"]["tasks"].pop("10")
        registry.save()
    # This checkout now has the PR and closing Issue for a different task.
    pr = p.pr(43, 11, head, branch="codex/worker")
    remote = p.state()
    remote["prs"] = [pr]
    p.save(remote)
    before = registry.read_data()

    response = manual(
        p,
        "record-worker-run",
        "--child",
        "11",
        "--existing-pr",
        "43",
        "--run-dir",
        str(worker_run),
        ok=False,
    )
    assert "saved worker delegation and PR result" in response.stderr
    assert registry.read_data() == before

    tree = p.repo / ".claude/worktrees/worker"
    (tree / "later.txt").write_text("work added after the runner ended\n")
    run_git(tree, "add", "later.txt")
    run_git(tree, "commit", "-m", "Worktree reused after the recorded turn")
    remote["prs"] = [
        p.pr(42, 10, run_git(tree, "rev-parse", "HEAD"), branch="codex/worker")
    ]
    p.save(remote)
    stale = manual(
        p,
        "record-worker-run",
        "--child",
        "10",
        "--existing-pr",
        "42",
        "--run-dir",
        str(worker_run),
        ok=False,
    )
    assert "saved worker delegation and PR result" in stale.stderr
    assert registry.read_data() == before


def test_automatic_repair_persists_the_rebound_comparison(
    parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = parent_env
    tree = p.worktree("repair")
    (tree / "change.txt").write_text("before the repair\n")
    run_git(tree, "add", "change.txt")
    run_git(tree, "commit", "-m", "First reviewed change")
    original = run_git(tree, "rev-parse", "HEAD")
    pr = p.pr(42, 10, original, branch="codex/repair")
    remote = p.state()
    remote["prs"] = [pr]
    p.save(remote)
    for key, value in p.env.items():
        monkeypatch.setenv(key, value)
    use_repository(monkeypatch, p.repo)
    module = import_module("lib.ops_review.progression")
    live = import_module("lib.ops_review.progression_backend")
    entry, _ = import_module("parent.snapshot").snapshot(pr)
    state = module.new_state(
        {
            "schema_version": 4,
            "review_run_id": "parent-1-" + "0" * 32,
            "repo": "o/r",
            "parent_issue": 1,
            "prs": [{**entry, "issues": [10]}],
        },
        owner="fixture",
        generation=1,
    )
    state["checkout"] = str(p.repo)
    target = state["targets"]["42"]
    target.update(
        stage="repair_pending", attempts=[{"id": "repair-1"}], rebound_head=original
    )
    engine = module.Engine(
        p.root / "repair-state.json", live.LiveBackend(state, store(p)), state=state
    )
    (tree / "change.txt").write_text("after the repair\n")
    run_git(tree, "commit", "-am", "Fix the reported issue")
    fixed = pr["head"]["sha"] = run_git(tree, "rev-parse", "HEAD")
    p.save(remote)

    engine.repaired(target, {"outcome": "repaired", "head_sha": fixed})
    saved = module.read(engine.path)["targets"]["42"]
    assert saved["head_sha"] == saved["rebound_head"] == fixed
    assert saved["merge_base_sha"] == entry["merge_base_sha"]
    advanced = {**pr, "base": {**pr["base"], "sha": original}}
    assert "comparison changed" in engine.backend.rebound_comparison_error(
        saved, advanced
    )


@pytest.mark.parametrize("operation", ["review-request", "merge-knowledge"])
def test_preflight_and_request_refuse_another_open_branch(
    reserved: ParentEnv, operation: str
) -> None:
    p = reserved
    fake, calls = fake_reviewer(p)
    run(p)
    pr = (
        pr_with_paths(p, 42, [RECORD])
        if operation == "merge-knowledge"
        else p.pr(42, 10)
    )
    pr["head"]["ref"] = "codex/worker"
    pr["labels"] = []
    if operation == "merge-knowledge":
        execution_evidence(pr)
    evidence = (
        acceptance_evidence(pr) if operation == "merge-knowledge" else "現HEADの証拠"
    )
    remote = p.state()
    remote["prs"] = [pr, p.pr(43, 10, branch="codex/other")]
    p.save(remote)
    before = store(p).read_data()
    evidence_args = ("--evidence-file", p.note(evidence))
    preview = manual(
        p,
        "review-preflight",
        "--operation",
        operation,
        "--prs",
        "42",
        *evidence_args,
        ok=False,
    )
    review_options = (
        (*p.review_flags(), "--instruction", "確認する。", "--agent-exec", str(fake))
        if operation == "review-request"
        else ()
    )
    actual = manual(
        p, operation, "--prs", "42",
        *(evidence_args if operation == "merge-knowledge" else review_options),
        ok=False,
    )
    reason = "result PR branch differs from delegated branch"
    assert reason in json.loads(preview.stdout)["errors"]
    assert reason in actual.stderr
    assert store(p).read_data() == before
    assert p.state() == remote
    assert not calls.read_text()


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


def test_knowledge_revocation_during_final_read_prevents_submission(
    parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = parent_env
    prepared(p)
    remote = p.state()
    pr = pr_with_paths(p, 100, [RECORD])
    execution_evidence(pr)
    remote["prs"] = [pr]
    p.save(remote)
    initial = merge_request(p, pr, AGENT_AUTO_MERGE="0")
    path = progression_path(p, initial)
    join_controller(path)
    spec = rebind_spec(p)
    spec["knowledge_evidence"] = json.loads(acceptance_evidence(pr))
    p.cli("merge-rebind", "--run-id", initial["review_run_id"], "--spec", p.spec(spec))
    state = json.loads(path.read_bytes())
    for key, value in p.env.items():
        monkeypatch.setenv(key, value)
    use_repository(monkeypatch, p.repo)
    live = import_module("lib.ops_review.progression_backend")
    backend = live.LiveBackend(state, store(p))
    verification = backend.knowledge_verify(pr)
    assert verification["status"] == "success"
    base_tip = live.knowledge_records.base_tip
    observations = []
    intents = []

    def revoke_during_base_read(gh: Any, branch: str) -> str:
        result = str(base_tip(gh, branch))
        p.cli(
            "basis-revoke", "--reason-file", p.note("最終照会中に実行根拠を取り消す。")
        )
        observations.append(result)
        return result

    monkeypatch.setattr(live.knowledge_records, "base_tip", revoke_during_base_read)
    with pytest.raises(live.MergeHold, match="有効な実行根拠がありません"):
        backend.merge_knowledge(
            state,
            state["targets"]["100"],
            verification,
            lambda base, verified: intents.append((base, verified)),
        )
    assert len(observations) == 1
    assert not intents
    assert not any("repos/o/r/pulls/100/merge" in call for call in p.calls())
