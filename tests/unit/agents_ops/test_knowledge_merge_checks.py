"""Knowledge merge gate reads and local knowledge validation checks."""

from __future__ import annotations

import importlib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tests.unit.agents_ops.test_knowledge_ci import BASE, HEAD, OPS, commit_path, git
from tests.unit.agents_ops.test_knowledge_ci import git_repo as git_repo

EXECUTION_HEADING = "## 実行証拠\n\n"
EXECUTION_BLOCK = f'```json\n{{"head_sha": "{HEAD}", "status": "not_required"}}\n```'
TILDE_EXECUTION_BLOCK = EXECUTION_BLOCK.replace("```", "~~~~")


@pytest.fixture
def records(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(OPS))
    return importlib.import_module("lib.ops_review.knowledge_records")


@pytest.fixture
def pr() -> dict[str, Any]:
    repo = {"full_name": "o/r", "default_branch": "main"}
    return {
        "number": 12,
        "state": "open",
        "draft": False,
        "mergeable": True,
        "labels": [],
        "head": {"sha": HEAD, "ref": "codex/records", "repo": repo},
        "base": {"sha": BASE, "ref": "main", "repo": repo},
        "merge_commit_sha": "c" * 40,
        "body": "Closes #10",
    }


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        pytest.param(
            f"## 概要\n\n{EXECUTION_BLOCK}",
            "is missing the '## 実行証拠' section",
            id="missing-section",
        ),
        pytest.param(
            EXECUTION_HEADING,
            "requires a fenced 'json' code block",
            id="empty-section",
        ),
        pytest.param(
            EXECUTION_HEADING + EXECUTION_BLOCK.replace("```json", "```text"),
            "requires a fenced 'json' code block",
            id="wrong-fence-language",
        ),
        pytest.param(
            f"{EXECUTION_HEADING}補足の段落。\n\n{EXECUTION_BLOCK}",
            "has content outside the JSON code block",
            id="notes-before-block",
        ),
        pytest.param(
            f"{EXECUTION_HEADING}{EXECUTION_BLOCK}\n\n補足の段落。",
            "has content outside the JSON code block",
            id="notes-after-block",
        ),
        pytest.param(
            f"{EXECUTION_HEADING}{EXECUTION_BLOCK}\n\n{EXECUTION_BLOCK}",
            "has content outside the JSON code block",
            id="second-block",
        ),
        pytest.param(
            f"{EXECUTION_HEADING}補足の段落。\n\n  {EXECUTION_BLOCK}",
            "has content outside the JSON code block",
            id="notes-before-indented-block",
        ),
        pytest.param(
            f"{EXECUTION_HEADING}````markdown\n{EXECUTION_BLOCK}\n````",
            "requires a fenced 'json' code block",
            id="json-example-in-markdown-fence",
        ),
        pytest.param(
            f"{EXECUTION_HEADING}{TILDE_EXECUTION_BLOCK}\n\n補足の段落。",
            "has content outside the JSON code block",
            id="notes-after-tilde-block",
        ),
        pytest.param(
            EXECUTION_HEADING + TILDE_EXECUTION_BLOCK,
            "requires a fenced 'json' code block",
            id="tilde-block-only",
        ),
    ],
)
def test_pr_execution_evidence_diagnoses_section_format(
    monkeypatch: pytest.MonkeyPatch, body: str, reason: str
) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    evidence = importlib.import_module("lib.ops_review.knowledge_evidence")
    with pytest.raises(ValueError, match=reason):
        evidence._execution_body(body, HEAD)


def test_closing_reference_parser_includes_all_github_keywords(records: Any) -> None:
    body = (
        "Close #1, closes O/R#2, CLOSED #3\n"
        "fix #4, Fixes: o/r#5, FIXED https://github.com/O/R/issues/6\n"
        "Resolve #7, resolves <https://github.com/o/r/issues/8>, RESOLVED other/repo#9\n"
        "```text\nCloses #10\n```\n"
    )
    assert records.closing_references(body, "o/r") == {
        *(("o/r", n) for n in range(1, 9)),
        ("other/repo", 9),
    }


@pytest.mark.parametrize("second_head", [HEAD, "d" * 40])
def test_closing_issue_pages_must_describe_the_same_pr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    records: Any,
    pr: dict[str, Any],
    second_head: str,
) -> None:
    pr["body"] = "Closes #10\nCloses O/R#11"
    comparison = records.Comparison.from_pr(pr)

    def page(n: int, head: str, next_page: bool) -> dict[str, Any]:
        repo = {"nameWithOwner": "o/r"}
        return {
            "repository": {
                **repo,
                "pullRequest": {
                    "number": pr["number"],
                    "state": "OPEN",
                    "isDraft": False,
                    "body": pr["body"],
                    "headRefOid": head,
                    "baseRefName": "main",
                    "baseRefOid": BASE,
                    "closingIssuesReferences": {
                        "totalCount": 2,
                        "nodes": [{"number": n, "repository": repo}],
                        "pageInfo": {
                            "hasNextPage": next_page,
                            "endCursor": "next" if next_page else None,
                        },
                    },
                },
            }
        }

    graphql = Mock(side_effect=[page(10, HEAD, True), page(11, second_head, False)])
    gh = SimpleNamespace(repo="o/r", graphql=graphql)
    monkeypatch.setattr(records, "git", Mock(return_value=b""))
    if second_head == HEAD:
        assert records.closing_targets(
            gh, tmp_path, pr, head=comparison.head, base=comparison.base
        ) == {10, 11}
    else:
        with pytest.raises(ValueError, match="different PR snapshot"):
            records.closing_targets(
                gh, tmp_path, pr, head=comparison.head, base=comparison.base
            )
    assert [call.args[1]["after"] for call in graphql.call_args_list] == [None, "next"]


@pytest.mark.parametrize(
    ("fault", "status", "reason"),
    [
        ("ok", "success", None),
        ("invalid_scope", "failure", "PR test merge parents do not match"),
        ("validation_failed", "failure", "kg_validate failed"),
    ],
)
def test_verify_local_checks_scope_and_local_validators(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    records: Any,
    pr: dict[str, Any],
    fault: str,
    status: str,
    reason: str | None,
) -> None:
    classify = Mock(
        return_value=records.knowledge_ci.Scope(
            fault != "invalid_scope", "PR test merge parents do not match"
        )
    )
    validate = Mock(
        return_value=["kg_validate failed (exit 1): broken summary"]
        if fault == "validation_failed"
        else []
    )
    monkeypatch.setattr(records.knowledge_ci, "ensure_commits", Mock())
    monkeypatch.setattr(records.knowledge_ci, "classify_pr", classify)
    monkeypatch.setattr(records, "require_current_comparison", Mock())
    monkeypatch.setattr(records, "validate_local", validate)
    gh = SimpleNamespace(
        repo="o/r", get=Mock(return_value={"name": "main", "commit": {"sha": BASE}})
    )
    backend = SimpleNamespace(repo="o/r", gh=gh)
    comparison = records.Comparison.from_pr(pr)

    result = records.verify_local(backend, pr, comparison, root=tmp_path)

    assert result["status"] == status, result
    assert result["head"] == HEAD
    assert result["base_sha"] == BASE
    assert result["merge_sha"] == comparison.merge
    assert result["observed_main_sha"] == BASE
    if reason is None:
        assert result["reasons"] == []
        assert result["verified_base_sha"] == BASE
        assert result["verified_merge_sha"] == comparison.merge
    else:
        assert reason in result["reasons"][0]
    if fault == "invalid_scope":
        validate.assert_not_called()
    else:
        validate.assert_called_once_with(tmp_path, comparison)


@pytest.mark.parametrize("failing_script", [None, "kg_validate", "kg_repro_paths"])
def test_validate_local_runs_validators_in_detached_sparse_worktree(
    monkeypatch: pytest.MonkeyPatch,
    records: Any,
    git_repo: Path,
    failing_script: str | None,
) -> None:
    scripts = git_repo / ".agents/skills/knowledge-control/scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    validate_body = (
        "import os, sys\n"
        "assert 'KNOWLEDGE_DIR' not in os.environ\n"
        "assert '--check-summary' in sys.argv and '--base-ref' in sys.argv\n"
        + (
            "print('summary mismatch', file=sys.stderr); sys.exit(1)\n"
            if failing_script == "kg_validate"
            else ""
        )
    )
    repro_body = (
        "import os, sys\n"
        "assert 'KNOWLEDGE_DIR' not in os.environ\n"
        + (
            "print('bad repro path', file=sys.stderr); sys.exit(2)\n"
            if failing_script == "kg_repro_paths"
            else ""
        )
    )
    (scripts / "kg_validate.py").write_text(validate_body, encoding="utf-8")
    (scripts / "kg_repro_paths.py").write_text(repro_body, encoding="utf-8")
    git(git_repo, "add", ".agents/skills/knowledge-control/scripts")
    git(git_repo, "commit", "-m", "Add stub knowledge validators")
    base = git(git_repo, "rev-parse", "HEAD")

    git(git_repo, "switch", "-qc", "pr-branch", base)
    head = commit_path(git_repo, "knowledge/nodes/0001-record.md")
    merge = git(
        git_repo,
        "commit-tree",
        git(git_repo, "rev-parse", "HEAD^{tree}"),
        "-p",
        base,
        "-p",
        head,
        "-m",
        "test merge",
    )
    monkeypatch.setenv("KNOWLEDGE_DIR", "/should/not/leak")
    before_worktrees = git(git_repo, "worktree", "list", "--porcelain")

    errors = records.validate_local(git_repo, records.Comparison(head, base, merge))

    assert git(git_repo, "worktree", "list", "--porcelain") == before_worktrees
    if failing_script is None:
        assert errors == []
    elif failing_script == "kg_validate":
        assert len(errors) == 1
        assert "kg_validate failed (exit 1): summary mismatch" in errors[0]
    else:
        assert len(errors) == 1
        assert "kg_repro_paths failed (exit 2): bad repro path" in errors[0]


def test_divergent_comparison_base_is_rejected(records: Any, git_repo: Path) -> None:
    checked_base = git(git_repo, "rev-parse", "HEAD")
    comparison_base = commit_path(git_repo, "unrelated.txt")
    git(git_repo, "switch", "-qc", "current-main", checked_base)
    current_main = commit_path(git_repo, "other.txt")
    records.knowledge_ci.require_ancestor_base(git_repo, checked_base, current_main)
    with pytest.raises(ValueError, match="is not an ancestor.*Merge main"):
        records.require_current_comparison(
            git_repo,
            records.Comparison(HEAD, comparison_base, "c" * 40),
            checked_base=checked_base,
            checked_merge="d" * 40,
            current_main=current_main,
        )


def test_main_changing_knowledge_after_verification_keeps_the_verified_result(
    records: Any, git_repo: Path
) -> None:
    # No conflict means no refresh, even when main changed the same records.
    checked_base = git(git_repo, "rev-parse", "HEAD")
    comparison_base = commit_path(git_repo, "knowledge/summary.md")
    current_main = commit_path(git_repo, "knowledge/nodes/0002-other.md")
    records.require_current_comparison(
        git_repo,
        records.Comparison(HEAD, comparison_base, "c" * 40),
        checked_base=checked_base,
        checked_merge="d" * 40,
        current_main=current_main,
    )


@pytest.mark.parametrize(
    ("scenario", "reason"),
    [
        ("active-primary", "target_stopped: #1"),
        ("active-helper", "target_stopped: #1"),
        ("accepted", "target_stopped: #1"),
        ("no-formal-child", "target_stopped: #1"),
        ("closing-parent", "target_stopped: #1"),
        ("stopped-child", "target_stopped: #10"),
        ("needs-human", "needs-human: issues/1"),
    ],
)
def test_knowledge_merge_keeps_other_stops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    records: Any,
    scenario: str,
    reason: str,
) -> None:
    live = importlib.import_module("lib.ops_review.progression_backend")
    parent: dict[str, Any] = {"number": 1, "labels": [], "body": ""}
    child = {
        "number": 10,
        "labels": [],
        "body": "",
        "repository_url": "https://api.github.com/repos/o/r",
    }
    children = [child]
    task: dict[str, Any] = {
        "stopped": True,
        "delegated": True,
        "delegation_id": "before-split",
        "worker_ended": {"delegation_id": "before-split", "evidence": "Worker ended."},
    }
    tasks = {"1": task}
    target = {"number": 12, "issues": [], "related_issues": [10]}
    if scenario == "active-primary":
        del task["worker_ended"]
    elif scenario == "active-helper":
        task["helpers"] = {"helper": {"delegated": True, "delegation_id": "helper"}}
    elif scenario == "accepted":
        task["verification"] = {"evidence": "Previously accepted result."}
    elif scenario == "no-formal-child":
        # A saved PR target does not establish a current formal child relation.
        children = []
    elif scenario == "closing-parent":
        target.update(issues=[1], related_issues=[1])
    elif scenario == "stopped-child":
        tasks["10"] = {"stopped": True}
    elif scenario == "needs-human":
        parent["labels"] = [{"name": "needs-human"}]

    store = SimpleNamespace(directory=tmp_path, parents={"o/r#1": {"tasks": tasks}})
    store.consistent_snapshot = lambda: nullcontext(store)
    state = {
        "request": {"kind": live.KNOWLEDGE_MERGE, "repo": "o/r", "parent_issue": 1}
    }
    backend = live.LiveBackend(state, store)
    get = Mock(
        side_effect={
            "repos/o/r/issues/1": parent,
            "repos/o/r/issues/10": child,
            "repos/o/r/issues/1/sub_issues?per_page=1&page=1": children,
            "repos/o/r/pulls/12": {"number": 12, "labels": []},
        }.__getitem__
    )
    authorize = Mock()
    monkeypatch.setattr(backend.gh, "get", get)
    monkeypatch.setattr(backend, "authorize", authorize)

    assert backend.human(state, target) == reason
    authorize.assert_not_called()


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("head", "HEAD changed"),
        ("base", "cannot verify base ancestry"),
        ("stop", "needs-human"),
        ("mergeability_first", "mergeability_unknown"),
        ("mergeability_final", "mergeability_unknown"),
    ],
)
def test_merge_rechecks_the_last_observation_before_recording_intent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    records: Any,
    pr: dict[str, Any],
    fault: str,
    reason: str,
) -> None:
    live = importlib.import_module("lib.ops_review.progression_backend")
    store = importlib.import_module("parent.state").Store(tmp_path)
    backend = live.LiveBackend(
        {"request": {"repo": "o/r", "parent_issue": 1}, "checkout": str(tmp_path)},
        store,
    )
    target = {
        "number": 12,
        "branch": "codex/records",
        "base_ref": "main",
        "issues": [10],
    }
    verification = {
        "head": HEAD,
        "base_sha": BASE,
        "merge_sha": "c" * 40,
        "verified_base_sha": BASE,
        "verified_merge_sha": "c" * 40,
    }
    tip = BASE
    if fault == "head":
        pr["head"]["sha"] = "d" * 40
    elif fault == "base":
        tip = "d" * 40
    first = {**pr, "mergeable": None} if fault == "mergeability_first" else pr
    final = {**pr, "mergeable": None} if fault == "mergeability_final" else pr
    monkeypatch.setattr(backend, "pr", Mock(side_effect=[first, final]))
    monkeypatch.setattr(backend, "local", Mock(return_value=None))
    monkeypatch.setattr(
        backend, "human", Mock(return_value="needs-human" if fault == "stop" else None)
    )
    monkeypatch.setattr(records, "base_tip", Mock(return_value=tip))
    monkeypatch.setattr(records, "closing_targets", Mock(return_value={10}))
    monkeypatch.setattr(live.knowledge_evidence, "require_current", Mock())
    write = Mock()
    monkeypatch.setattr(backend.gh, "write", write)
    intent = Mock()
    with pytest.raises(live.MergeHold, match=reason) as exc:
        backend.merge_knowledge(backend.state, target, verification, intent)
    assert exc.value.retry is fault.startswith("mergeability_")
    write.assert_not_called()
    intent.assert_not_called()


def test_unknown_mergeability_during_merge_returns_to_gate_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    records: Any,
    pr: dict[str, Any],
) -> None:
    live = importlib.import_module("lib.ops_review.progression_backend")
    loop = importlib.import_module("lib.ops_review.progression")
    store = importlib.import_module("parent.state").Store(tmp_path)
    target = {
        "number": 12,
        "branch": "codex/records",
        "base_ref": "main",
        "head_sha": HEAD,
        "issues": [10],
    }
    request = {
        "schema_version": 4,
        "kind": "knowledge_merge",
        "review_run_id": "fixture",
        "repo": "o/r",
        "parent_issue": 1,
        "evidence": "fixture attestation",
        "prs": [target],
    }
    state = loop.new_state(request, owner="fixture", generation=1)
    state["checkout"] = str(tmp_path)
    path = tmp_path / "progressions" / state["id"] / "state.json"
    path.parent.mkdir(parents=True)
    loop.save(path, state)
    backend = live.LiveBackend(state, store)
    monkeypatch.setattr(
        backend,
        "pr",
        Mock(side_effect=[pr, {**pr, "mergeable": None}]),
    )
    monkeypatch.setattr(backend, "local", Mock(return_value=None))
    monkeypatch.setattr(backend, "dependency", Mock(return_value=True))
    monkeypatch.setattr(backend, "human", Mock(return_value=None))
    monkeypatch.setattr(records, "base_tip", Mock(return_value=BASE))
    monkeypatch.setattr(records, "closing_targets", Mock(return_value={10}))
    monkeypatch.setattr(live.knowledge_evidence, "require_current", Mock())
    monkeypatch.setattr(
        backend,
        "knowledge_verify",
        Mock(
            return_value={
                "status": "success",
                "reasons": [],
                "head": HEAD,
                "base_sha": BASE,
                "merge_sha": "c" * 40,
                "verified_base_sha": BASE,
                "verified_merge_sha": "c" * 40,
                "observed_main_sha": BASE,
            }
        ),
    )
    write = Mock()
    monkeypatch.setattr(backend.gh, "write", write)
    engine = loop.Engine(path, backend, clock=lambda: 10)
    engine.step(engine.state["targets"]["12"])
    saved = loop.read(path)["targets"]["12"]
    assert saved["stage"] == "gate_wait"
    assert "merge_head" not in saved
    write.assert_not_called()


def test_continuing_premerge_on_same_head_requires_current_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, records: Any, pr: dict[str, Any]
) -> None:
    progression = importlib.import_module("lib.ops_review.knowledge_progression")
    target = {"number": 12, "stage": "gate_wait", "head_sha": HEAD}
    state = {"checkout": str(tmp_path), "targets": {"12": target}}
    backend = SimpleNamespace(
        repo="o/r", pr=Mock(return_value=pr), shape=Mock(return_value=None)
    )
    monkeypatch.setattr(
        records, "assess", Mock(return_value=(None, records.Comparison.from_pr(pr)))
    )
    with pytest.raises(ValueError, match="requires a JSON object"):
        progression.refresh_evidence(backend, state, None, f"Verified {HEAD}")
    assert "evidence_head" not in target
