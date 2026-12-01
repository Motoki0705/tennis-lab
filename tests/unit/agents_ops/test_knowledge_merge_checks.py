"""Knowledge merge gate reads and the worker's CI lane during rollout."""

from __future__ import annotations

import importlib
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tests.unit.agents_ops.test_knowledge_ci import BASE, HEAD, OPS, commit_path, git
from tests.unit.agents_ops.test_knowledge_ci import git_repo as git_repo
from tests.unit.agents_ops.test_knowledge_ci import record as record
from tests.unit.agents_ops.test_knowledge_ci import workflow_run as workflow_run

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
        ("queued", "pending", "PR run is pending"),
        ("failed", "failure", "conclusion: failure"),
        ("invalid_comparison", "failure", "PR test merge parents do not match"),
        ("head", "failure", "result head_sha does not match"),
        ("test_merge", "failure", "result merge_sha does not match"),
        ("attempt", "failure", "result run_attempt does not match"),
        ("corrupt", "failure", "Expecting value"),
    ],
)
def test_actions_observation_uses_only_latest_run_and_its_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    records: Any,
    pr: dict[str, Any],
    record: dict[str, object],
    workflow_run: dict[str, object],
    fault: str,
    status: str,
    reason: str,
) -> None:
    newest = {**workflow_run, "run_number": 42, "head_branch": pr["head"]["ref"]}
    older = {**newest, "run_number": 41, "id": 139}
    if fault == "queued":
        newest.update(status="queued", conclusion=None)
    elif fault == "failed":
        newest.update(conclusion="failure")
    elif fault == "invalid_comparison":
        record["base_sha"] = "d" * 40
    elif fault == "head":
        record["head_sha"] = "d" * 40
    elif fault == "test_merge":
        record["merge_sha"] = "d" * 40
    elif fault == "attempt":
        record["run_attempt"] = 1
    body = b"!" if fault == "corrupt" else json.dumps(record).encode()
    download = Mock(return_value=body)
    monkeypatch.setattr(records, "result_bytes", download)
    classify = Mock(
        return_value=records.knowledge_ci.Scope(
            fault != "invalid_comparison", "PR test merge parents do not match"
        )
    )
    monkeypatch.setattr(records.knowledge_ci, "ensure_commits", Mock())
    monkeypatch.setattr(records.knowledge_ci, "classify_pr", classify)
    main = "e" * 40 if fault in {"queued", "failed"} else BASE
    gh = SimpleNamespace(
        repo="o/r", get=Mock(return_value={"name": "main", "commit": {"sha": main}})
    )
    backend = SimpleNamespace(
        repo="o/r", gh=gh, paged=Mock(return_value=[older, newest])
    )
    result = records.observe_ci(
        backend, pr, records.Comparison.from_pr(pr), root=tmp_path
    )
    assert result["status"] == status, result
    assert reason in result["reasons"][0]
    assert result["run"]["id"] == 141
    assert result["observed_main_sha"] == main
    if fault in {"queued", "failed"}:
        download.assert_not_called()
    else:
        download.assert_called_once_with(backend, newest)
    if fault in {"invalid_comparison", "test_merge"}:
        classify.assert_called_once_with(
            tmp_path,
            head_sha=HEAD,
            base_sha=record["base_sha"],
            merge_sha=record["merge_sha"],
        )
    else:
        classify.assert_not_called()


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


def test_main_changing_knowledge_after_ci_keeps_the_verified_result(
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


def test_knowledge_artifact_http_outage_reaches_controller_retry(
    tmp_path: Path, records: Any, pr: dict[str, Any], workflow_run: dict[str, Any]
) -> None:
    GitHubHTTPError = importlib.import_module("issues.cli").GitHubHTTPError
    run = {**workflow_run, "run_number": 42, "head_branch": pr["head"]["ref"]}
    gh = SimpleNamespace(
        repo="o/r", get=Mock(return_value={"name": "main", "commit": {"sha": BASE}})
    )
    error = GitHubHTTPError("artifacts", 502, "bad gateway")
    backend = SimpleNamespace(repo="o/r", gh=gh, paged=Mock(side_effect=[[run], error]))
    with pytest.raises(GitHubHTTPError, match="HTTP 502"):
        records.observe_ci(backend, pr, records.Comparison.from_pr(pr), root=tmp_path)


@pytest.mark.parametrize("fault", ["missing", "expired", "ambiguous", "corrupt_zip"])
def test_knowledge_artifact_must_be_live_unique_and_readable(
    records: Any,
    monkeypatch: pytest.MonkeyPatch,
    workflow_run: dict[str, Any],
    fault: str,
) -> None:
    artifact = {
        "name": "knowledge-records-141-2",
        "id": 25,
        "expired": fault == "expired",
        "size_in_bytes": 40,
    }
    matches = {
        "missing": [{"name": "knowledge-records-141-1"}],
        "ambiguous": [artifact, {**artifact, "id": 26}],
    }.get(fault, [artifact])
    backend = SimpleNamespace(repo="o/r", paged=Mock(return_value=matches))
    download = Mock(return_value=SimpleNamespace(returncode=0, stdout=b"not a ZIP"))
    monkeypatch.setattr(records.subprocess, "run", download)
    with pytest.raises(
        ValueError,
        match="artifact ZIP" if fault == "corrupt_zip" else "one live Actions artifact",
    ):
        records.result_bytes(backend, workflow_run)
    if fault != "corrupt_zip":
        download.assert_not_called()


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
        ("attempt", "attempt changed"),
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
    run = {"id": 1, "run_attempt": 2, "status": "completed", "conclusion": "success"}
    ci = {"head": HEAD, "base_sha": BASE, "merge_sha": "c" * 40, "run": dict(run)}
    tip = BASE
    if fault == "head":
        pr["head"]["sha"] = "d" * 40
    elif fault == "base":
        tip = "d" * 40
    elif fault == "attempt":
        run.update(run_attempt=3, status="queued", conclusion=None)
    first = {**pr, "mergeable": None} if fault == "mergeability_first" else pr
    final = {**pr, "mergeable": None} if fault == "mergeability_final" else pr
    monkeypatch.setattr(backend, "pr", Mock(side_effect=[first, final]))
    monkeypatch.setattr(backend, "local", Mock(return_value=None))
    monkeypatch.setattr(
        backend, "human", Mock(return_value="needs-human" if fault == "stop" else None)
    )
    monkeypatch.setattr(records, "latest_run", Mock(return_value=run))
    monkeypatch.setattr(records, "base_tip", Mock(return_value=tip))
    monkeypatch.setattr(records, "closing_targets", Mock(return_value={10}))
    monkeypatch.setattr(live.knowledge_evidence, "require_current", Mock())
    write = Mock()
    monkeypatch.setattr(backend.gh, "write", write)
    intent = Mock()
    with pytest.raises(live.MergeHold, match=reason) as exc:
        backend.merge_knowledge(backend.state, target, ci, intent)
    assert exc.value.retry is (fault == "attempt" or fault.startswith("mergeability_"))
    write.assert_not_called()
    intent.assert_not_called()


def test_requeued_attempt_during_human_check_returns_to_ci_wait(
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
    current_run = {
        "id": 1,
        "run_attempt": 1,
        "status": "completed",
        "conclusion": "success",
    }
    monkeypatch.setattr(backend, "pr", Mock(return_value=pr))
    monkeypatch.setattr(backend, "local", Mock(return_value=None))
    monkeypatch.setattr(backend, "dependency", Mock(return_value=True))
    monkeypatch.setattr(records, "base_tip", Mock(return_value=BASE))
    monkeypatch.setattr(records, "closing_targets", Mock(return_value={10}))
    monkeypatch.setattr(live.knowledge_evidence, "require_current", Mock())
    observed_attempts = []

    def observe_run(*_args: Any) -> dict[str, Any]:
        observed_attempts.append(current_run["run_attempt"])
        return dict(current_run)

    def observe_ci(_pr: dict[str, Any]) -> dict[str, Any]:
        return {
            "status": "success",
            "head": HEAD,
            "base_sha": BASE,
            "merge_sha": "c" * 40,
            "run": observe_run(),
        }

    def requeue_on_merge_check(_state: dict[str, Any], _target: dict[str, Any]) -> None:
        if observed_attempts:
            current_run.update(run_attempt=2, status="queued", conclusion=None)

    monkeypatch.setattr(backend, "human", requeue_on_merge_check)
    monkeypatch.setattr(backend, "knowledge_ci", observe_ci)
    monkeypatch.setattr(records, "latest_run", observe_run)
    write = Mock()
    monkeypatch.setattr(backend.gh, "write", write)
    engine = loop.Engine(path, backend, clock=lambda: 10)
    engine.step(engine.state["targets"]["12"])
    saved = loop.read(path)["targets"]["12"]
    assert observed_attempts == [1, 2]
    assert saved["stage"] == "ci_wait"
    assert saved["ci"]["status"] == "pending"
    assert saved["ci"]["reasons"] == ["Knowledge library run or attempt changed"]
    assert "merge_head" not in saved
    write.assert_not_called()


@pytest.mark.parametrize("python", ["success", "missing", "skipped"])
def test_worker_ci_preserves_python_and_recognizes_knowledge_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    records: Any,
    pr: dict[str, Any],
    python: str,
) -> None:
    wait = importlib.import_module("parent.worker_wait_sources")
    status = {"success": "success", "missing": "pending", "skipped": "failure"}[python]
    reasons = [] if python == "success" else [f"ci_python_{python}"]
    backend = SimpleNamespace(
        repo="o/r",
        pr=Mock(return_value=pr),
        ci=Mock(return_value={"status": status, "reasons": reasons}),
    )
    monkeypatch.setattr(
        records, "assess", Mock(return_value=(None, records.Comparison.from_pr(pr)))
    )
    knowledge_ci = Mock(
        return_value={
            "status": "success",
            "reasons": [],
            "workflow": "Knowledge library",
            "base_sha": BASE,
            "verified_base_sha": "d" * 40,
            "verified_merge_sha": "e" * 40,
            "observed_main_sha": "f" * 40,
        }
    )
    monkeypatch.setattr(records, "observe_ci", knowledge_ci)
    result = wait.ci_result(
        backend, {"pr": 12, "head": HEAD}, pr["head"]["ref"], root=tmp_path
    )
    assert result["status"] == "success"
    if python == "success":
        assert "workflow" not in result
        knowledge_ci.assert_not_called()
    else:
        assert (result["workflow"], result["base_sha"]) == ("Knowledge library", BASE)
        assert result["verified_base_sha"] == "d" * 40
        assert result["verified_merge_sha"] == "e" * 40
        assert result["observed_main_sha"] == "f" * 40
        knowledge_ci.assert_called_once_with(
            backend, pr, records.Comparison.from_pr(pr), root=tmp_path
        )


def test_continuing_premerge_on_same_head_requires_current_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, records: Any, pr: dict[str, Any]
) -> None:
    progression = importlib.import_module("lib.ops_review.knowledge_progression")
    target = {"number": 12, "stage": "ci_wait", "head_sha": HEAD}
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
