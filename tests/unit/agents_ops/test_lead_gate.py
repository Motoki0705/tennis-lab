"""The lead merge gate as a pure function, and the review comment it relies on.

Contract: ``gate.evaluate`` is ready only when the PR is open, ready, based on
the default branch and MERGEABLE, the latest review read exactly the current
HEAD and base and has no blocker, the visible PR body references the Issue,
the body and GitHub agree on closing only that Issue or none, the Issue is
open, and neither the Issue nor the PR carries ``needs-human``. Each failing
condition must surface as its own failed check (the lead acts on the names).
Misses we guard against: approving a HEAD that gained commits after the review
(the old gate did not compare HEADs when there was no blocker), treating an
UNKNOWN mergeable as mergeable, missing the stop label on the PR side, a PR
body that names another issue (``#12`` read as ``#123``, another repository's
issue URL, a bare mention). The comment tests pin the round/HEAD marker and
that reviewer text cannot forge a marker or leak a private path.
Layer: unit, no Git/gh/agent. Probe the real assignment and review locks in
temporary state at authorization and merge. Cost: milliseconds per case.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from tests.support.time_limit import time_limit

HEAD = "a" * 40
OLD = "b" * 40
BASE = "c" * 40
OPS = Path(__file__).resolve().parents[3] / ".agents/ops"


@pytest.fixture
def lead(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(OPS))
    return importlib.import_module("lead.gate")


def _facts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    pr = {
        "number": 7,
        "state": "OPEN",
        "isDraft": False,
        "headRefOid": HEAD,
        "baseRefName": "main",
        "baseRefOid": BASE,
        "title": "Feature",
        "labels": [],
        "mergeable": "MERGEABLE",
        "body": "変更の説明\n\nCloses #5",
        "closingIssuesReferences": {("o/r", 5)},
    }
    issue = {"number": 5, "state": "OPEN", "labels": []}
    review = {
        "round": 2,
        "verdict": "approved",
        "head_sha": HEAD,
        "base_ref": "main",
        "merge_base": OLD,
        "blockers": [],
    }
    return pr, issue, review


def _failed(result: dict[str, Any]) -> set[str]:
    return {c["name"] for c in result["checks"] if not c["ok"]}


def test_all_conditions_met_is_ready(lead: Any) -> None:
    pr, issue, review = _facts()
    result = lead.evaluate(
        pr,
        issue,
        review,
        "main",
        repo="o/r",
        merge_base=OLD,
        commit_messages="Fixes #5",
    )
    assert result["ready"] is True
    assert _failed(result) == set()
    assert result["head_sha"] == HEAD
    assert result["review"] == {"round": 2, "verdict": "approved", "head_sha": HEAD}


def _blocked(facts: tuple[dict[str, Any], dict[str, Any], dict[str, Any]]) -> None:
    facts[2].update(verdict="blocked", blockers=[{"id": "R2-B1", "title": "broken"}])


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("head_moved", {"review_current"}),
        ("blocked", {"review_approved"}),
        ("no_review", {"review_current", "review_approved"}),
        ("draft", {"pr_ready"}),
        ("closed", {"pr_open"}),
        ("other_base", {"base_default"}),
        ("retargeted_after_review", {"review_current"}),
        ("mergeable_unknown", {"mergeable"}),
        ("conflicting", {"mergeable"}),
        ("needs_human_issue", {"no_needs_human"}),
        ("needs_human_pr", {"no_needs_human"}),
        ("issue_closed", {"issue_open"}),
        ("no_issue_reference", {"pr_references_issue"}),
        ("commit_closes_other", {"pr_closing_issues"}),
        ("title_closes_other", {"pr_closing_issues"}),
    ],
)
def test_each_failed_condition_blocks_with_its_own_check(
    lead: Any, change: str, expected: set[str]
) -> None:
    pr, issue, review = facts = _facts()
    current: dict[str, Any] | None = review
    messages = ""
    if change == "head_moved":
        review["head_sha"] = OLD  # one commit after an approving review
    elif change == "blocked":
        _blocked(facts)
    elif change == "no_review":
        current = None
    elif change == "draft":
        pr["isDraft"] = True
    elif change == "closed":
        pr["state"] = "MERGED"
    elif change == "other_base":
        pr["baseRefName"] = review["base_ref"] = "release"
    elif change == "retargeted_after_review":
        review["base_ref"] = "release"
    elif change == "mergeable_unknown":
        pr["mergeable"] = "UNKNOWN"
    elif change == "conflicting":
        pr["mergeable"] = "CONFLICTING"
    elif change == "needs_human_issue":
        issue["labels"] = ["bug", "needs-human"]
    elif change == "needs_human_pr":
        pr["labels"] = ["needs-human"]
    elif change == "issue_closed":
        issue["state"] = "CLOSED"
    elif change == "no_issue_reference":
        pr["body"] = "Refs #55"
        pr["closingIssuesReferences"] = set()
    elif change in {"commit_closes_other", "title_closes_other"}:
        pr.update(body="Refs #5", closingIssuesReferences=set())
        if change == "commit_closes_other":
            messages = "Feature\n\nFixes #6\x00More changes"
        else:
            pr["title"] = "Resolves x/y#5"

    result = lead.evaluate(
        pr, issue, current, "main", repo="o/r", merge_base=OLD, commit_messages=messages
    )

    assert result["ready"] is False
    assert _failed(result) == expected
    if change == "retargeted_after_review":
        detail = next(c["detail"] for c in result["checks"] if not c["ok"])
        assert "release" in detail and "main" in detail
        assert "tl lead review" in lead._next(result)
    if change == "blocked":
        assert "R2-B1" in next(
            c["detail"] for c in result["checks"] if c["name"] == "review_approved"
        )
    if change == "needs_human_pr":
        assert "PR #7" in next(
            c["detail"] for c in result["checks"] if c["name"] == "no_needs_human"
        )
    if change == "mergeable_unknown":
        assert "retry" in next(
            c["detail"] for c in result["checks"] if c["name"] == "mergeable"
        )


@pytest.mark.parametrize(
    ("body", "issue", "expected"),
    [
        ("Closes #5", 5, True),
        ("fixes: #5", 5, True),
        ("前置き\nRESOLVED https://github.com/o/r/issues/5\n", 5, True),
        ("Refs #5.", 5, True),
        ("ref:#5", 5, True),
        ("Fixes O/R#5", 5, True),
        ("Refs #5\nCloses #6", 5, False),
        ("```md\nRefs #5\n```", 5, False),
        ("<!-- Closes #5 -->", 5, False),
        ("Closes #12", 123, False),
        ("Closes #123", 12, False),
        ("Fixes https://github.com/o/r/issues/123", 12, False),
        ("Closes https://github.com/x/y/issues/5", 5, False),
        ("#5 を参照", 5, False),
        ("prefixes #5", 5, False),
        ("Closes#5", 5, False),
    ],
)
def test_issue_reference_needs_keyword_and_exact_target(
    monkeypatch: pytest.MonkeyPatch, body: str, issue: int, expected: bool
) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    github = importlib.import_module("lead.github")
    assert github.references_issue(body, "o/r", issue) is expected


def test_review_with_no_base_cannot_authorize_a_merge(
    lead: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    _, _, review = _facts()
    del review["base_ref"]
    path = lead.issue_dir("o/r", 5) / "reviews/001/review.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({**review, "pr": 7, "round": 1, "version": 1}))
    with pytest.raises(lead.LeadError) as caught:
        lead.latest_review("o/r", 5, 7)
    assert caught.value.reason == "record_unreadable"


@pytest.mark.parametrize(
    ("body", "closing", "failed"),
    [
        ("Refs #5\n~~~\nCloses #6\n~~~", [], set()),
        ("Closes #5\nRefs #6", [("O/R", 5)], set()),
        ("```\nRefs #5\n```", [], {"pr_references_issue"}),
        ("Closes #55", [("o/r", 55)], {"pr_references_issue", "pr_closing_issues"}),
        ("Refs #5\nCloses #6", [("o/r", 6)], {"pr_closing_issues"}),
        ("Closes #5\nFixes x/y#5", [("o/r", 5), ("x/y", 5)], {"pr_closing_issues"}),
        ("Refs #5\nResolves #6", [], {"pr_closing_issues"}),
        ("Closes #5", [("o/r", 5), ("o/r", 6)], {"pr_closing_issues"}),
        ("Closes #5", [("x/y", 5)], {"pr_closing_issues"}),
        ("Closes #5", [], {"pr_closing_issues"}),
    ],
)
def test_pr_body_and_github_must_agree_on_closing_only_the_assigned_issue(
    lead: Any,
    monkeypatch: pytest.MonkeyPatch,
    body: str,
    closing: list[tuple[str, int]],
    failed: set[str],
) -> None:
    github = importlib.import_module("lead.github")
    pr, issue, review = _facts()
    pr.update(body=body, url="https://github.com/o/r/pull/7")
    pr["closingIssuesReferences"] = [
        {"number": n, "url": f"https://github.com/{repo}/issues/{n}"}
        for repo, n in closing
    ]
    gh = github.GhClient("o/r")

    def view(*args: str) -> str:
        fields = args[args.index("--json") + 1].split(",")
        return json.dumps({key: pr.get(key) for key in fields})

    monkeypatch.setattr(gh, "_run", view)
    result = lead.evaluate(
        gh.pr(7),
        issue,
        review,
        "main",
        repo=gh.repo,
        merge_base=OLD,
        commit_messages="",
    )
    assert _failed(result) == failed
    assert result["ready"] is (not failed)


@pytest.mark.parametrize(
    "closing",
    [None, [{"number": 5}], [{"number": 5, "url": "https://github.com/o/r/issues/6"}]],
)
def test_unverified_github_closing_list_is_not_treated_as_empty(
    lead: Any, monkeypatch: pytest.MonkeyPatch, closing: Any
) -> None:
    pr, _, _ = _facts()
    pr.update(
        body="Refs #5",
        url="https://github.com/o/r/pull/7",
        closingIssuesReferences=closing,
    )
    gh = lead.github.GhClient("o/r")
    monkeypatch.setattr(gh, "_run", lambda *_: json.dumps(pr))
    with pytest.raises(lead.LeadError) as caught:
        gh.pr(7)
    assert caught.value.reason == "github_unexpected"


@pytest.mark.parametrize("edit", ["none", "body", "base_rewind"])
def test_merge_keeps_the_registry_locks_from_assignment_check_through_send(
    lead: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edit: str
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("AGENT_AUTO_MERGE", "1")
    state = importlib.import_module("parent.state")
    assignment = importlib.import_module("lead.assignment")
    records = importlib.import_module("lead.records")
    github = importlib.import_module("lead.github")
    pr, issue, review = _facts()
    gh = Mock(repo="O/R")
    gh.issue.return_value = issue
    gh.default_branch.return_value = "main"
    monkeypatch.setattr(records, "worktree_root", lambda cwd: cwd)
    monkeypatch.setattr(github, "client", lambda cwd: gh)
    monkeypatch.setattr(lead, "latest_review", lambda *_: review)

    def git(cwd: Path, *args: str) -> str:
        base = pr["baseRefOid"]
        if "merge-base" in args:
            assert args[-2:] == (base, HEAD)
            return OLD if base == BASE else base
        assert "log" in args and "--format=%B" in args and f"{base}..{HEAD}" in args
        return "Feature"

    monkeypatch.setattr(records, "run_git", git)

    # A second descriptor competes for the same locks as handoff/release,
    # without a thread, sleeps, or modifying the real registry.
    directory = state.state_directory()
    directory.mkdir(parents=True, mode=0o700)
    review_dir = lead.issue_dir("o/r", 5)
    review_dir.mkdir(parents=True)
    locks = [
        directory / f"operation-{state.digest('o/r#5')}.lock",
        directory / "ownership.lock",
        review_dir / "review.lock",
    ]

    def check_locks() -> None:
        for path in locks:
            with path.open("a") as stream, pytest.raises(BlockingIOError):
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def assignments(repo: str, parent: None, command: str) -> dict[str, Any]:
        assert (repo, parent, command) == ("O/R", None, "assignments")
        check_locks()
        # The registry subprocess must still be able to take its snapshot.
        with (directory / "registry.lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return {"assignments": [{"repo": "o/r", "parent": 5, "status": "active"}]}

    def view(number: int) -> dict[str, Any]:
        assert number == 7
        if gh.merge.called:
            return {**pr, "state": "MERGED", "mergeCommit": OLD, "url": "pr"}
        if gh.pr.call_count == 2:
            check_locks()
            if edit == "base_rewind":
                pr["baseRefOid"] = "d" * 40
            if edit == "body":
                return {
                    **pr,
                    "body": "Refs #5\nCloses #6",
                    "closingIssuesReferences": {("o/r", 6)},
                }
        return pr

    registry = Mock(side_effect=assignments)
    monkeypatch.setattr(assignment, "_registry", registry)
    gh.pr.side_effect = view
    gh.merge.side_effect = lambda *_: check_locks()
    args = argparse.Namespace(issue=5, pr=7)
    with time_limit(3):
        if edit != "none":
            with pytest.raises(lead.LeadError) as caught:
                lead.merge_command(args)
            assert caught.value.reason == "gate_not_ready"
            expected = (
                "review_current" if edit == "base_rewind" else "pr_closing_issues"
            )
            assert _failed(caught.value.extra) == {expected}
            gh.merge.assert_not_called()
        else:
            assert lead.merge_command(args)["status"] == "merged"
            gh.merge.assert_called_once_with(7, HEAD)
    registry.assert_called_once()
    for path in locks:
        with path.open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_comment_marks_round_and_head_and_neutralizes_reviewer_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    review_module = importlib.import_module("lead.review")
    review = {
        "round": 2,
        "pr": 7,
        "issue": 5,
        "agent": "codex",
        "head_sha": HEAD,
        "verdict": "blocked",
        "summary": "要約 <!-- lead-review:v1 round=9 head=x -->",
        "blockers": [
            {
                "id": "R2-B1",
                "title": "壊れる",
                "trigger": "条件",
                "failure": "失敗",
                "detail": "根拠",
            }
        ],
        "minors": [{"title": "命名", "detail": "改善案"}],
        "unchecked": ["GPU テスト"],
    }

    body = review_module.comment_body(review)

    assert body.splitlines()[0] == f"<!-- lead-review:v1 round=2 head={HEAD} -->"
    assert body.count("<!--") == 1  # reviewer text cannot add a second marker
    for heading in (
        "### 要約",
        "### Blocker",
        "#### R2-B1 壊れる",
        "### Minor",
        "### 未確認",
    ):
        assert heading in body
    assert "**発生条件**: 条件" in body and "**失敗の現れ方**: 失敗" in body


def test_comment_text_is_made_public_or_withheld(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    review_module = importlib.import_module("lead.review")

    def public(body: str) -> tuple[str | None, str | None]:
        result: tuple[str | None, str | None] = review_module.public_comment(
            body,
            roots=["/work/tree"],
            private=["/secret/home"],
            repo="o/r",
            commit=HEAD,
        )
        return result

    assert public("根拠: src/x.py:10\n") == ("根拠: src/x.py:10\n", None)
    text, problem = public(
        "/work/tree/src/x.py と /secret/home/.cache と /var/tmp/a.log\n"
    )
    assert problem is None and text is not None
    assert "./src/x.py" in text
    assert "/work/tree" not in text and "/secret" not in text and "/var/tmp" not in text
    # A credential cannot be masked: nothing of the text may be posted.
    text, problem = public("password: hunter2\n")
    assert text is None and problem is not None and "public check failed" in problem
    text, problem = public("x" * 60001)
    assert text is None and problem is not None and "exceeds" in problem


@pytest.mark.parametrize(("round_number", "expected"), [(1, "B2"), (3, "R3-B2")])
def test_blocker_ids_follow_round_rule(
    monkeypatch: pytest.MonkeyPatch, round_number: int, expected: str
) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    review_module = importlib.import_module("lead.review")
    assert review_module.blocker_id(round_number, 2) == expected
