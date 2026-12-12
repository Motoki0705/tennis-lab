"""A child without a PR is accepted through the comments the parent checked (#4320).

Research children report in a comment and a parent may apply an approved data
change itself; neither has a PR that closes the child. Before this path the
parent could verify every criterion but could not end its assignment.
"""

from __future__ import annotations

import json

from tests.e2e.agents_ops.test_parent_completion_records import agree
from tests.e2e.agents_ops.test_parent_session import ParentEnv
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.support.agents_ops.improvements import acceptance_for


def outcome_comment(
    p: ParentEnv, issue: int, body: str, *, login: str = "operator"
) -> str:
    state = p.state()
    comment_id = 1 + max(
        (c["id"] for rows in state["comments"].values() for c in rows), default=0
    )
    state["comments"].setdefault(str(issue), []).append(
        {"id": comment_id, "user": {"login": login}, "body": body}
    )
    p.save(state)
    return f"https://github.com/o/r/issues/{issue}#issuecomment-{comment_id}"


def research_child(p: ParentEnv) -> str:
    agree(p)
    p.child("research")
    url = outcome_comment(p, 10, "調査の結論: 既存の注釈は移行できる。")
    state = p.state()
    state["issues"]["10"].update(state="closed", state_reason="completed")
    p.save(state)
    return url


def edit_comment(p: ParentEnv, url: str, body: str) -> None:
    comment_id = int(url.rpartition("-")[2])
    state = p.state()
    for rows in state["comments"].values():
        for comment in rows:
            if comment["id"] == comment_id:
                comment["body"] = body
    p.save(state)


def verify(p: ParentEnv, *urls: str, ok: bool = True) -> object:
    args = [a for url in urls for a in ("--record-url", url)]
    return p.cli(
        "verify-result",
        "--child",
        "10",
        *args,
        "--evidence-file",
        p.note("調査報告と人の判断を照合し、子の受入条件を満たすことを確認した。"),
        ok=ok,
    )


def test_child_without_pr_ends_the_parent_through_its_checked_record(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    url = research_child(p)
    refused = p.cli(
        "verify-result", "--child", "10", "--evidence-file", p.note(), ok=False
    )
    assert "--record-url" in refused.stderr, "the refusal must name the PR-less path"

    result = json.loads(verify(p, url, url).stdout)  # type: ignore[attr-defined]

    assert result["prs"] == [] and result["records"] == [url]
    assert "成果記録（PRなし）: " + url in p.state()["issues"]["10"]["body"]
    facts = json.loads(p.cli("acceptance-template").stdout)["facts"]
    assert facts["blocked"] is None
    assert facts["verified_records"] == {"10": [url]}
    assert facts["verified_prs"] == []

    ended = json.loads(
        p.cli("release", "--ended", "--spec", p.spec(acceptance_for(p))).stdout
    )

    assert ended["assignment"] == "ended"
    notice = next(r for r in ended["notifications"] if r["key"] == "completion")
    published = "\n".join(
        c["body"] for rows in p.state()["comments"].values() for c in rows
    )
    assert notice["state"] == "published"
    assert "PRなしで照合済みの成果記録\n- #10: " + url in published


def test_record_edited_after_verification_blocks_acceptance_until_rechecked(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    url = research_child(p)
    verify(p, url)
    edit_comment(p, url, "調査の結論: 既存の注釈は移行できない。")

    blocked = json.loads(p.cli("acceptance-template").stdout)["facts"]["blocked"]
    assert "#10: verified record " + url + " changed after verification" in blocked
    refused = p.cli("release", "--ended", "--spec", p.spec(acceptance_for(p)), ok=False)
    assert "changed after verification" in refused.stderr

    verify(p, url)  # The parent rechecks the current record.
    assert json.loads(p.cli("acceptance-template").stdout)["facts"]["blocked"] is None


def test_deleted_record_blocks_acceptance(parent_env: ParentEnv) -> None:
    p = parent_env
    url = research_child(p)
    verify(p, url)
    state = p.state()
    state["comments"]["10"] = [
        c for c in state["comments"]["10"] if not url.endswith(f"-{c['id']}")
    ]
    p.save(state)

    blocked = json.loads(p.cli("acceptance-template").stdout)["facts"]["blocked"]
    assert "#10: verified record " + url + " was deleted" in blocked


def test_a_pr_closing_the_child_replaces_the_record_path(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    url = research_child(p)
    verify(p, url)
    state = p.state()
    state["prs"].append(
        {
            "number": 77,
            "state": "open",
            "body": "Closes #10",
            "head": {"ref": "late", "sha": "a" * 40},
            "base": {"ref": "main", "sha": "b" * 40},
        }
    )
    p.save(state)

    blocked = json.loads(p.cli("acceptance-template").stdout)["facts"]["blocked"]
    assert "#10: #77 now closes this child" in blocked
    refused = verify(p, url, ok=False)
    assert "#77 closes this child" in refused.stderr  # type: ignore[attr-defined]


def test_records_must_be_this_accounts_comments_in_this_repository(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    url = research_child(p)
    foreign = outcome_comment(p, 10, "第三者の結論。", login="stranger")
    for bad, reason in (
        (foreign, "written by stranger, not by operator"),
        (url.replace("o/r", "o/other"), "must be in o/r"),
        (url.replace("issues/10", "issues/11"), "does not belong to #11"),
        ("https://github.com/o/r/issues/10", "must be a GitHub issue or PR comment"),
    ):
        refused = verify(p, bad, ok=False)
        assert reason in refused.stderr, refused.stderr  # type: ignore[attr-defined]
    assert "成果記録" not in p.state()["issues"]["10"]["body"]
    assert (
        "#10: close, acceptance evidence"
        in json.loads(p.cli("acceptance-template").stdout)["facts"]["blocked"]
    )
    conflicting = p.cli(
        "verify-result",
        "--child",
        "10",
        "--pr",
        "5",
        "--record-url",
        url,
        "--evidence-file",
        p.note(),
        ok=False,
    )
    assert "not allowed with argument" in conflicting.stderr
