"""Verify a child whose outcome is a checked record instead of a PR.

Research children report their outcome in a comment, and a parent may apply a
human-approved data change itself. Such a child has no PR that closes it.
The parent names the GitHub comments it checked. The record keeps each
comment's content digest so acceptance can detect a later edit or deletion.
"""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING, Any

from issues.cli import GitHubHTTPError

from . import execution, worker_preflight
from .policy import (
    closing_issues,
    digest,
    nonempty,
    object_value,
    phase,
    raw_section,
    replace_section,
)

if TYPE_CHECKING:
    from .session import ParentSession

RESULT_SECTION = "成果物・関連PR"
COMMENT_URL = re.compile(
    r"https://github\.com/(?P<repo>[^/\s]+/[^/\s]+)/(?:issues|pull)/"
    r"(?P<issue>[1-9][0-9]*)#issuecomment-(?P<id>[1-9][0-9]*)"
)


def observe(session: ParentSession, url: str) -> dict[str, Any]:
    """Read one comment the parent names as the child's verified outcome."""
    match = COMMENT_URL.fullmatch(url.strip())
    if match is None:
        raise ValueError(f"record URL must be a GitHub issue or PR comment URL: {url}")
    if match["repo"].casefold() != session.gh.repo.casefold():
        raise ValueError(f"record URL must be in {session.gh.repo}: {url}")
    issue, comment_id = int(match["issue"]), int(match["id"])
    comment = object_value(
        session.gh.get(f"repos/{session.gh.repo}/issues/comments/{comment_id}")
    )
    if not str(comment.get("issue_url", "")).endswith(f"/issues/{issue}"):
        raise ValueError(f"comment {comment_id} does not belong to #{issue}: {url}")
    author = object_value(comment.get("user")).get("login")
    if author != session.login:
        # Only the operating account's records are the parent's checked results.
        raise ValueError(
            f"record {url} was written by {author}, not by {session.login}"
        )
    return {
        "url": f"https://github.com/{session.gh.repo}/issues/{issue}"
        f"#issuecomment-{comment_id}",
        "issue": issue,
        "comment_id": comment_id,
        "author": author,
        "body_sha256": hashlib.sha256(
            nonempty(comment.get("body"), "record comment").encode()
        ).hexdigest(),
    }


def closing_prs(session: ParentSession, child: int) -> list[dict[str, Any]]:
    return [
        p
        for p in session.gh.pulls()
        if child in closing_issues(p.get("body") or "", session.gh.repo)
    ]


def record(
    session: ParentSession, child: int, evidence: str, urls: list[str]
) -> dict[str, Any]:
    """Save the parent's verification of a child that has no closing PR."""
    from . import work_targets

    session.owner()
    parent, children = session.work_items()
    if child not in children:
        raise ValueError("result requires a direct child or the standalone issue")
    work_targets.require_separate_self_prs(parent, session.gh.pulls(), session.gh.repo)
    if prs := closing_prs(session, child):
        refs = ", ".join(f"#{p['number']}" for p in prs)
        raise ValueError(
            f"#{child}: {refs} closes this child; record that PR's verification "
            "with verify-result without --record-url"
        )
    proof = nonempty(evidence, "verification evidence")
    records = [observe(session, url) for url in dict.fromkeys(urls)]
    if not records:
        raise ValueError("--record-url needs at least one comment URL")
    accepted_turn = worker_preflight.require_implementation(session, child)
    auth = (
        execution.authorization(session)
        if phase(session.history()) in {"agreed", "autonomous"}
        else None
    )
    with session.gh.fresh_reads():
        if set(session.work_items()[1]) != set(children):
            raise work_targets.WorkTargetsChanged(
                "work targets changed before result registration"
            )
    body = children[child].body
    quoted = "\n".join("> " + line for line in proof.splitlines())
    text = (
        "成果記録（PRなし）: "
        + ", ".join(r["url"] for r in records)
        + f"\n\n検証結果:\n{quoted}"
    )
    current = raw_section(body, RESULT_SECTION)
    if not current.endswith(text):
        session.update_body(
            child,
            replace_section(body, RESULT_SECTION, (current + "\n\n" + text).strip()),
            body,
        )
    task = session.row["tasks"].setdefault(str(child), {})
    task["verification"] = {
        "prs": [],
        "records": records,
        "evidence": proof,
        "authorization": auth,
        "requirements_sha256": digest(execution.requirement_body(body)),
    }
    if task.get("delegated") and "preflight" in task:
        task["preflight"]["accepted_turn_id"] = accepted_turn
    session.store.save()
    from decision_logs.parent_sources import verification

    verification(session, child)
    return {
        "child": child,
        "prs": [],
        "records": [r["url"] for r in records],
        "progress": session.sync_progress(),
    }


def confirm(
    session: ParentSession, child: int, related: list[dict[str, Any]]
) -> list[str]:
    """Recheck a saved record verification at acceptance; return its URLs."""
    records = session.row["tasks"][str(child)]["verification"]["records"]
    if related:
        refs = ", ".join(f"#{p['number']}" for p in related)
        raise ValueError(
            f"#{child}: {refs} now closes this child; record that PR's verification "
            f"with verify-result --child {child} --evidence-file <file>"
        )
    for saved in records:
        try:
            current = observe(session, saved["url"])
        except GitHubHTTPError as exc:
            if exc.status != 404:
                raise
            raise ValueError(
                f"#{child}: verified record {saved['url']} was deleted. "
                f"Re-record with verify-result --child {child} --record-url <url> "
                "--evidence-file <file>."
            ) from exc
        if current != saved:
            raise ValueError(
                f"#{child}: verified record {saved['url']} changed after verification. "
                f"Recheck it and re-record with verify-result --child {child} "
                "--record-url <url> --evidence-file <file>."
            )
    return [r["url"] for r in records]


def verified_records(session: ParentSession) -> dict[int, list[str]]:
    """Record URLs saved for each target verified without a PR."""
    return {
        int(n): [r["url"] for r in task["verification"]["records"]]
        for n, task in session.row.get("tasks", {}).items()
        if task.get("verification", {}).get("records")
    }
