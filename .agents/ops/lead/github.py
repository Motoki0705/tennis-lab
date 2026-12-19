"""Minimal ``gh`` client of the lead CLI: pull request and issue facts, comment, merge.

Every read asks ``gh`` for JSON and normalizes it to a small dict. Any shape
other than the expected one is a refusal (``LeadError``), never a default.
Handlers create the client in one place (:func:`client`), so tests can replace
``gh`` on ``PATH`` or this function.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from issues.format import visible_lines

from .records import LeadError, repo_slug

PR_FIELDS = (
    "number",
    "state",
    "isDraft",
    "headRefOid",
    "baseRefName",
    "baseRefOid",
    "title",
    "body",
    "closingIssuesReferences",
    "url",
    "labels",
    "mergeable",
    "mergeCommit",
)
ISSUE_FIELDS = ("number", "state", "title", "body", "labels", "url")
SHA = re.compile(r"[0-9a-f]{40}")
PR_STATES = {"OPEN", "CLOSED", "MERGED"}
ISSUE_STATES = {"OPEN", "CLOSED"}
MERGEABLE = {"MERGEABLE", "CONFLICTING", "UNKNOWN"}
_ISSUE_URL = re.compile(r"https://github\.com/([^/]+/[^/]+)/issues/([1-9][0-9]*)")


_REPOSITORY = r"[a-z0-9_.-]+/[a-z0-9_.-]+"
_CLOSING_REFERENCE = re.compile(
    rf"\b(?:close[sd]?|fix(?:es|ed)?|resolve[sd]?)(?:\s*:\s*|\s+)"
    rf"(?:<?https://github\.com/({_REPOSITORY})/(?:issues|pull)/([1-9][0-9]*)"
    rf"|(?:({_REPOSITORY}))?#([1-9][0-9]*))\b",
    re.I,
)


def closing_references(
    body: str, repo: str, *, markdown: bool = True
) -> set[tuple[str, int]]:
    text = "\n".join(visible_lines(body)) if markdown else body
    return {
        ((match[1] or match[3] or repo).casefold(), int(match[2] or match[4]))
        for match in _CLOSING_REFERENCE.finditer(text)
    }


def issue_links(body: str, repo: str, issue: int) -> tuple[bool, set[tuple[str, int]]]:
    """Return the visible reference to the assigned issue and all closing targets."""

    try:
        text = "\n".join(visible_lines(body))
        closing = closing_references(text, repo, markdown=False)
    except ValueError as exc:
        raise LeadError(
            "pr_body_invalid", f"PR body: {exc}", "PR 本文の Markdown を確認する"
        ) from exc
    slug = re.escape(repo)
    target = rf"(?:(?:{slug})?#{issue}|https://github\.com/{slug}/issues/{issue})"
    pattern = rf"(?<![\w-])refs?(?::\s*|\s+){target}(?![\w-])"
    referenced = re.search(pattern, text, re.I) is not None
    return referenced or (repo.casefold(), issue) in closing, closing


def references_issue(body: str, repo: str, issue: int) -> bool:
    """Review requires a reference and must not authorize closing another issue."""
    named, closing = issue_links(body, repo, issue)
    return named and closing <= {(repo.casefold(), issue)}


def _shape(kind: str, detail: str) -> LeadError:
    return LeadError(
        "github_unexpected",
        f"gh {kind}: {detail}",
        "gh のバージョンと認証（gh auth status）を確認して再実行する",
    )


def _labels(kind: str, value: Any) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("name"), str)
        for row in value
    ):
        raise _shape(kind, "labels is not a list of {name}")
    return sorted(row["name"] for row in value)


def _closing_targets(value: Any) -> set[tuple[str, int]]:
    """Keep the repository as well as the number, even for cross-repo closures."""
    if not isinstance(value, list):
        raise _shape("pr view", "closingIssuesReferences is not a list")
    targets = set()
    for row in value:
        if not isinstance(row, dict) or type(row.get("number")) is not int:
            raise _shape("pr view", "invalid closing issue number")
        match = _ISSUE_URL.fullmatch(_text("pr view", row, "url"))
        if not match or match[2] != str(row["number"]):
            raise _shape("pr view", "invalid closing issue URL or mismatched number")
        targets.add((match[1].casefold(), row["number"]))
    return targets


def _text(kind: str, row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str):
        raise _shape(kind, f"{key} is not a string")
    return value


class GhClient:
    """Run ``gh`` against one repository; outputs are parsed strictly."""

    def __init__(self, repo: str, *, timeout: float = 60) -> None:
        self.repo = repo
        self.timeout = timeout

    def _run(self, *args: str, stdin: str | None = None) -> str:
        command = ["gh", *args, "--repo", self.repo]
        try:
            done = subprocess.run(
                command,
                input=stdin,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise LeadError(
                "gh_failed",
                f"gh {' '.join(args[:2])}: {exc}",
                "gh の導入・認証・ネットワークを確認して再実行する",
            ) from exc
        if done.returncode != 0:
            raise LeadError(
                "gh_failed",
                f"gh {' '.join(args[:2])} exited {done.returncode}: "
                f"{done.stderr.strip()[:500]}",
                "gh のエラーを確認して再実行する",
            )
        return done.stdout

    def _json(self, kind: str, *args: str) -> dict[str, Any]:
        text = self._run(*args)
        try:
            value = json.loads(text)
        except ValueError as exc:
            raise _shape(kind, f"output is not JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise _shape(kind, "output is not a JSON object")
        return value

    def pr(self, number: int) -> dict[str, Any]:
        row = self._json(
            "pr view", "pr", "view", str(number), "--json", ",".join(PR_FIELDS)
        )
        if row.get("number") != number:
            raise _shape("pr view", f"number is {row.get('number')!r}, not {number}")
        if row.get("state") not in PR_STATES:
            raise _shape("pr view", f"unknown state {row.get('state')!r}")
        if type(row.get("isDraft")) is not bool:
            raise _shape("pr view", "isDraft is not a boolean")
        for field in ("headRefOid", "baseRefOid"):
            oid = _text("pr view", row, field)
            if not SHA.fullmatch(oid):
                raise _shape("pr view", f"{field} is not a commit: {oid!r}")
        if row.get("mergeable") not in MERGEABLE:
            raise _shape("pr view", f"unknown mergeable {row.get('mergeable')!r}")
        merge_commit = row.get("mergeCommit")
        if merge_commit is not None and (
            not isinstance(merge_commit, dict)
            or not isinstance(merge_commit.get("oid"), str)
        ):
            raise _shape("pr view", "mergeCommit is neither null nor {oid}")
        return {
            "number": number,
            "state": row["state"],
            "isDraft": row["isDraft"],
            "headRefOid": row["headRefOid"],
            "baseRefName": _text("pr view", row, "baseRefName"),
            "baseRefOid": row["baseRefOid"],
            "title": _text("pr view", row, "title"),
            "body": _text("pr view", row, "body"),
            "closingIssuesReferences": _closing_targets(
                row.get("closingIssuesReferences")
            ),
            "url": _text("pr view", row, "url"),
            "labels": _labels("pr view", row.get("labels")),
            "mergeable": row["mergeable"],
            "mergeCommit": None if merge_commit is None else merge_commit["oid"],
        }

    def issue(self, number: int) -> dict[str, Any]:
        row = self._json(
            "issue view",
            "issue",
            "view",
            str(number),
            "--json",
            ",".join(ISSUE_FIELDS),
        )
        if row.get("number") != number:
            raise _shape("issue view", f"number is {row.get('number')!r}, not {number}")
        if row.get("state") not in ISSUE_STATES:
            raise _shape("issue view", f"unknown state {row.get('state')!r}")
        return {
            "number": number,
            "state": row["state"],
            "title": _text("issue view", row, "title"),
            "body": _text("issue view", row, "body"),
            "url": _text("issue view", row, "url"),
            "labels": _labels("issue view", row.get("labels")),
        }

    def default_branch(self) -> str:
        # ``gh repo view`` takes the repository as an argument, not --repo.
        try:
            done = subprocess.run(
                ["gh", "repo", "view", self.repo, "--json", "defaultBranchRef"],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise LeadError(
                "gh_failed", f"gh repo view: {exc}", "gh の導入・認証を確認する"
            ) from exc
        if done.returncode != 0:
            raise LeadError(
                "gh_failed",
                f"gh repo view exited {done.returncode}: {done.stderr.strip()[:500]}",
                "gh のエラーを確認して再実行する",
            )
        try:
            value = json.loads(done.stdout)
            name = value["defaultBranchRef"]["name"]
        except (ValueError, KeyError, TypeError) as exc:
            raise _shape("repo view", f"no defaultBranchRef.name: {exc}") from exc
        if not isinstance(name, str) or not name:
            raise _shape("repo view", "defaultBranchRef.name is empty")
        return name

    def comment_pr(self, number: int, body: str) -> str:
        output = self._run("pr", "comment", str(number), "--body-file", "-", stdin=body)
        url = output.strip().splitlines()[-1] if output.strip() else ""
        if not re.fullmatch(r"https://\S+#issuecomment-\d+", url):
            raise _shape("pr comment", f"no comment URL in output: {output[:200]!r}")
        return url

    def merge(self, number: int, head_sha: str) -> None:
        if not SHA.fullmatch(head_sha):
            raise ValueError(f"not a commit: {head_sha!r}")
        self._run(
            "pr", "merge", str(number), "--merge", "--match-head-commit", head_sha
        )


def client(cwd: Path) -> GhClient:
    """The client for the repository of the worktree at ``cwd`` (origin remote)."""
    return GhClient(repo_slug(cwd))
