"""``tl lead gate|merge``: decide mergeability from current facts only.

Nothing about progress is stored. Each call reads the pull request's current
HEAD, the latest local review of that pull request, the human stop signal
(the ``needs-human`` label) and the merge permission (``AGENT_AUTO_MERGE``),
and computes the verdict again. A review counts only for the exact HEAD it
read: one more commit after the review requires a new review. A pull request
belongs to one issue: its body must reference the issue, and reviews of it
kept under another issue's records are a refusal.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Any

from .records import LeadError, issue_dir, read_json

STOP_LABEL = "needs-human"  # .github/labels.yml
VERDICTS = {"approved", "blocked"}
_SHA = re.compile(r"[0-9a-f]{40}")
_REVIEW_DIR = re.compile(r"\d{3,}")


def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "ok": ok, "detail": detail}


def evaluate(
    pr: dict[str, Any],
    issue: dict[str, Any],
    review: dict[str, Any] | None,
    default_branch: str,
    *,
    repo: str,
) -> dict[str, Any]:
    """Pure gate verdict from normalized facts (see ``github.GhClient``)."""
    from .github import references_issue

    head = pr["headRefOid"]
    stopped = [
        f"{kind} #{row['number']}"
        for kind, row in (("Issue", issue), ("PR", pr))
        if STOP_LABEL in row["labels"]
    ]
    referenced = references_issue(pr["body"], repo, issue["number"])
    checks = [
        _check("pr_open", pr["state"] == "OPEN", f"PR state is {pr['state']}"),
        _check(
            "pr_references_issue",
            referenced,
            f"PR body {'references' if referenced else 'does not reference'}"
            f" Issue #{issue['number']}",
        ),
        _check(
            "pr_ready",
            not pr["isDraft"],
            "PR is a draft" if pr["isDraft"] else "PR is ready for review",
        ),
        _check(
            "base_default",
            pr["baseRefName"] == default_branch,
            f"base is {pr['baseRefName']}, default branch is {default_branch}",
        ),
        _check(
            "mergeable",
            pr["mergeable"] == "MERGEABLE",
            f"mergeable is {pr['mergeable']}"
            + (
                " (GitHub is still computing; retry shortly)"
                if pr["mergeable"] == "UNKNOWN"
                else ""
            ),
        ),
    ]
    if review is None:
        checks.append(_check("review_current", False, "no review of this PR"))
        checks.append(_check("review_approved", False, "no review of this PR"))
    else:
        checks.append(
            _check(
                "review_current",
                review["head_sha"] == head,
                f"reviewed {review['head_sha']}, PR HEAD is {head}",
            )
        )
        approved = review["verdict"] == "approved" and not review["blockers"]
        checks.append(
            _check(
                "review_approved",
                approved,
                f"round {review['round']} verdict {review['verdict']}"
                + (
                    ""
                    if approved
                    else ": " + ", ".join(b["id"] for b in review["blockers"])
                ),
            )
        )
    checks.append(
        _check("issue_open", issue["state"] == "OPEN", f"Issue is {issue['state']}")
    )
    checks.append(
        _check(
            "no_needs_human",
            not stopped,
            f"{STOP_LABEL} on " + ", ".join(stopped)
            if stopped
            else f"no {STOP_LABEL} label",
        )
    )
    return {
        "ready": all(c["ok"] for c in checks),
        "head_sha": head,
        "checks": checks,
        "review": None
        if review is None
        else {
            "round": review["round"],
            "verdict": review["verdict"],
            "head_sha": review["head_sha"],
        },
    }


def _validated_review(path: Path, pr: int) -> dict[str, Any]:
    value = read_json(path)
    blockers = value.get("blockers")
    if (
        value.get("pr") != pr
        or type(value.get("round")) is not int
        or value["round"] < 1
        or value.get("verdict") not in VERDICTS
        or not isinstance(value.get("head_sha"), str)
        or not _SHA.fullmatch(value["head_sha"])
        or not isinstance(blockers, list)
        or any(
            not isinstance(b, dict) or not isinstance(b.get("id"), str)
            for b in blockers
        )
        or (value["verdict"] == "approved") != (not blockers)
    ):
        raise LeadError(
            "record_unreadable",
            f"{path}: not a review record of PR #{pr}",
            "記録を確認する。壊れた記録は自動では置き換えない",
        )
    return dict(value)


def reviews(repo: str, issue: int, pr: int) -> list[tuple[Path, dict[str, Any]]]:
    """Saved reviews of ``pr`` under the issue, oldest first."""
    root = issue_dir(repo, issue) / "reviews"
    if not root.is_dir():
        return []
    found = []
    for directory in sorted(
        (d for d in root.iterdir() if _REVIEW_DIR.fullmatch(d.name)),
        key=lambda d: int(d.name),
    ):
        path = directory / "review.json"
        if not path.is_file():
            continue  # A failed or running review leaves no record.
        head = read_json(path)
        if head.get("pr") == pr:
            found.append((directory, _validated_review(path, pr)))
    rounds = [value["round"] for _, value in found]
    if rounds != list(range(1, len(rounds) + 1)):
        raise LeadError(
            "record_unreadable",
            f"review rounds of PR #{pr} are not 1..n: {rounds}",
            "reviews/ の記録を確認する",
        )
    return found


def latest_review(repo: str, issue: int, pr: int) -> dict[str, Any] | None:
    found = reviews(repo, issue, pr)
    return found[-1][1] if found else None


def require_single_issue(repo: str, issue: int, pr: int) -> None:
    """Refuse when reviews of ``pr`` are kept under another issue's records."""
    own = issue_dir(repo, issue)
    others: dict[int, list[str]] = {}
    for directory in sorted(own.parent.glob("issue-*")):
        number = directory.name.removeprefix("issue-")
        if directory == own or not number.isdigit():
            continue
        for path in sorted(directory.glob("reviews/*/review.json")):
            if not _REVIEW_DIR.fullmatch(path.parent.name):
                continue
            # An unreadable record is a refusal (read_json), never skipped.
            if read_json(path).get("pr") == pr:
                others.setdefault(int(number), []).append(path.parent.name)
    if others:
        raise LeadError(
            "pr_reviewed_under_other_issue",
            f"PR #{pr} has reviews under "
            + ", ".join(
                f"Issue #{n} (reviews {', '.join(rounds)})"
                for n, rounds in sorted(others.items())
            ),
            "PR が対応する Issue を確かめ、その Issue を --issue に指定する。"
            "別の Issue なら PR を分ける",
        )


def compute(cwd: Path, issue: int, pr: int) -> tuple[Any, dict[str, Any]]:
    from . import github
    from .records import repo_slug, worktree_root

    root = worktree_root(cwd)
    repo = repo_slug(root)
    require_single_issue(repo, issue, pr)
    gh = github.client(root)
    facts = evaluate(
        gh.pr(pr),
        gh.issue(issue),
        latest_review(repo, issue, pr),
        gh.default_branch(),
        repo=repo,
    )
    return gh, facts


def _failed(facts: dict[str, Any]) -> str:
    return "; ".join(
        f"{c['name']}: {c['detail']}" for c in facts["checks"] if not c["ok"]
    )


def _not_ready(facts: dict[str, Any]) -> LeadError:
    return LeadError(
        "gate_not_ready",
        _failed(facts),
        _next(facts),
        extra={"head_sha": facts["head_sha"], "checks": facts["checks"]},
    )


def _next(facts: dict[str, Any]) -> str:
    failed = {c["name"] for c in facts["checks"] if not c["ok"]}
    if not failed:
        return "tl lead merge で進める"
    if "pr_references_issue" in failed:
        # review refuses the same PR body, so this comes first.
        return "PR 本文に Closes #<Issue番号> などで Issue を書いてから再実行する"
    if failed & {"review_current", "review_approved"}:
        if facts["review"] is None:
            return "現在の HEAD を tl lead review でレビューする"
        return (
            "現在の HEAD を tl lead review で再レビューする"
            "（前回に blocker があれば、各 blocker への対応を --response-file に書く）"
        )
    if "no_needs_human" in failed:
        return "人間の判断を待つ（needs-human ラベル）"
    return "失敗した checks を直してから gate を再実行する"


def gate_command(args: argparse.Namespace) -> dict[str, Any]:
    _, facts = compute(Path.cwd(), args.issue, args.pr)
    return {**facts, "next": _next(facts)}


def merge_command(args: argparse.Namespace) -> dict[str, Any]:
    from lib.ops_review.merge_gate_policy import auto_merge

    from .assignment import require_current_lead

    cwd = Path.cwd()
    gh, facts = compute(cwd, args.issue, args.pr)
    if not facts["ready"]:
        raise _not_ready(facts)
    try:
        allowed = auto_merge(os.environ.get("AGENT_AUTO_MERGE"))
    except ValueError as exc:
        raise LeadError(
            "auto_merge_invalid", str(exc), "AGENT_AUTO_MERGE を未設定・0・1 にする"
        ) from exc
    if not allowed:
        return {
            "status": "ready_for_human",
            "pr": args.pr,
            "head_sha": facts["head_sha"],
            "checks": facts["checks"],
            "next": "人間が PR をマージする（または AGENT_AUTO_MERGE=1 の権限を与えて再実行する）",
        }
    require_current_lead(gh.repo, args.issue)
    # Facts may change while a human or another process acts: recompute
    # immediately before sending, and pin the merge to that exact HEAD.
    gh, facts = compute(cwd, args.issue, args.pr)
    if not facts["ready"]:
        raise _not_ready(facts)
    head = facts["head_sha"]
    gh.merge(args.pr, head)
    merged = gh.pr(args.pr)
    if merged["state"] != "MERGED" or merged["headRefOid"] != head:
        raise LeadError(
            "merge_unconfirmed",
            f"PR #{args.pr} is {merged['state']} at {merged['headRefOid']} after merging {head}",
            "gh pr view で状態を確認する。マージされていなければ gate から再実行する",
        )
    return {
        "status": "merged",
        "pr": args.pr,
        "head_sha": head,
        "merge_commit": merged["mergeCommit"],
        "url": merged["url"],
        "next": "Issue の完了を確認し、tl lead finish で担当を終える",
    }


def register(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    for name, handler, text in (
        ("gate", gate_command, "マージの条件を今の事実から計算する（読むだけ）"),
        (
            "merge",
            merge_command,
            "条件を満たしていれば、レビュー済みのHEADを指定してマージする",
        ),
    ):
        parser = subparsers.add_parser(name, help=text, description=text)
        parser.add_argument("--issue", type=int, required=True)
        parser.add_argument("--pr", type=int, required=True)
        parser.set_defaults(handler=handler)
