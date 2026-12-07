"""Select the current PR when continuing a worker on its reserved branch."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .policy import closing_issues


class OpenPRConflict(ValueError):
    def __init__(self, message: str, repo: str, prs: list[int]) -> None:
        super().__init__(message)
        self.next_actions = [
            {
                "command": "review-inspect",
                "arguments": {"repo": repo, "prs": prs},
                "purpose": "対象PRとレビューの保存状態を確認する。",
            }
        ]


def require_current_pr(
    repo: str,
    child: int,
    branch: str,
    pulls: Sequence[dict[str, Any]],
    *,
    repair_pr: int | None = None,
) -> None:
    """Require a single eligible open PR for a repair and allow closed history."""
    current = [
        pr
        for pr in pulls
        if pr["state"] == "open" and child in closing_issues(pr.get("body") or "", repo)
    ]
    numbers = sorted(pr["number"] for pr in current)
    reserved = [
        pr["number"]
        for pr in current
        if pr["head"]["ref"] == branch
        and (pr["head"].get("repo") or {}).get("full_name", "").casefold()
        == repo.casefold()
    ]
    if len(current) > 1 or len(reserved) != len(current):
        refs = ", ".join(f"#{pr}" for pr in numbers)
        keep = f"the PR from {repo}:{branch}"
        if repair_pr in reserved:
            keep = f"the review target #{repair_pr} from {repo}:{branch}"
        raise OpenPRConflict(
            f"Open PR conflict for Issue #{child} ({refs}). Keep the closing "
            f"reference only on {keep} by editing the listed PR bodies. "
            "Use create-child --spec FILE for work on a separate branch.",
            repo,
            numbers,
        )
    if repair_pr is not None and numbers != [repair_pr]:
        if any(pr["number"] == repair_pr and pr.get("merged_at") for pr in pulls):
            action = f"Use merge-confirm --prs {repair_pr} to verify the merge."
        elif numbers:
            action = f"Request review for the current PR with review-request --prs {numbers[0]}."
        else:
            action = "Open a PR from that branch, add the closing reference, then request review for its PR number."
        raise OpenPRConflict(
            f"Repair PR #{repair_pr} is no longer the open PR closing Issue #{child} "
            f"from {repo}:{branch}. {action}",
            repo,
            sorted({repair_pr, *numbers}),
        )
