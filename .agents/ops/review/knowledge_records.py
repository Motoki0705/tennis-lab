"""Observe the Git comparison and run local validation for a knowledge records PR."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from issues.format import visible_lines
from lib import knowledge_ci
from lib.git_environment import git_environment
from lib.ops_review.progression import is_transient_read
from parent.policy import closing_references, nonempty, number, object_value
from parent.snapshot import git

if TYPE_CHECKING:
    from lib.ops_review.progression_backend import LiveBackend
    from parent.github import GitHub

LOCAL_VALIDATE_TIMEOUT = 120
SPARSE_PATHS = (
    "/knowledge",
    "/.agents/skills/knowledge-control/scripts",
    "/src/tennis_scene/configs",
    "/LICENSES.md",
)
_CLOSING_ISSUES_QUERY = """
query KnowledgeClosingIssues($owner: String!, $name: String!, $number: Int!, $after: String) {
  repository(owner: $owner, name: $name) {
    nameWithOwner
    pullRequest(number: $number) {
      number state isDraft title body headRefOid baseRefName baseRefOid
      closingIssuesReferences(first: 100, after: $after) {
        totalCount
        nodes { number repository { nameWithOwner } }
        pageInfo { hasNextPage endCursor }
      }
    }
  }
}
"""


def commit_sha(value: object, what: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError(f"{what} is unavailable")
    return value


@dataclass(frozen=True)
class Comparison:
    head: str
    base: str
    merge: str

    @classmethod
    def from_pr(cls, pr: dict[str, Any]) -> Comparison:
        return cls(
            commit_sha(object_value(pr.get("head")).get("sha"), "PR HEAD"),
            commit_sha(object_value(pr.get("base")).get("sha"), "PR base"),
            commit_sha(pr.get("merge_commit_sha"), "PR test merge commit"),
        )


def assess(
    root: Path, repo: str, pr: dict[str, Any]
) -> tuple[knowledge_ci.Scope, Comparison | None]:
    try:
        pr_number = number(pr.get("number"))
        if pr.get("state") != "open":
            raise ValueError("PR is not open")
        if any(
            str(
                object_value(object_value(pr.get(side)).get("repo")).get("full_name")
            ).casefold()
            != repo.casefold()
            for side in ("head", "base")
        ):
            raise ValueError("knowledge records require a same-repository PR")
        comparison = Comparison.from_pr(pr)
        # Fetch only the pinned comparison. The test merge brings both parents
        # with it. No checkout, remote-tracking ref, or FETCH_HEAD is changed.
        try:
            git("cat-file", "-e", comparison.merge + "^{commit}", cwd=root)
        except ValueError:
            git(
                "fetch",
                "--no-tags",
                "--no-write-fetch-head",
                "--refmap=",
                "origin",
                f"refs/pull/{pr_number}/merge",
                cwd=root,
            )
        scope = knowledge_ci.classify_pr(
            root,
            head_sha=comparison.head,
            base_sha=comparison.base,
            merge_sha=comparison.merge,
        )
        return scope, comparison if scope.records_only else None
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return knowledge_ci.Scope(False, str(exc)), None


def references(body: str, repo: str) -> set[int]:
    pattern = (
        rf"https://github\.com/{re.escape(repo)}/(?:issues|pull)/([1-9][0-9]*)\b"
        rf"|(?<![\w./#-])(?:{re.escape(repo)})?#([1-9][0-9]*)\b"
    )
    return {
        int(m[1] or m[2])
        for m in re.finditer(pattern, "\n".join(visible_lines(body)), re.I)
    }


def closing_targets(
    gh: GitHub, root: Path, pr: dict[str, Any], *, head: str, base: str
) -> set[int]:
    """Require GitHub and the PR description to name the same closing issues."""
    owner, name = gh.repo.split("/")
    repo = gh.repo.casefold()
    body = pr.get("body") or ""
    declared = closing_references(body, repo)
    if any(name != repo for name, _ in declared):
        raise ValueError("PR body declares a closing target in another repository")
    expected = {
        "number": pr["number"],
        "state": "OPEN",
        "isDraft": False,
        "title": pr.get("title"),
        "body": body,
        "headRefOid": head,
        "baseRefName": pr["base"]["ref"],
        "baseRefOid": base,
    }
    after = None
    seen_cursors = set()
    actual: set[tuple[str, int]] = set()
    total = None
    while True:
        data = gh.graphql(
            _CLOSING_ISSUES_QUERY,
            {"owner": owner, "name": name, "number": pr["number"], "after": after},
        )
        repository = object_value(data.get("repository"))
        pull = object_value(repository.get("pullRequest"))
        if nonempty(
            repository.get("nameWithOwner"), "repository"
        ).casefold() != repo or any(
            pull.get(key) != value for key, value in expected.items()
        ):
            raise ValueError(
                "GitHub closing issues were read for a different PR snapshot"
            )
        connection = object_value(pull.get("closingIssuesReferences"))
        count = connection.get("totalCount")
        nodes = connection.get("nodes")
        if (
            type(count) is not int
            or count < 0
            or (total is not None and count != total)
            or not isinstance(nodes, list)
        ):
            raise ValueError("GitHub closing issue list is incomplete or changed")
        total = count
        for raw in nodes:
            node = object_value(raw)
            identifier = (
                nonempty(
                    object_value(node.get("repository")).get("nameWithOwner"),
                    "closing issue repository",
                ).casefold(),
                number(node.get("number")),
            )
            if identifier[0] != repo:
                raise ValueError(
                    "GitHub reports a closing target in another repository"
                )
            if identifier in actual:
                raise ValueError("GitHub closing issue list changed during pagination")
            actual.add(identifier)
        page = object_value(connection.get("pageInfo"))
        if page.get("hasNextPage") is False and len(actual) == total:
            break
        if page.get("hasNextPage") is not True or not nodes or len(actual) >= total:
            raise ValueError("GitHub closing issue list is incomplete or changed")
        after = nonempty(page.get("endCursor"), "closing issue cursor")
        if after in seen_cursors:
            raise ValueError("GitHub repeated a closing issue cursor")
        seen_cursors.add(after)
    if actual != declared:
        raise ValueError(
            "GitHub closing targets differ from PR body "
            f"(GitHub only: {sorted(n for _, n in actual - declared)}, "
            f"body only: {sorted(n for _, n in declared - actual)})"
        )
    # Commit messages can close an issue on the default branch independently
    # of the PR's closingIssuesReferences connection.
    messages = git(
        "--no-replace-objects",
        "log",
        "-z",
        "--format=%B",
        f"{base}..{head}",
        cwd=root,
    ).decode(errors="replace")
    extra = closing_references(messages, repo, markdown=False) | closing_references(
        pr.get("title") or "", repo, markdown=False
    )
    if extra - declared:
        raise ValueError(
            "commit or PR title declares a closing target missing from the PR body"
        )
    return {n for _, n in actual}


def base_tip(gh: GitHub, branch: str) -> str:
    result = object_value(gh.get(f"repos/{gh.repo}/branches/{quote(branch, safe='')}"))
    if result.get("name") != branch:
        raise ValueError("unexpected base branch observation")
    return commit_sha(object_value(result.get("commit")).get("sha"), "base tip")


def merged_comparison(gh: GitHub, pr: dict[str, Any], *, head: str) -> Comparison:
    """Identify the actual two-parent merge of the bound HEAD on main."""
    if (
        pr.get("merged") is not True
        or pr.get("state") != "closed"
        or not pr.get("merged_at")
        or pr["base"]["ref"] != "main"
    ):
        raise ValueError("knowledge PR is not confirmed merged into main")
    commit = commit_sha(pr.get("merge_commit_sha"), "merge commit")
    actual = object_value(gh.get(f"repos/{gh.repo}/commits/{commit}"))
    parents = actual.get("parents")
    if (
        actual.get("sha") != commit
        or not isinstance(parents, list)
        or len(parents) != 2
        or not all(isinstance(parent, dict) for parent in parents)
        or parents[1].get("sha") != head
    ):
        raise ValueError("knowledge merge parents differ from the verified comparison")
    base = commit_sha(parents[0].get("sha"), "merge first parent")
    main = base_tip(gh, "main")
    if commit != main:
        ancestry = object_value(gh.get(f"repos/{gh.repo}/compare/{commit}...{main}"))
        if object_value(ancestry.get("merge_base_commit")).get("sha") != commit:
            raise ValueError("knowledge merge commit is not on main")
    return Comparison(head=head, base=base, merge=commit)


def require_current_comparison(
    root: Path,
    comparison: Comparison,
    *,
    checked_base: str,
    checked_merge: str,
    current_main: str,
) -> None:
    if checked_base == comparison.base and checked_merge != comparison.merge:
        raise ValueError(
            "knowledge records result merge_sha does not match the PR test merge at the same base"
        )
    # A verified result stays valid while main only advances: without a conflict
    # the PR merges without refreshing validation on the newer main.
    try:
        knowledge_ci.require_ancestor_base(root, checked_base, current_main)
        if comparison.base != checked_base:
            knowledge_ci.require_ancestor_base(root, comparison.base, current_main)
    except ValueError as exc:
        raise ValueError(
            f"{exc}. Merge main into the PR branch and refresh evidence"
        ) from exc


def _check_output(result: subprocess.CompletedProcess[str]) -> str:
    combined = "\n".join(
        part.strip() for part in (result.stdout, result.stderr) if part and part.strip()
    )
    return combined[-1200:] if len(combined) > 1200 else combined


def validate_local(
    root: Path, comparison: Comparison, *, timeout: float = LOCAL_VALIDATE_TIMEOUT
) -> list[str]:
    """Run kg_validate and kg_repro_paths on the pinned merge commit locally."""
    env = {k: v for k, v in os.environ.items() if k != "KNOWLEDGE_DIR"}
    with tempfile.TemporaryDirectory(prefix="tl-knowledge-validate-") as tmp:
        tree = Path(tmp) / "tree"
        git(
            "worktree",
            "add",
            "--no-checkout",
            "--detach",
            str(tree),
            comparison.merge,
            cwd=root,
        )
        try:
            git("sparse-checkout", "init", "--no-cone", cwd=tree)
            git("sparse-checkout", "set", *SPARSE_PATHS, cwd=tree)
            git("checkout", cwd=tree)
            scripts = tree / ".agents/skills/knowledge-control/scripts"
            checks: tuple[tuple[str, Path, list[str]], ...] = (
                (
                    "kg_validate",
                    scripts / "kg_validate.py",
                    ["--check-summary", "--base-ref", comparison.base, "--reference-tree", comparison.merge],
                ),
                ("kg_repro_paths", scripts / "kg_repro_paths.py", []),
            )
            errors: list[str] = []
            for name, script, extra in checks:
                if not script.is_file():
                    errors.append(f"{name} script is missing at {script.name}")
                    continue
                result = subprocess.run(
                    [sys.executable, str(script), *extra],
                    cwd=tree,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=timeout,
                )
                if result.returncode != 0:
                    detail = _check_output(result)
                    suffix = f": {detail}" if detail else ""
                    errors.append(f"{name} failed (exit {result.returncode}){suffix}")
            return errors
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(tree)],
                cwd=root,
                env=git_environment(),
                capture_output=True,
                check=False,
                timeout=60,
            )
            subprocess.run(
                ["git", "worktree", "prune"],
                cwd=root,
                env=git_environment(),
                capture_output=True,
                check=False,
                timeout=60,
            )


def verify_local(
    backend: LiveBackend, pr: dict[str, Any], comparison: Comparison, *, root: Path
) -> dict[str, Any]:
    current_main = base_tip(backend.gh, pr["base"]["ref"])
    result: dict[str, Any] = {
        "status": "failure",
        "head": comparison.head,
        "base_sha": comparison.base,
        "merge_sha": comparison.merge,
        "observed_main_sha": current_main,
    }
    try:
        knowledge_ci.ensure_commits(
            root, comparison.base, comparison.head, comparison.merge
        )
        scope = knowledge_ci.classify_pr(
            root,
            head_sha=comparison.head,
            base_sha=comparison.base,
            merge_sha=comparison.merge,
        )
        if not scope.records_only:
            raise ValueError(
                f"knowledge records comparison is invalid: {scope.reason}"
            )
        require_current_comparison(
            root,
            comparison,
            checked_base=comparison.base,
            checked_merge=comparison.merge,
            current_main=current_main,
        )
        errors = validate_local(root, comparison)
        if errors:
            return {**result, "status": "failure", "reasons": errors}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        if is_transient_read(exc):
            raise
        return {**result, "status": "failure", "reasons": [str(exc)]}
    return {
        **result,
        "status": "success",
        "reasons": [],
        "verified_base_sha": comparison.base,
        "verified_merge_sha": comparison.merge,
    }
