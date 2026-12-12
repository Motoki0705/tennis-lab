"""Git material for review and worker worktree validation; no merge authority."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from lib.git_environment import git_environment
from runtime.context import child_command, repo_root

from . import metrics

GIT_TIMEOUT = 60
# Checking out the whole repository is proportional to its file count and the
# machine's load. A busy WSL host took more than GIT_TIMEOUT for it (#4320).
CHECKOUT_TIMEOUT = 900
# Our own lock reason marks a worker tree whose setup has not been confirmed.
# Git's default "initializing" reason is translated, so it cannot be matched.
SETUP_LOCK_REASON = "tennis-lab parent worker setup"


def git(
    *args: str,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = GIT_TIMEOUT,
) -> bytes:
    with metrics.timed("github.fetch") if args[:1] == ("fetch",) else nullcontext():
        result = subprocess.run(
            ["git", *args],
            cwd=repo_root() if cwd is None else cwd,
            env=git_environment(env),
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    if result.returncode:
        raise ValueError(
            f"git {args[0]} failed: {result.stderr.decode(errors='replace').strip()}"
        )
    return result.stdout


def worker_location(parent: int, child: int, worker: str) -> tuple[str, Path]:
    common = Path(
        git("rev-parse", "--path-format=absolute", "--git-common-dir").decode().strip()
    )
    name = f"parent-{parent}-issue-{child}-{worker}"
    return "codex/" + name, common.parent / ".claude/worktrees" / name


def prepare_worker_tree(
    tree: Path, branch: str, base_ref: str, state_dir: Path
) -> None:
    """Retry a partially prepared reservation without adopting a foreign tree."""
    from .policy import digest
    from .state import Store

    intent = state_dir / "worker-setup" / (digest(str(tree)) + ".json")
    base = (
        git("rev-parse", "--verify", "--end-of-options", base_ref + "^{commit}")
        .decode()
        .strip()
    )
    expected = {"branch": branch, "worktree": str(tree), "base": base}
    if tree.resolve() != tree:
        raise ValueError("worker checkout contains a symlink")
    if intent.exists():
        if json.loads(intent.read_text()) != expected:
            raise ValueError(
                "worker setup already bound to a different base or worktree"
            )
    else:
        if tree.exists() or git("branch", "--list", branch).strip():
            raise ValueError(
                "automatic worker branch/worktree already exists; inspect before delegating"
            )
        Store.write_json(intent, expected)
    try:
        if not tree.exists():
            lock = ("--lock", "--reason", SETUP_LOCK_REASON)
            if git("branch", "--list", branch).strip():
                if git("rev-parse", "refs/heads/" + branch).decode().strip() != base:
                    raise ValueError("worker branch moved during setup")
                git(
                    "worktree",
                    "add",
                    *lock,
                    str(tree),
                    branch,
                    timeout=CHECKOUT_TIMEOUT,
                )
            else:
                git(
                    "worktree",
                    "add",
                    *lock,
                    "-b",
                    branch,
                    str(tree),
                    base,
                    timeout=CHECKOUT_TIMEOUT,
                )
        validate_worktree(tree, branch)
        reason = setup_lock(tree)
        if reason is not None:
            finish_interrupted_checkout(tree, base, reason)
    except subprocess.TimeoutExpired as exc:
        raise ValueError(
            f"git {exc.cmd[1]} did not finish within {exc.timeout:g} seconds; "
            "resend the same delegation to resume the reserved worker checkout"
        ) from exc
    if (
        git("rev-parse", "HEAD", cwd=tree).decode().strip() != base
        or git("status", "--porcelain", cwd=tree).strip()
    ):
        raise ValueError("worker setup checkout differs from its reserved base")
    main = tree.parents[2]
    command = child_command(
        "storage-tier", "--repo", str(main), "prepare-worktree", str(tree)
    )
    prepared = command.run(check=False, stdout=subprocess.DEVNULL)
    if prepared.returncode:
        raise ValueError(
            "storage preparation failed; fix the reported cause and retry the same --from"
        )


def setup_lock(tree: Path) -> str | None:
    """Return Git's lock reason for this worktree, or None when unlocked."""
    entries = git("worktree", "list", "--porcelain", "-z").split(b"\0\0")
    for entry in entries:
        fields = [f.decode() for f in entry.split(b"\0") if f]
        if fields and fields[0] == f"worktree {tree}":
            for field in fields[1:]:
                if field == "locked" or field.startswith("locked "):
                    return field.removeprefix("locked").strip()
            return None
    raise ValueError("worker worktree is not registered with this repository")


def finish_interrupted_checkout(tree: Path, base: str, reason: str) -> None:
    """Complete a checkout left by an interrupted setup of this reservation.

    Only our own setup lock proves that no worker has used the tree yet. Any
    other lock is someone's decision and is never removed automatically.
    """
    if reason != SETUP_LOCK_REASON:
        raise ValueError(
            f"worker worktree is locked ({reason or 'no reason'}); "
            "inspect it before delegating"
        )
    gitdir = Path(
        git("rev-parse", "--path-format=absolute", "--git-dir", cwd=tree)
        .decode()
        .strip()
    )
    if (gitdir / "index.lock").exists():
        raise ValueError(
            "worker checkout is still being written (index.lock exists); "
            "resend the same delegation after it finishes"
        )
    if git("rev-parse", "HEAD", cwd=tree).decode().strip() != base:
        raise ValueError("worker setup checkout differs from its reserved base")
    git("reset", "--hard", "--quiet", "HEAD", cwd=tree, timeout=CHECKOUT_TIMEOUT)
    git("worktree", "unlock", str(tree))


def validate_worktree(worktree: Path, branch: str) -> None:
    common = Path(
        git("rev-parse", "--path-format=absolute", "--git-common-dir").decode().strip()
    )
    main_root = common.parent
    resolved = worktree.resolve(strict=True)
    expected = main_root / ".claude/worktrees"
    if not resolved.is_relative_to(expected) or resolved in (expected, main_root):
        raise ValueError(
            "worker worktree must be under the main checkout's .claude/worktrees/"
        )
    if (
        Path(
            git("rev-parse", "--show-toplevel", cwd=resolved).decode().strip()
        ).resolve()
        != resolved
    ):
        raise ValueError("worker path must be a worktree root")
    worker_common = Path(
        git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=resolved)
        .decode()
        .strip()
    )
    if (
        worker_common != common
        or git("branch", "--show-current", cwd=resolved).decode().strip() != branch
    ):
        raise ValueError("worker must belong to this repository and requested branch")
    if Path.cwd().resolve().is_relative_to(resolved):
        raise ValueError("a child requires its own worktree, separate from the parent")


def comparison(pr: dict[str, Any]) -> dict[str, Any]:
    head, base = pr["head"]["sha"], pr["base"]["sha"]
    if any(
        not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha)
        for sha in (head, base)
    ):
        raise ValueError("PR head/base must be full git SHA-1 identifiers")
    for sha in (head, base):
        available = subprocess.run(
            ["git", "cat-file", "-e", sha + "^{commit}"],
            cwd=repo_root(),
            env=git_environment(),
            capture_output=True,
            timeout=60,
            check=False,
        )
        if available.returncode:
            git("fetch", "--no-tags", "--no-write-fetch-head", "origin", sha)
    merge_base = git("merge-base", base, head).decode().strip()
    return {
        "number": pr["number"],
        "head_sha": head,
        "base_sha": base,
        "base_ref": pr["base"]["ref"],
        "merge_base_sha": merge_base,
        "branch": pr["head"]["ref"],
    }


def snapshot(pr: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
    entry = comparison(pr)
    diff = git(
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--binary",
        "--full-index",
        "--no-renames",
        "--no-color",
        entry["merge_base_sha"],
        entry["head_sha"],
        "--",
    )
    return entry, diff
