"""Subprocess helpers: every external command fails loudly with its stderr.

``run`` / ``run_process_group`` / ``CommandError`` live in ``.agents/ops/lib/opsproc.py``
(shared with the other ops jobs); this module adds the gh/git conveniences.
"""

from __future__ import annotations

import json
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from issues.evidence import is_evidence_issue, is_feedback_issue, is_proposal_issue
from lib.git_environment import git_environment
from runtime.context import ops_root

sys.path.insert(0, str(ops_root() / "lib"))

from opsproc import CommandError, run, run_process_group  # noqa: E402

__all__ = [
    "CommandError",
    "gh",
    "gh_json",
    "gh_list",
    "git",
    "run",
    "run_process_group",
]


def gh(args: Sequence[str], *, cwd: Path) -> str:
    return run(["gh", *args], cwd=cwd, env=git_environment())


def gh_json(args: Sequence[str], *, cwd: Path) -> Any:
    out = gh(args, cwd=cwd)
    try:
        return json.loads(out)
    except json.JSONDecodeError as exc:
        raise CommandError(f"gh {shlex.join(args)} returned non-JSON output") from exc


def gh_list(args: Sequence[str], *, limit: int, cwd: Path) -> list[dict[str, Any]]:
    """Run a ``gh ... list`` command and fail if the result may have been truncated."""
    args = list(args)
    work_issues = args[:2] == ["issue", "list"]
    if work_issues:
        index = args.index("--json") + 1
        fields = args[index].split(",")
        args[index] = ",".join(dict.fromkeys([*fields, "labels", "body"]))
    rows = gh_json([*args, "--limit", str(limit)], cwd=cwd)
    if not isinstance(rows, list):
        raise CommandError(f"gh {shlex.join(args)} did not return a JSON list")
    if len(rows) >= limit:
        raise CommandError(
            f"gh {shlex.join(args)} hit --limit {limit}; results may be truncated"
        )
    return (
        [
            row
            for row in rows
            if not (
                is_evidence_issue(row)
                or is_feedback_issue(row)
                or is_proposal_issue(row)
            )
        ]
        if work_issues
        else rows
    )


def git(args: Sequence[str], *, cwd: Path, ok_codes: tuple[int, ...] = (0,)) -> str:
    return run(["git", *args], cwd=cwd, ok_codes=ok_codes, env=git_environment())
