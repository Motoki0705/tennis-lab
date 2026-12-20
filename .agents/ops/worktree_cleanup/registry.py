"""Read the common roster's checkouts for expiry. Never initialize or repair it."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from .storage import CleanupError, state_root


def assigned_roots() -> set[Path]:
    # Common workers can only run in their lead's checkout. Historical worker
    # logs survive handoff and must not pin a reused worktree indefinitely.
    path = state_root().parent / "agent-workflows/leads.sqlite3"
    try:
        path.lstat()
    except FileNotFoundError:
        return set()
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            paths = set()
            for (cwd,) in db.execute("SELECT cwd FROM leads"):
                if not isinstance(cwd, str) or not Path(cwd).is_absolute():
                    raise CleanupError("invalid agent-workflows checkout")
                paths.add(Path(cwd).resolve())
            return paths
    except sqlite3.Error as error:
        raise CleanupError("cannot verify agent-workflows assignments") from error
