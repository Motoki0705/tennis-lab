"""Retry retained publication work independently of the parent session."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from worker_logs.journal import PublicationError
from worker_logs.lifecycle import record_exit
from worker_logs.ownership import publication_owner
from worker_logs.reconciliation import continue_workers, remaining_publications

from .log_publication import publish_decision_boundary
from .state import Store

FAILURES = (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError)


def failure(exc: Exception) -> str:
    return str(exc) if isinstance(exc, PublicationError) else "publication_failed"


def maintain(repo: str, store: Store, root: Path, parent: int | None) -> dict[str, Any]:
    with store.snapshot():
        owners = [
            (int(key.rpartition("#")[2]), row)
            for key, row in store.ownership_index().items()
            if key.rpartition("#")[0] == repo.casefold()
            and (parent is None or key == f"{repo.casefold()}#{parent}")
        ]
    results = []
    for n, owner in sorted(owners):
        current = publication_owner(
            store, repo, n, owner["session"], owner["generation"]
        )
        error = None
        workers = []
        try:
            workers = continue_workers(
                repo, n, state_dir=store.directory, owner_check=current
            )
            error = next((log["error"] for log in workers if log.get("error")), None)
        except FAILURES as exc:
            error = failure(exc)
        try:
            pending = remaining_publications(repo, n, state_dir=store.directory)
            pending_decisions = any(item["kind"] == "decision_log" for item in pending)
            if pending_decisions:
                decisions = publish_decision_boundary(
                    repo,
                    n,
                    state_dir=store.directory,
                    root=root,
                    retry=False,
                    owner_check=current,
                )
                error = error or decisions.get("error")
                pending = remaining_publications(repo, n, state_dir=store.directory)
            if owner["status"] == "ended" and (workers or pending_decisions or error):
                record_exit(
                    repo,
                    n,
                    owner["generation"],
                    "ended",
                    state_dir=store.directory,
                    root=root,
                    publication_error=error,
                    owner_check=current,
                )
        except FAILURES as exc:
            pending = None
            error = error or failure(exc)
        if pending or error:
            results.append({"parent": n, "remaining": pending, "error": error})
    return {"checked": len(owners), "remaining": results}
