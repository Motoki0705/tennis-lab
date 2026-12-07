"""Complete a fixed publication boundary and retain private exit checkpoints."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lib.git_environment import git_environment

from .journal import PublicationError, atomic, decode, locked, require
from .ownership import require_owner
from .reconciliation import (
    AUTOMATIC_RECOVERY,
    continue_workers,
    decision_journal,
    decision_resume_command,
    remaining_publications,
    require_batch_captures,
)
from .schema import sha


def unavailable_exit(
    repo: str,
    parent: int,
    generation: int | None,
    event: str,
    *,
    publication_actor: int | str = "unassigned",
) -> dict[str, Any]:
    """Retain the exit outcome even when private publication storage fails."""
    return {
        "repo": repo,
        "parent": parent,
        "generation": generation,
        "event": event,
        "observed_at": datetime.now(UTC).isoformat(),
        "main_revision": None,
        "remaining": [],
        "remaining_complete": False,
        "publication_actor": publication_actor,
        "recovery": dict(AUTOMATIC_RECOVERY),
        "resume_command": f"parent --repo {repo} --parent {parent} publish-worker-log --all-parents --source-parent {parent}",
        "decision_resume_command": decision_resume_command(
            repo,
            parent,
            assigned=publication_actor != "unassigned" or event == "handoff_pending",
        ),
        "error": "journal_unavailable",
    }


def publish_decisions(
    repo: str,
    parent: int,
    *,
    state_dir: Path,
    root: Path,
    owner_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Finish an old batch and then the captured boundary, without polling.

    At most one old batch and one new batch are needed. A pending/blocked
    response ends this attempt. Recheck ownership before each batch so a
    completed handoff prevents another publication. Publication bookkeeping
    creates no captures.
    """
    from decision_logs.capture import status as capture_status
    from decision_logs.publication import Publisher
    from decision_logs.publication_state import read

    log = decision_journal(repo, parent, state_dir=state_dir)
    captured = capture_status(
        state_dir, log.repo, parent, retry=True, include_records=False
    )
    capture_error = "input_capture_failed" if captured["status"] != "captured" else None
    existing = read(log.path.with_name("publication.json"), log.repo, parent)
    require_batch_captures(log, existing)
    limit = {r["id"] for r in log.status() if r["publication_status"] != "published"}
    if not limit:
        return {
            "saved_to_main": capture_error is None,
            "unpublished": None if capture_error else 0,
            "error": capture_error,
        }
    had_batch = any(b["state"] != "merged" for b in existing["batches"])
    value: dict[str, Any] = {}
    publisher = Publisher(root, log, record_ids=limit)
    for _ in range(2 if had_batch else 1):
        if owner_check is not None and not owner_check():
            return {**value, "saved_to_main": False, "error": "log_owner_mismatch"}
        value = publisher.publish(owner_check=owner_check)
        if value["state"] != "merged":
            break
        pending = {
            r["id"] for r in log.status() if r["publication_status"] != "published"
        }
        if not limit.intersection(pending):
            break
    if capture_error:
        value = {
            **value,
            "saved_to_main": False,
            "error": value.get("error") or capture_error,
        }
    return value


def record_exit(
    repo: str,
    parent: int,
    generation: int,
    event: str,
    *,
    state_dir: Path,
    root: Path,
    publication_actor: int | str = "unassigned",
    publication_error: str | None = None,
    persist: bool = True,
    owner_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Return an exit snapshot; persist the final checkpoint after publication.

    The non-persisting snapshot feeds typed capture before its publication
    boundary. Neither mode changes the assignment or captures publication IO.
    """
    if event not in {"ended", "handoff_pending", "handoff_accepted"}:
        raise ValueError("invalid publication exit event")
    path = (
        state_dir
        / "publication-exits"
        / sha(repo.casefold().encode())
        / str(parent)
        / f"{generation}-{event}.json"
    )
    # Serialize the observation and save so separate worker and decision
    # resumes cannot replace a newer inventory with one read before them.
    with locked(path) if persist else nullcontext():
        checkpoint = _exit_snapshot(
            repo,
            parent,
            generation,
            event,
            state_dir,
            root,
            publication_actor,
            publication_error,
        )
        if persist:
            require_owner(owner_check)
            require(not path.is_symlink(), "private_storage_symlink")
            try:
                previous = decode(path.read_bytes())
            except FileNotFoundError:
                previous = None
            if (
                isinstance(previous, dict)
                and isinstance(previous.get("observed_at"), str)
                and previous == {**checkpoint, "observed_at": previous["observed_at"]}
            ):
                return previous
            atomic(path, checkpoint)
        return checkpoint


def _exit_snapshot(
    repo: str,
    parent: int,
    generation: int,
    event: str,
    state_dir: Path,
    root: Path,
    publication_actor: int | str,
    publication_error: str | None,
) -> dict[str, Any]:
    observed = datetime.now(UTC).isoformat()
    try:
        revision = (
            subprocess.run(
                ["git", "rev-parse", "origin/main"],
                env=git_environment(),
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            if root.is_dir()
            else None
        )
    except (OSError, subprocess.SubprocessError):
        revision = None
    unavailable = []
    remaining_complete = True
    try:
        inventory = remaining_publications(repo, parent, state_dir=state_dir)
        remaining = [
            {k: v for k, v in item.items() if k != "next_action"}
            for item in inventory
            if "journal_reason" not in item
        ]
        unavailable = [item for item in inventory if "journal_reason" in item]
        remaining_complete = not unavailable
        if not remaining_complete:
            publication_error = "journal_unavailable"
        elif publication_error is None and any(
            item["kind"] == "decision_log" and item["unpublished_count"] is None
            for item in remaining
        ):
            publication_error = "input_capture_failed"
    except (ValueError, OSError, KeyError, TypeError):
        remaining = []
        remaining_complete = False
        publication_error = "journal_unavailable"
    checkpoint = {
        **unavailable_exit(
            repo, parent, generation, event, publication_actor=publication_actor
        ),
        "observed_at": observed,
        "main_revision": revision.stdout.strip()
        if revision is not None and revision.returncode == 0
        else None,
        "remaining": remaining,
        "remaining_complete": remaining_complete,
        "error": publication_error,
    }
    if unavailable:
        checkpoint["unavailable_namespaces"] = unavailable
    return checkpoint


def capture_exit(
    repo: str,
    parent: int,
    generation: int,
    event: str,
    *,
    state_dir: Path,
    root: Path,
    publication_actor: int | str = "unassigned",
    publication_error: str | None = None,
) -> bool:
    """Freeze the pre-publication checkpoint, without storing a final receipt."""
    from decision_logs.lifecycle import capture_checkpoint

    checkpoint = record_exit(
        repo,
        parent,
        generation,
        event,
        state_dir=state_dir,
        root=root,
        publication_actor=publication_actor,
        publication_error=publication_error,
        persist=False,
    )
    # The public termination record represents missing inventory with its
    # existing completeness flag. Keep the diagnostic rows in the private receipt.
    checkpoint.pop("unavailable_namespaces", None)
    checkpoint.pop("recovery", None)
    return capture_checkpoint(checkpoint, state_dir=state_dir)


def finish_supervised(
    repo: str,
    parent: int,
    generation: int,
    *,
    state_dir: Path,
    root: Path,
    owner_check: Callable[[], tuple[bool, int | str]] | None = None,
) -> dict[str, Any]:
    """Called after the supervisor has saved ended and released its locks."""
    error = None
    actor: int | str = "unassigned"
    try:
        current, actor = owner_check() if owner_check else (True, actor)
        if current:
            workers = continue_workers(
                repo,
                parent,
                state_dir=state_dir,
                owner_check=lambda: owner_check()[0] if owner_check else True,
            )
            if any(row.get("error") for row in workers):
                error = "publication_failed"
        else:
            error = "log_owner_mismatch"
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        error = str(exc) if isinstance(exc, PublicationError) else "publication_failed"
    try:
        capture_supervised_exit(repo, parent, generation, state_dir=state_dir)
    except (ValueError, OSError, KeyError, TypeError):
        error = error or "journal_unavailable"
    try:
        current, actor = owner_check() if owner_check else (True, actor)
        if not current:
            error = "log_owner_mismatch"
        if not capture_exit(
            repo,
            parent,
            generation,
            "ended",
            state_dir=state_dir,
            root=root,
            publication_actor=actor,
            publication_error=error,
        ):
            error = error or "input_capture_failed"
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError):
        error = error or "input_capture_failed"
    try:
        current, actor = owner_check() if owner_check else (True, actor)
        if current:
            decision = publish_decisions(
                repo,
                parent,
                state_dir=state_dir,
                root=root,
                owner_check=lambda: owner_check()[0] if owner_check else True,
            )
            error = error or decision.get("error")
        else:
            error = "log_owner_mismatch"
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        error = str(exc) if isinstance(exc, PublicationError) else "publication_failed"
    try:
        current, actor = owner_check() if owner_check else (True, actor)
        if not current:
            error = "log_owner_mismatch"
        return record_exit(
            repo,
            parent,
            generation,
            "ended",
            state_dir=state_dir,
            root=root,
            publication_error=error,
            publication_actor=actor,
        )
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError):
        return unavailable_exit(repo, parent, generation, "ended")


def capture_supervised_exit(
    repo: str, parent: int, generation: int, *, state_dir: Path
) -> None:
    """Capture the saved assignment outcome once per generation, before publishing.

    This is a machine observation about the ended assignment. It does not
    reconstruct a missing runtime transcript or infer a new parent decision.
    """
    from decision_logs.capture import missing, record, source
    from decision_logs.schema import CHANGE_FIELDS, new_id

    log = decision_journal(repo, parent, state_dir=state_dir)
    key = f"supervisor-ended:{generation}"
    with locked(log.path.parent / "supervisor-exit-record.json"):
        if any(e["key"] == key for e in log.read()["entries"]):
            return
        payload = {"parent": parent, "generation": generation, "assignment": "ended"}
        row = record(
            "result",
            {
                "repo": log.repo,
                "parent": parent,
                "issue": None,
                "activity_key": new_id(),
                "delegation": None,
                "review_key": None,
            },
            {
                "action_id": None,
                "previous_result_id": None,
                "verifies": [],
                "status": "success",
                "summary": f"dispatcher.supervisor: parent #{parent} generation {generation} assignment ended; matching workflow receipt and runtime cleanup verified",
                "changes": dict.fromkeys(CHANGE_FIELDS, "unconfirmed"),
                "evidence": [
                    source("dispatcher.supervisor", "saved ended assignment", payload)
                ],
                "observer": "machine",
                "final_report": missing(
                    "assignment observation; see existing runtime and workflow records"
                ),
                "auxiliary": {
                    k: missing("assignment observation")
                    for k in (
                        "selected_model",
                        "effective_model",
                        "elapsed_seconds",
                        "wait_seconds",
                        "usage",
                    )
                },
                "repeat": None,
            },
        )
        log.capture(key, row)
