"""Read a session's assignments with verified GitHub phases and local ownership."""

from __future__ import annotations

import re
import subprocess
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
from typing import Any

from issues.cli import repo_name

from .github import GitHub
from .history import History
from .policy import phase
from .session_records import dispatcher_owned, session_assignments, utc_timestamp
from .state import RegistryConflict, Store, assignment_matches


@dataclass(frozen=True)
class Assignment:
    repo: str
    parent: int
    generation: int
    status: str
    updated_at: str | None
    stale_time: bool
    origin: str | None
    handoff_generation: int | None


def _snapshot(store: Store, identity: str) -> list[Assignment]:
    with store.consistent_snapshot(hold_lock=True):
        result = []
        for key, owner in session_assignments(store, identity).items():
            repo, _, parent = key.rpartition("#")
            if not re.fullmatch(r"[1-9][0-9]*", parent):
                raise ValueError("invalid parent number in the registry")
            row = store.parents[key]
            stamp = utc_timestamp(row.get("assignment_updated_at"))
            matches = assignment_matches(row)
            result.append(
                Assignment(
                    repo_name(repo),
                    int(parent),
                    owner["generation"],
                    owner["status"],
                    stamp if matches else None,
                    "assignment_updated_at" in row and not matches,
                    "dispatcher"
                    if dispatcher_owned(row)
                    else row.get("assignment_origin"),
                    row.get("handoff_generation"),
                )
            )
        return sorted(result, key=lambda item: (item.repo, item.parent))


def _assignment_time(item: Assignment, history: History) -> dict[str, Any]:
    if item.updated_at is not None:
        return {
            "assignment_updated_at": item.updated_at,
            "assignment_updated_at_source": "registry",
        }
    if item.stale_time:
        return {
            "assignment_updated_at": None,
            "assignment_updated_at_reason": "assignment_timestamp_owner_mismatch",
        }
    if item.status == "handoff_pending":
        expected = {"handoff_pending"}
    elif item.origin == "dispatcher":
        expected = set()
    elif item.origin == "handoff" or item.handoff_generation == item.generation:
        expected = {"handoff"}
    elif item.origin == "register":
        expected = {"assigned"}
    else:
        expected = {"assigned", "handoff"}
    matches = [
        record
        for record in history.records
        if record.family == "parent-session"
        and record.publisher_verified
        and record.payload.get("event") in expected
        and type(record.payload.get("generation")) is int
        and record.payload["generation"] == item.generation
    ]
    if len(matches) == 1:
        timestamps = {
            comment["id"]: comment.get("created_at") for comment in history.comments
        }
        record = matches[0]
        if timestamp := utc_timestamp(timestamps.get(record.comment_id)):
            return {
                "assignment_updated_at": timestamp,
                "assignment_updated_at_source": record.url,
            }
    return {
        "assignment_updated_at": None,
        "assignment_updated_at_reason": "missing_verified_assignment_timestamp",
    }


def list_assignments(store: Store, identity: str) -> list[dict[str, Any]]:
    before = _snapshot(store, identity)
    result = []
    for repo, items in groupby(before, key=lambda item: item.repo):
        try:
            with closing(GitHub(repo)) as gh, gh.history_read_scope():
                gh.evidence_directory = store.directory / "evidence-issues"
                login = gh.authenticated_login()
                for item in items:
                    history = gh.record_history(item.parent, login)
                    result.append(
                        {
                            "repo": repo,
                            "parent": item.parent,
                            "status": item.status,
                            "phase": phase(history.session_events()),
                            **_assignment_time(item, history),
                        }
                    )
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            raise ValueError(
                f"could not read verified assignment history in {repo}"
            ) from exc
    if before != _snapshot(store, identity):
        raise RegistryConflict(
            "session assignments changed during GitHub retrieval; retry the command"
        )
    return result
