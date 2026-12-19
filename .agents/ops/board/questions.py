"""Read the outstanding questions addressed to the reserved human."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from .access import registry
from .errors import BoardError
from .membership import assignment_owners
from .names import by_id
from .records import question_subject, subject_view
from .safety import public
from .storage import Store, directory, session_schema


@dataclass(frozen=True)
class Details:
    operation: str
    options: str
    while_waiting: str


def pending(env: Mapping[str, str], *, now: datetime | None = None) -> dict[str, Any]:
    parents = registry(env)
    observed = datetime.now(UTC) if now is None else now
    entries = []
    with Store(directory(env)).read() as connection:
        sessions = session_schema(connection)
        rows = connection.execute(
            """SELECT p.id, p.created_at, a.id, p.sender_repo, p.sender_parent, p.subject
               FROM recipients r JOIN posts p ON p.id=r.post_id
               JOIN name_assignments a ON a.id=p.sender_assignment_id
               WHERE r.assignment_id IS NULL AND r.response_state IS NULL
                 AND p.kind='question' AND a.retired_at IS NULL
               ORDER BY p.created_at, p.id"""
        )
        for post_id, created_at, assignment_id, repo, parent, subject in rows:
            assignment = by_id(connection, assignment_id)
            owners = assignment_owners(connection, parents, assignment)
            if not any(row["status"] == "active" for row in owners.values()):
                continue
            sender = {"name": assignment.name}
            if not sessions:
                sender.update(repo=repo, parent=parent)
            target = question_subject(
                connection,
                {"id": post_id, "sender_repo": repo, "sender_parent": parent},
            )
            entries.append(
                {
                    "id": post_id,
                    "created_at": created_at,
                    "age_seconds": max(
                        0,
                        int(
                            (
                                observed - datetime.fromisoformat(created_at)
                            ).total_seconds()
                        ),
                    ),
                    "sender": sender,
                    "subject": subject,
                    "question_subject": subject_view(target),
                }
            )
    if registry(env) != parents:
        raise BoardError("assignment registry changed during board lookup; retry")
    result = {"questions": entries}
    public(result, parents, env)
    return result
