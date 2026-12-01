"""Read the outstanding questions addressed to the reserved human."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from herdr_labels.service import registry

from .safety import public
from .storage import Store, directory


@dataclass(frozen=True)
class Details:
    operation: str
    options: str
    while_waiting: str


def pending(env: Mapping[str, str], *, now: datetime | None = None) -> dict[str, Any]:
    parents = registry(env)
    with Store(directory(env)).read() as connection:
        rows = connection.execute(
            """SELECT p.id, p.created_at, a.name, a.repo, a.parent, p.subject
               FROM recipients r JOIN posts p ON p.id=r.post_id
               JOIN name_assignments a ON a.id=p.sender_assignment_id
               WHERE r.assignment_id IS NULL AND r.response_state IS NULL
                 AND p.kind='question' AND a.retired_at IS NULL
               ORDER BY p.created_at, p.id"""
        ).fetchall()
    observed = datetime.now(UTC) if now is None else now
    result = {
        "questions": [
            {
                "id": post_id,
                "created_at": created_at,
                "age_seconds": max(
                    0,
                    int(
                        (observed - datetime.fromisoformat(created_at)).total_seconds()
                    ),
                ),
                "sender": {"name": name, "repo": repo, "parent": parent},
                "subject": subject,
            }
            for post_id, created_at, name, repo, parent, subject in rows
            if parents.get(f"{repo}#{parent}", {}).get("status") == "active"
        ]
    }
    public(result, parents, env)
    return result
