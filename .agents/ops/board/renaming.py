"""Explicit host-local renames, independent of the operator's conversation."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from parent.policy import ACTIVE

from .access import parent_state
from .display import update
from .errors import BoardError
from .membership import (
    assignment_owners,
    check_legacy_capacity,
    reference,
    session_name,
)
from .names import Assignment, for_parent, rename_assignment, resolve_name
from .safety import public
from .storage import Store, directory, session_schema


def rename(
    env: Mapping[str, str],
    *,
    current: str | None = None,
    parent: int | None = None,
    name: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    if (current is None) == (parent is None):
        raise BoardError("rename requires a current name or one legacy parent number")
    previous: Assignment | None
    with (
        parent_state(env) as parents,
        Store(directory(env)).transaction() as connection,
    ):
        sessions = session_schema(connection)
        if current is not None:
            previous = resolve_name(connection, current)
        else:
            matches = [key for key in parents if reference(key)[1] == parent]
            if len(matches) != 1:
                raise BoardError("rename requires a unique registered parent number")
            key = matches[0]
            owner = parents[key]
            if sessions:
                if owner["status"] not in ACTIVE:
                    raise BoardError("rename requires a current session assignment")
                previous = session_name(connection, parents, owner["session"])
            else:
                if owner["status"] == "ended":
                    raise BoardError("cannot rename an ended parent")
                check_legacy_capacity(parents, owner["session"])
                previous = for_parent(connection, *reference(key))
        if previous is None or not assignment_owners(connection, parents, previous):
            raise BoardError("parent has no live name to rename")
        assignment = rename_assignment(
            connection,
            previous,
            name=name,
            now=now if now is not None else datetime.now(UTC),
        )
        result = {
            "status": "unchanged" if previous == assignment else "renamed",
            "assignment_id": assignment.id,
            "old_name": previous.name,
            "new_name": assignment.name,
        }
        if not sessions:
            result.update(repo=previous.repo, parent=previous.parent)
        public(result, parents, env)
    # Keep the committed rename if the separate display projection fails.
    return {**result, "display_sync": update(env, [assignment.id], renamed=True)[0]}
