"""Join the parent ownership index to board names across both schema versions."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Mapping
from typing import Any

from parent.policy import ACTIVE
from parent.session_records import assignments_for

from .errors import BoardError
from .names import Assignment, canonical_name, for_parent, for_session
from .session_key import session_key
from .storage import session_schema

REFERENCE = re.compile(r"([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+)#([1-9][0-9]*)")


def reference(key: str) -> tuple[str, int]:
    match = REFERENCE.fullmatch(key)
    if match is None:
        raise BoardError("invalid parent registry reference")
    return match[1].casefold(), int(match[2])


def check_legacy_capacity(owners: Mapping[str, Any], identity: str) -> None:
    if len(assignments_for(owners, identity)) > 1:
        raise BoardError("board schema 7 cannot represent multiple session assignments")


def session_name(
    connection: sqlite3.Connection, owners: Mapping[str, Any], identity: str
) -> Assignment | None:
    if session_schema(connection):
        assignment = for_session(connection, identity)
    else:
        check_legacy_capacity(owners, identity)
        keys = assignments_for(owners, identity)
        assignment = (
            for_parent(connection, *reference(next(iter(keys)))) if keys else None
        )
    if assignment is None or assignment.retired_at is not None:
        return None
    canonical_name(assignment.name)
    return assignment


def require_name(
    connection: sqlite3.Connection, owners: Mapping[str, Any], identity: str
) -> Assignment:
    assignment = session_name(connection, owners, identity)
    if assignment is not None:
        return assignment
    refs = [
        f"{repo}#{parent}"
        for repo, parent in map(reference, sorted(assignments_for(owners, identity)))
    ]
    label = f"active parent {refs[0]}" if len(refs) == 1 else "active session"
    raise BoardError(
        f"{label} has no live board name; retry parent register to synchronize active parents"
    )


def assignment_owners(
    connection: sqlite3.Connection, owners: Mapping[str, Any], assignment: Assignment
) -> dict[str, dict[str, Any]]:
    if assignment.retired_at is not None:
        return {}
    if session_schema(connection):
        identity = next(
            (
                row["session"]
                for row in owners.values()
                if row["status"] in ACTIVE
                and session_key(row["session"]) == assignment.session_key
            ),
            None,
        )
        return assignments_for(owners, identity) if identity is not None else {}
    key = f"{assignment.repo}#{assignment.parent}"
    row = owners.get(key)
    if row is None or row["status"] == "ended":
        return {}
    check_legacy_capacity(owners, row["session"])
    return {key: row}


def identifier_for(
    connection: sqlite3.Connection,
    repo: str,
    parent: int,
    assignment: Assignment | None,
) -> str | None:
    if not session_schema(connection):
        return assignment.identifier if assignment else None
    row = connection.execute(
        "SELECT identifier FROM parent_identifiers WHERE repo=? AND parent=?",
        (repo, parent),
    ).fetchone()
    return row[0] if row is not None else None
