"""Reconcile session names after a parent ownership change."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from parent.policy import ACTIVE

from .access import parent_registry, registry
from .names import timestamp
from .session_key import session_key
from .storage import Store, directory, session_schema


def departed_assignments(
    connection: sqlite3.Connection, owners: Mapping[str, Any]
) -> set[int]:
    live_keys = {
        session_key(row["session"])
        for row in owners.values()
        if row["status"] in ACTIVE
        and not row["session"].startswith("dispatcher-reservation:")
    }
    return {
        assignment_id
        for assignment_id, key in connection.execute(
            "SELECT id, session_key FROM name_assignments WHERE retired_at IS NULL"
        )
        if key not in live_keys
    }


def reconcile_departed(env: Mapping[str, str], *, now: datetime | None = None) -> None:
    store = Store(directory(env))
    if not store.path.exists() and not store.path.is_symlink():
        return
    with store.read() as connection:
        if not session_schema(connection) or not departed_assignments(
            connection, registry(env)
        ):
            return
    with parent_registry(env) as owners, store.transaction() as connection:
        if not session_schema(connection):
            return
        # Consult the full records before persisting a retirement. Loading them
        # checks for interrupted saves where a split record disagrees with its index.
        departed = departed_assignments(connection, owners.parents)
        stamp = timestamp(datetime.now(UTC) if now is None else now)
        connection.executemany(
            "UPDATE name_assignments SET retired_at=max(assigned_at, ?) "
            "WHERE id=? AND retired_at IS NULL",
            ((stamp, assignment_id) for assignment_id in departed),
        )
