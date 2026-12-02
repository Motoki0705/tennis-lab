"""Version 8: bind board names to sessions, keeping the saved history graph."""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from parent.policy import ACTIVE

from .errors import BoardError
from .membership import check_legacy_capacity
from .names import timestamp
from .session_key import session_key

TABLES = (
    "name_assignments",
    "posts",
    "recipients",
    "deliveries",
    "name_renames",
    "reactions",
    "question_details",
)
_REFERENCES = re.compile(r'REFERENCES "?(\w+)"?\(')


def _parallel_table(table: str, sql: str) -> str:
    sql, count = re.subn(
        rf'^CREATE TABLE "?{table}"? \(', f"CREATE TABLE {table}_v8 (", sql
    )
    if count != 1:
        raise BoardError("inconsistent board table during session migration")
    sql = _REFERENCES.sub(lambda match: f"REFERENCES {match[1]}_v8(", sql)
    if table == "name_assignments":
        before = "retired_at TEXT,"
        after = (
            "retired_at TEXT, session_key TEXT,"
            "CHECK (retired_at IS NOT NULL OR session_key IS NOT NULL),"
        )
    elif table in {"posts", "recipients"}:
        prefix = "sender_" if table == "posts" else ""
        before = f"{prefix}repo IS NOT NULL AND {prefix}parent IS NOT NULL"
        after = f"({prefix}repo IS NULL) = ({prefix}parent IS NULL)"
    else:
        return sql
    if before not in sql:
        raise BoardError("inconsistent board identity during session migration")
    return sql.replace(before, after, 1)


def _copy_assignments(
    connection: sqlite3.Connection, owners: Mapping[str, Any], stamp: str
) -> None:
    rows = connection.execute(
        "SELECT id, name, repo, parent, identifier, assigned_at, retired_at FROM name_assignments"
    ).fetchall()
    active = {row["session"] for row in owners.values() if row["status"] in ACTIVE}
    released = Counter(
        owner["session"]
        for _, _, repo, parent, _, _, retired in rows
        if retired is None
        if (owner := owners.get(f"{repo.casefold()}#{parent}")) is not None
        if owner["status"] == "released"
    )
    for assignment_id, name, repo, parent, identifier, assigned, retired in rows:
        owner = owners.get(f"{repo.casefold()}#{parent}")
        key = None
        if retired is None:
            # A live v7 row belongs to the registry's current owner. Already
            # retired IDs may predate that owner and have no provable binding.
            if owner is not None:
                identity = owner["session"]
                if owner["status"] in ACTIVE or (
                    owner["status"] == "released"
                    and identity not in active
                    and released[identity] == 1
                ):
                    key = session_key(identity)
            if owner is None or owner["status"] not in ACTIVE:
                retired = max(assigned, stamp)
        connection.execute(
            "INSERT INTO name_assignments_v8 VALUES(?,?,?,?,?,?,?,?)",
            (assignment_id, name, repo, parent, identifier, assigned, retired, key),
        )


def _metadata(connection: sqlite3.Connection) -> None:
    connection.execute(
        """CREATE TABLE parent_identifiers (
            repo TEXT NOT NULL,
            parent INTEGER NOT NULL CHECK (parent > 0),
            identifier TEXT,
            PRIMARY KEY (repo, parent)
        )"""
    )
    connection.execute(
        """INSERT INTO parent_identifiers
           SELECT repo, parent, identifier FROM name_assignments
           WHERE id IN (SELECT MAX(id) FROM name_assignments GROUP BY repo, parent)"""
    )
    connection.execute(
        """CREATE TABLE question_subjects (
            post_id TEXT PRIMARY KEY NOT NULL REFERENCES posts(id),
            repo TEXT NOT NULL,
            parent INTEGER NOT NULL CHECK (parent > 0)
        )"""
    )
    connection.execute(
        """INSERT INTO question_subjects
           SELECT id, sender_repo, sender_parent FROM posts
           WHERE kind='question' AND sender_parent IS NOT NULL"""
    )
    connection.execute(
        """CREATE TRIGGER question_subjects_insert BEFORE INSERT ON question_subjects
           WHEN EXISTS (SELECT 1 FROM question_subjects WHERE post_id=NEW.post_id)
             OR NOT EXISTS (SELECT 1 FROM posts WHERE id=NEW.post_id AND kind='question')
           BEGIN SELECT RAISE(ABORT, 'a subject requires a new question record'); END"""
    )
    for operation in ("UPDATE", "DELETE"):
        connection.execute(
            f"CREATE TRIGGER question_subjects_no_{operation.lower()} "
            f"BEFORE {operation} ON question_subjects "
            "BEGIN SELECT RAISE(ABORT, 'question subjects are immutable'); END"
        )


def upgrade(
    connection: sqlite3.Connection, owners: Mapping[str, Any], now: datetime
) -> None:
    """Copy the entire FK graph atomically in the caller's write transaction."""
    for identity in {row["session"] for row in owners.values()}:
        check_legacy_capacity(owners, identity)
    definitions = dict(
        connection.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
        )
    )
    auxiliaries = [
        sql
        for table, sql in connection.execute(
            """SELECT tbl_name, sql FROM sqlite_master
               WHERE type IN ('index','trigger') AND sql IS NOT NULL AND name!='live_parent'
               ORDER BY type, name"""
        )
        if table in TABLES
    ]
    for table in TABLES:
        connection.execute(_parallel_table(table, definitions[table]))
        if table == "name_assignments":
            _copy_assignments(connection, owners, timestamp(now))
        elif table == "name_renames":
            connection.execute(f"INSERT INTO {table}_v8 SELECT * FROM {table}")
        else:
            # Preserve row IDs as well as the public primary keys.
            columns = ", ".join(
                row[1] for row in connection.execute(f"PRAGMA table_info({table})")
            )
            connection.execute(
                f"INSERT INTO {table}_v8(rowid, {columns}) SELECT rowid, * FROM {table}"
            )
    connection.execute("PRAGMA defer_foreign_keys=ON")
    for table in reversed(TABLES):
        connection.execute(f"DROP TABLE {table}")
    for table in TABLES:
        connection.execute(f"ALTER TABLE {table}_v8 RENAME TO {table}")
    for sql in auxiliaries:
        connection.execute(sql)
    connection.execute(
        "CREATE UNIQUE INDEX live_session ON name_assignments(session_key) WHERE retired_at IS NULL"
    )
    _metadata(connection)
    if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise BoardError("inconsistent board history during session migration")
