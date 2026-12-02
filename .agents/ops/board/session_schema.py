"""Version 8: bind board names to sessions, keeping the saved history graph."""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from collections.abc import Mapping
from datetime import datetime
from hashlib import sha256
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


def _assignments(
    rows: list[tuple[Any, ...]], owners: Mapping[str, Any], stamp: str
) -> list[tuple[Any, ...]]:
    active = {
        row["session"]
        for row in owners.values()
        if row["status"] in ACTIVE
        and not row["session"].startswith("dispatcher-reservation:")
    }
    released = Counter(
        owner["session"]
        for _, _, repo, parent, _, _, retired in rows
        if retired is None
        if (owner := owners.get(f"{repo.casefold()}#{parent}")) is not None
        if owner["status"] == "released"
    )
    expected = []
    for assignment_id, name, repo, parent, identifier, assigned, retired in rows:
        owner = owners.get(f"{repo.casefold()}#{parent}")
        key = None
        if retired is None:
            current = owner is not None and owner["status"] in ACTIVE
            # A live v7 row belongs to the registry's current owner. Already
            # retired IDs and unaccepted reservations have no proved session.
            if owner is not None and not owner["session"].startswith(
                "dispatcher-reservation:"
            ):
                identity = owner["session"]
                if current or (
                    owner["status"] == "released"
                    and identity not in active
                    and released[identity] == 1
                ):
                    key = session_key(identity)
            if not current or key is None:
                retired = max(assigned, stamp)
        expected.append(
            (assignment_id, name, repo, parent, identifier, assigned, retired, key)
        )
    return expected


def _history(connection: sqlite3.Connection) -> dict[str, tuple[int, bytes]]:
    """Fingerprint all values and row identities without collecting post bodies."""
    history = {}
    for table in TABLES[1:]:
        digest = sha256()
        count = 0
        for row in connection.execute(f"SELECT rowid, * FROM {table} ORDER BY rowid"):
            count += 1
            digest.update(repr(row).encode("utf-8") + b"\n")
        history[table] = count, digest.digest()
    return history


def _unread(connection: sqlite3.Connection) -> set[tuple[int | None, str]]:
    return set(
        connection.execute(
            "SELECT assignment_id, post_id FROM recipients WHERE read_at IS NULL"
        )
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
) -> dict[str, int]:
    """Copy the entire FK graph atomically in the caller's write transaction."""
    for identity in {row["session"] for row in owners.values()}:
        check_legacy_capacity(owners, identity)
    legacy_names = connection.execute(
        "SELECT * FROM name_assignments ORDER BY id"
    ).fetchall()
    by_parent = {
        f"{repo}#{parent}": (assignment_id, name)
        for assignment_id, name, repo, parent, _, _, retired in legacy_names
        if retired is None
    }
    live_names = {
        session_key(owner["session"]): by_parent[key]
        for key, owner in owners.items()
        if owner["status"] in ACTIVE
        and not owner["session"].startswith("dispatcher-reservation:")
        and key in by_parent
    }
    assignments = _assignments(legacy_names, owners, timestamp(now))
    history = _history(connection)
    unread = _unread(connection)
    identifiers = {
        (repo, parent): identifier
        for _, _, repo, parent, identifier, *_ in legacy_names
    }
    subjects = connection.execute(
        "SELECT id, sender_repo, sender_parent FROM posts "
        "WHERE kind='question' AND sender_parent IS NOT NULL ORDER BY id"
    ).fetchall()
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
            connection.executemany(
                "INSERT INTO name_assignments_v8 VALUES(?,?,?,?,?,?,?,?)", assignments
            )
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
    if _unread(connection) != unread:
        raise BoardError("session migration changed unread assignment/post pairs")
    for table, values in _history(connection).items():
        if values != history[table]:
            raise BoardError(f"session migration changed {table} history")
    if (
        connection.execute("SELECT * FROM name_assignments ORDER BY id").fetchall()
        != assignments
    ):
        raise BoardError("session migration changed name assignments")
    if {
        identity: (assignment_id, name)
        for identity, assignment_id, name in connection.execute(
            "SELECT session_key, id, name FROM name_assignments WHERE retired_at IS NULL"
        )
    } != live_names:
        raise BoardError("session migration changed current name ownership")
    if (
        dict(
            ((repo, parent), identifier)
            for repo, parent, identifier in connection.execute(
                "SELECT * FROM parent_identifiers"
            )
        )
        != identifiers
        or connection.execute(
            "SELECT * FROM question_subjects ORDER BY post_id"
        ).fetchall()
        != subjects
    ):
        raise BoardError("session migration changed parent or question metadata")
    return {
        **{table: count for table, (count, _) in history.items()},
        "name_assignments": len(assignments),
        "live_names": len(live_names),
        "unread": len(unread),
        "question_subjects": len(subjects),
        "parent_identifiers": len(identifiers),
        "mismatches": 0,
    }
