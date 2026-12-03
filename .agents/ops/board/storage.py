"""Private SQLite storage with explicit, transactional schema migrations."""

from __future__ import annotations

import fcntl
import os
import sqlite3
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .agy_schema import upgrade as _agy_schema
from .errors import BoardError, SchemaMigrationRequired
from .human_schema import upgrade as _human_schema


def _names_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        """CREATE TABLE name_assignments (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL COLLATE NOCASE,
            repo TEXT NOT NULL,
            parent INTEGER NOT NULL CHECK (parent > 0),
            identifier TEXT,
            assigned_at TEXT NOT NULL,
            retired_at TEXT,
            CHECK (retired_at IS NULL OR retired_at >= assigned_at)
        )"""
    )
    connection.execute(
        "CREATE UNIQUE INDEX live_name ON name_assignments(name) WHERE retired_at IS NULL"
    )
    connection.execute(
        "CREATE UNIQUE INDEX live_parent ON name_assignments(repo, parent) WHERE retired_at IS NULL"
    )


def _posts_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        """CREATE TABLE posts (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            sender_assignment_id INTEGER NOT NULL REFERENCES name_assignments(id),
            sender_name TEXT NOT NULL,
            sender_repo TEXT NOT NULL,
            sender_parent INTEGER NOT NULL,
            kind TEXT NOT NULL CHECK (kind IN ('info','question','request','reply')),
            broadcast INTEGER NOT NULL CHECK (broadcast IN (0,1)),
            subject TEXT NOT NULL,
            body TEXT NOT NULL,
            in_reply_to TEXT REFERENCES posts(id),
            thread_id TEXT NOT NULL REFERENCES posts(id),
            CHECK ((kind = 'reply') = (in_reply_to IS NOT NULL))
        )"""
    )
    connection.execute("CREATE INDEX posts_thread ON posts(thread_id, id)")
    connection.execute("CREATE INDEX posts_sender ON posts(sender_assignment_id, id)")
    connection.execute(
        """CREATE TABLE recipients (
            post_id TEXT NOT NULL REFERENCES posts(id),
            assignment_id INTEGER NOT NULL REFERENCES name_assignments(id),
            name TEXT NOT NULL,
            repo TEXT NOT NULL,
            parent INTEGER NOT NULL,
            read_at TEXT,
            response_state TEXT CHECK (response_state IN ('answered','accepted','declined','done')),
            responded_at TEXT,
            PRIMARY KEY (post_id, assignment_id),
            CHECK ((response_state IS NULL) = (responded_at IS NULL)),
            CHECK (response_state IS NULL OR read_at IS NOT NULL)
        )"""
    )
    connection.execute(
        "CREATE INDEX recipients_inbox ON recipients(assignment_id, post_id)"
    )
    connection.execute(
        """CREATE TABLE deliveries (
            post_id TEXT NOT NULL,
            assignment_id INTEGER NOT NULL,
            idempotency_key TEXT NOT NULL UNIQUE,
            engine TEXT CHECK (engine IN ('claude','codex')),
            state TEXT NOT NULL CHECK (state IN ('pending','held','notified','delivery_failed')),
            reason TEXT,
            retryable INTEGER NOT NULL DEFAULT 0 CHECK (retryable IN (0,1)),
            attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
            attempted_at TEXT,
            notified_at TEXT,
            PRIMARY KEY (post_id, assignment_id),
            FOREIGN KEY (post_id, assignment_id) REFERENCES recipients(post_id, assignment_id),
            CHECK (state != 'notified' OR notified_at IS NOT NULL)
        )"""
    )
    # Text and recipient identity are append-only even for direct SQL clients.
    for table in ("posts", "recipients", "deliveries"):
        connection.execute(
            f"CREATE TRIGGER {table}_no_delete BEFORE DELETE ON {table} "
            "BEGIN SELECT RAISE(ABORT, 'board history is append-only'); END"
        )
    connection.execute(
        "CREATE TRIGGER posts_no_update BEFORE UPDATE ON posts "
        "BEGIN SELECT RAISE(ABORT, 'board posts are immutable'); END"
    )
    # SQLite REPLACE can bypass delete triggers when recursive_triggers is off.
    for table, existing in (
        ("posts", "id=NEW.id"),
        ("recipients", "post_id=NEW.post_id AND assignment_id=NEW.assignment_id"),
        ("deliveries", "post_id=NEW.post_id AND assignment_id=NEW.assignment_id"),
    ):
        connection.execute(
            f"CREATE TRIGGER {table}_no_replace BEFORE INSERT ON {table} "
            f"WHEN EXISTS(SELECT 1 FROM {table} WHERE {existing}) "
            "BEGIN SELECT RAISE(ABORT, 'board history cannot be replaced'); END"
        )
    for table, columns in (
        ("recipients", "post_id, assignment_id, name, repo, parent"),
        ("deliveries", "post_id, assignment_id, idempotency_key"),
    ):
        connection.execute(
            f"CREATE TRIGGER {table}_identity BEFORE UPDATE OF {columns} ON {table} "
            "BEGIN SELECT RAISE(ABORT, 'board recipient identity is immutable'); END"
        )


def _renames_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        """CREATE TABLE name_renames (
            id INTEGER PRIMARY KEY,
            assignment_id INTEGER NOT NULL REFERENCES name_assignments(id),
            old_name TEXT NOT NULL COLLATE NOCASE,
            new_name TEXT NOT NULL COLLATE NOCASE,
            renamed_at TEXT NOT NULL,
            CHECK (old_name != new_name)
        )"""
    )
    connection.execute("CREATE INDEX renamed_names ON name_renames(old_name)")
    for operation in ("UPDATE", "DELETE"):
        connection.execute(
            f"CREATE TRIGGER name_renames_no_{operation.lower()} "
            f"BEFORE {operation} ON name_renames "
            "BEGIN SELECT RAISE(ABORT, 'board rename history is append-only'); END"
        )
    connection.execute(
        "CREATE TRIGGER name_renames_no_replace BEFORE INSERT ON name_renames "
        "WHEN EXISTS(SELECT 1 FROM name_renames WHERE id=NEW.id) "
        "BEGIN SELECT RAISE(ABORT, 'board rename history cannot be replaced'); END"
    )


def _reactions_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        """CREATE TABLE reactions (
            post_id TEXT NOT NULL REFERENCES posts(id),
            reactor_type TEXT NOT NULL CHECK (reactor_type IN ('parent','human')),
            assignment_id INTEGER REFERENCES name_assignments(id),
            emoji TEXT NOT NULL,
            created_at TEXT NOT NULL,
            CHECK ((reactor_type = 'parent' AND assignment_id IS NOT NULL)
                OR (reactor_type = 'human' AND assignment_id IS NULL))
        )"""
    )
    connection.execute(
        "CREATE UNIQUE INDEX reactions_parent ON reactions(post_id, assignment_id, emoji) "
        "WHERE reactor_type='parent'"
    )
    # The reserved human participant has no parent assignment. A partial index
    # also enforces uniqueness here, where a nullable composite key would not.
    connection.execute(
        "CREATE UNIQUE INDEX reactions_human ON reactions(post_id, emoji) "
        "WHERE reactor_type='human'"
    )
    connection.execute(
        "CREATE INDEX reactions_post ON reactions(post_id, emoji, reactor_type, assignment_id)"
    )


def _question_details_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        """CREATE TABLE question_details (
            post_id TEXT PRIMARY KEY NOT NULL REFERENCES posts(id),
            operation TEXT NOT NULL CHECK (length(trim(operation)) > 0),
            options TEXT NOT NULL CHECK (length(trim(options)) > 0),
            while_waiting TEXT NOT NULL CHECK (length(trim(while_waiting)) > 0)
        )"""
    )
    connection.execute(
        """CREATE TRIGGER question_details_insert BEFORE INSERT ON question_details
           WHEN EXISTS (SELECT 1 FROM question_details WHERE post_id=NEW.post_id)
             OR NOT EXISTS (SELECT 1 FROM posts WHERE id=NEW.post_id AND kind='question')
           BEGIN SELECT RAISE(ABORT, 'question details require a new question record'); END"""
    )
    for operation in ("UPDATE", "DELETE"):
        connection.execute(
            f"CREATE TRIGGER question_details_no_{operation.lower()} BEFORE {operation} ON question_details "
            "BEGIN SELECT RAISE(ABORT, 'question details are immutable'); END"
        )


# Entry N upgrades user_version N to N+1. Append migrations; never edit a
# released migration.
MIGRATIONS: tuple[Callable[[sqlite3.Connection], None], ...] = (
    _names_schema,
    _posts_schema,
    _renames_schema,
    _reactions_schema,
    _human_schema,
    _agy_schema,
    _question_details_schema,
)
SCHEMA_VERSION = len(MIGRATIONS)
# Ordinary creation stays compatible with v7. Session activation upgrades the
# live database (including first creation) with a fenced ownership snapshot.
SESSION_SCHEMA_VERSION = 8
_DATABASE_ERROR = "board database unavailable, corrupt or inconsistent"


def directory(env: Mapping[str, str]) -> Path:
    base = Path(env.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    if not base.is_absolute():
        raise BoardError("XDG_STATE_HOME must be absolute")
    return base / "tennis-lab-agents/board"


def _version(connection: sqlite3.Connection) -> int:
    version: int = connection.execute("PRAGMA user_version").fetchone()[0]
    if not 0 <= version <= SCHEMA_VERSION and version != SESSION_SCHEMA_VERSION:
        raise BoardError("unknown board schema version")
    return version


def schema_version(connection: sqlite3.Connection) -> int:
    version = _version(connection)
    if version not in (SCHEMA_VERSION, SESSION_SCHEMA_VERSION):
        raise SchemaMigrationRequired(
            "board schema requires migration during runtime activation; run tl-runtime update"
        )
    return version


def session_schema(connection: sqlite3.Connection) -> bool:
    return _version(connection) == SESSION_SCHEMA_VERSION


def _validate(connection: sqlite3.Connection) -> None:
    sessions = schema_version(connection) == SESSION_SCHEMA_VERSION
    if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
        raise BoardError("board database integrity check failed")
    connection.execute(
        "SELECT id, name, repo, parent, identifier, assigned_at, retired_at FROM name_assignments LIMIT 0"
    )
    indexes = {
        row[1] for row in connection.execute("PRAGMA index_list(name_assignments)")
    }
    assignment_index = "live_session" if sessions else "live_parent"
    if not {"live_name", assignment_index} <= indexes or (
        sessions and "live_parent" in indexes
    ):
        raise BoardError("board schema is incomplete")
    if sessions:
        connection.execute("SELECT session_key FROM name_assignments LIMIT 0")
        connection.execute(
            "SELECT repo, parent, identifier FROM parent_identifiers LIMIT 0"
        )
        connection.execute(
            "SELECT post_id, repo, parent FROM question_subjects LIMIT 0"
        )
    connection.execute(
        "SELECT id, created_at, sender_assignment_id, sender_name, sender_repo, "
        "sender_parent, kind, broadcast, subject, body, in_reply_to, thread_id FROM posts LIMIT 0"
    )
    connection.execute(
        "SELECT post_id, assignment_id, name, repo, parent, read_at, response_state, "
        "responded_at FROM recipients LIMIT 0"
    )
    connection.execute(
        "SELECT post_id, assignment_id, idempotency_key, engine, state, reason, retryable, "
        "attempts, attempted_at, notified_at FROM deliveries LIMIT 0"
    )
    connection.execute(
        "SELECT id, assignment_id, old_name, new_name, renamed_at FROM name_renames LIMIT 0"
    )
    connection.execute(
        "SELECT post_id, reactor_type, assignment_id, emoji, created_at FROM reactions LIMIT 0"
    )
    connection.execute(
        "SELECT post_id, operation, options, while_waiting FROM question_details LIMIT 0"
    )
    reaction_indexes = {
        row[1] for row in connection.execute("PRAGMA index_list(reactions)")
    }
    if not {"reactions_parent", "reactions_human"} <= reaction_indexes:
        raise BoardError("board reactions schema is incomplete")
    for table in ("recipients", "deliveries"):
        if f"{table}_human" not in {
            row[1] for row in connection.execute(f"PRAGMA index_list({table})")
        }:
            raise BoardError("board human participant schema is incomplete")


class Store:
    def __init__(self, root: Path) -> None:
        self.directory = root
        self.path = root / "board.sqlite3"

    @contextmanager
    def _schema_lock(self, *, create: bool) -> Iterator[None]:
        if create:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.directory.chmod(0o700)
        # Serialize first creation/migration, including the gap between O_EXCL
        # and SQLite's first transaction. Ordinary writes use SQLite's lock.
        fd = os.open(
            self.directory / "schema.lock",
            os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW,
            0o600,
        )
        with os.fdopen(fd, "r+") as lock:
            os.fchmod(lock.fileno(), 0o600)
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _connect(self, *, create: bool) -> sqlite3.Connection:
        with self._schema_lock(create=create):
            return self._open_write(create=create)

    def _open_write(
        self,
        *,
        create: bool,
        migrate: Callable[[sqlite3.Connection], None] | None = None,
    ) -> sqlite3.Connection:
        db_fd = None
        if create:
            with suppress(FileExistsError):
                db_fd = os.open(
                    self.path,
                    os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW,
                    0o600,
                )
        created = db_fd is not None
        if db_fd is None:
            db_fd = os.open(self.path, os.O_RDWR | os.O_NOFOLLOW)
        with os.fdopen(db_fd, "rb") as database:
            os.fchmod(database.fileno(), 0o600)
        connection = sqlite3.connect(
            self.path.as_uri() + "?mode=rw", uri=True, isolation_level=None, timeout=20
        )
        try:
            version = _version(connection)
            if version == 0 and not created:
                raise BoardError("unversioned board database; refusing to replace it")
            if create and not created:
                schema_version(connection)
            connection.execute("PRAGMA foreign_keys=ON")
            if connection.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise BoardError("board requires SQLite WAL mode")
            connection.execute("BEGIN IMMEDIATE")
            version = _version(connection)
            if version == 0 and not created:
                raise BoardError("unversioned board database; refusing to replace it")
            if create and not created:
                schema_version(connection)
            for index in range(version, SCHEMA_VERSION):
                MIGRATIONS[index](connection)
                connection.execute(f"PRAGMA user_version={index + 1}")
            _validate(connection)
            if migrate is not None:
                migrate(connection)
            connection.commit()
            return connection
        except BaseException:
            connection.close()
            raise

    def migrate_existing(self) -> None:
        """Apply the write path's migrations without initializing a missing DB."""
        try:
            self._connect(create=False).close()
        except sqlite3.Error:
            raise BoardError(_DATABASE_ERROR) from None

    def migrate_sessions(
        self,
        owners: Mapping[str, Any],
        *,
        now: datetime | None = None,
        finalize: Callable[[sqlite3.Connection, dict[str, int]], None] | None = None,
        initialize: bool = False,
    ) -> dict[str, int] | None:
        """Upgrade under the caller's ownership fence and return compared row counts."""
        from .session_schema import upgrade

        counts = None

        def migrate(connection: sqlite3.Connection) -> None:
            nonlocal counts
            if session_schema(connection):
                if (
                    connection.execute("PRAGMA foreign_key_check").fetchone()
                    is not None
                ):
                    raise BoardError("inconsistent board history")
                return
            compared = upgrade(connection, owners, now or datetime.now(UTC))
            connection.execute(f"PRAGMA user_version={SESSION_SCHEMA_VERSION}")
            _validate(connection)
            if finalize is not None:
                finalize(connection, compared)
            counts = compared

        try:
            with self._schema_lock(create=initialize):
                if initialize and not (self.path.exists() or self.path.is_symlink()):
                    for suffix in ("-wal", "-shm"):
                        sidecar = self.path.with_name(self.path.name + suffix)
                        if sidecar.exists() or sidecar.is_symlink():
                            raise BoardError(
                                "board database is missing while SQLite sidecars remain"
                            )
                    # Publish a complete new DB. An interruption before the
                    # rename leaves the shared database absent and retryable.
                    with TemporaryDirectory(
                        prefix=".initializing-", dir=self.directory
                    ) as temporary:
                        staged = Store(Path(temporary))
                        staged._open_write(create=True, migrate=migrate).close()
                        if staged.path.with_name(staged.path.name + "-wal").exists():
                            raise BoardError(
                                "initial board database was not checkpointed"
                            )
                        os.replace(staged.path, self.path)
                        fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
                        try:
                            os.fsync(fd)
                        finally:
                            os.close(fd)
                else:
                    self._open_write(create=False, migrate=migrate).close()
        except sqlite3.Error:
            raise BoardError(_DATABASE_ERROR) from None
        return counts

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """A complete write unit. Name checks and allocation share this lock."""
        connection = None
        try:
            connection = self._connect(create=True)
            connection.execute("BEGIN IMMEDIATE")
            # A newer generation may have migrated the DB since _connect.
            schema_version(connection)
            yield connection
            connection.commit()
        except sqlite3.Error:
            raise BoardError(_DATABASE_ERROR) from None
        finally:
            if connection is not None:
                connection.close()  # Rolls back an incomplete transaction.

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        """A snapshot that cannot initialize, migrate or mutate board state."""
        connection = None
        try:
            if not self.path.is_file() or self.path.is_symlink():
                raise BoardError(
                    "board database is missing; run parent register to assign a name"
                )
            connection = sqlite3.connect(
                self.path.as_uri() + "?mode=ro",
                uri=True,
                isolation_level=None,
                timeout=20,
            )
            connection.execute("PRAGMA query_only=ON")
            connection.execute("BEGIN")
            _validate(connection)
            yield connection
        except sqlite3.Error:
            raise BoardError(_DATABASE_ERROR) from None
        finally:
            if connection is not None:
                connection.close()
