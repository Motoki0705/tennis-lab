"""Check the shared operational state through the candidate's readers."""

from __future__ import annotations

import fcntl
import os
import shutil
import sqlite3
import stat
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

from board.errors import BoardError, SchemaMigrationRequired
from board.session_schema import TABLES
from board.storage import Store as BoardStore
from board.storage import directory as board_directory
from board.storage import session_schema
from dispatcher.schedule import Schedule
from dispatcher.supervisor import managed
from lib.ops_review.progression import read_controller_state
from lib.state_files import (
    open_state_directory,
    read_state_lock,
    read_state_text,
    state_root,
)
from parent.session_records import LegacySessionError, prepare_legacy_sessions
from parent.state import Store, state_directory
from shared_memory.autodream_state import STATE_FILE, read_state


class StateIncompatible(ValueError):
    pass


class RegistryLockBusy(RuntimeError):
    pass


REGISTRY_LOCK_WAIT_SECONDS = 30.0
REGISTRY_LOCK_RETRY_SECONDS = 0.05
BOARD_STATE = "board/board.sqlite3"
REGISTRY_STATE = "parent-sessions/registry.json"
_MIGRATION_COUNTS = {
    *TABLES,
    "parents",
    "assigned_sessions",
    "pending_acceptance",
    "saved_session_records",
    "session_records_created",
    "session_records_updated",
    "missing_legacy",
    "summaries",
    "private_summaries",
    "live_names",
    "unread",
    "question_subjects",
    "parent_identifiers",
    "mismatches",
}


@dataclass(frozen=True)
class SessionMigration:
    required: bool
    counts: dict[str, int] | None


def _wait_for_registry_lock(lock: TextIO) -> None:
    deadline = time.monotonic() + REGISTRY_LOCK_WAIT_SECONDS
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return
        except BlockingIOError as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RegistryLockBusy(
                    "parent-sessions/registry.lock: shared lock unavailable "
                    f"after {REGISTRY_LOCK_WAIT_SECONDS:g} seconds"
                ) from exc
            time.sleep(min(remaining, REGISTRY_LOCK_RETRY_SECONDS))


@contextmanager
def _registry_snapshot(directory: Path) -> Iterator[Store]:
    store = Store(directory)
    path = directory / "registry.lock"
    with ExitStack() as stack:
        try:
            root = stack.enter_context(open_state_directory(directory, target=path))
            lock = stack.enter_context(read_state_lock(path, directory=root))
        except FileNotFoundError:
            pass  # An unused registry has no lock yet.
        else:
            _wait_for_registry_lock(lock)
            root.verify(path)
            root.verify_lock(path, lock)
        with store.snapshot():
            yield store


def _registry(directory: Path) -> None:
    with _registry_snapshot(directory) as store:
        for row in store.parents.values():
            managed(row)


def _progressions(directory: Path) -> None:
    for path in sorted((directory / "progressions").glob("*/state.json")):
        try:
            read_controller_state(path)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            OverflowError,
            RecursionError,
        ) as exc:
            raise ValueError(f"{path.parent.name}/state.json: {exc}") from exc


def _signature(path: Path) -> tuple[int, int, int, int, int] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{path.name} is not a regular file")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _migrate_board(store: BoardStore) -> None:
    try:
        store.migrate_existing()
    except Exception as exc:
        # Migration exceptions may include private paths and SQLite input.
        raise BoardError(f"schema migration failed ({type(exc).__name__})") from None


def _requires_migration(store: BoardStore) -> bool:
    try:
        with store.read():
            return False
    except SchemaMigrationRequired:
        return True


def _has_board(db: Path) -> bool:
    if _signature(db) is not None:
        return True
    for suffix in ("-wal", "-shm"):
        if _signature(db.with_name(db.name + suffix)) is not None:
            raise BoardError("board database is missing while SQLite sidecars remain")
    return False


def _copy_board(db: Path, copy: BoardStore) -> bool:
    if not _has_board(db):
        return False
    wal = db.with_name(db.name + "-wal")
    # SQLite can write WAL sidecars even with mode=ro. Open a private copy of
    # a stable DB/WAL pair for both migration and reading.
    for _ in range(3):
        before = [_signature(path) for path in (db, wal)]
        try:
            for path, signature in zip((db, wal), before, strict=True):
                target = copy.directory / path.name
                if signature is not None:
                    shutil.copyfile(path, target)
                else:
                    target.unlink(missing_ok=True)
        except FileNotFoundError:
            continue
        if before[0] is not None and before == [_signature(path) for path in (db, wal)]:
            return True
    raise ValueError("board database changed while checking its schema")


def _board(directory: Path) -> bool:
    with TemporaryDirectory(prefix="tl-board-verify-") as temporary:
        copy = BoardStore(Path(temporary))
        if not _copy_board(BoardStore(directory).path, copy) or not _requires_migration(
            copy
        ):
            return False
        _migrate_board(copy)
        with copy.read():
            return True


def _check_board() -> bool:
    try:
        return _board(board_directory(os.environ))
    except OSError as exc:
        raise BoardError(f"database snapshot failed ({type(exc).__name__})") from None


def _copy_registry(source: Path, target: Path) -> None:
    for suffix in ("", "parents", "sessions"):
        directory = source / suffix
        if not directory.exists() and not directory.is_symlink():
            continue
        with open_state_directory(directory, target=directory) as opened:
            paths = directory.glob("*.json") if suffix else (source / "registry.json",)
            for path in paths:
                try:
                    value = read_state_text(path, directory=opened)
                except FileNotFoundError:
                    if not suffix:
                        continue  # State directories may predate the first assignment.
                    raise
                destination = target / suffix
                destination.mkdir(parents=True, exist_ok=True, mode=0o700)
                fd = os.open(
                    destination / path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
                )
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    stream.write(value)
            opened.verify(directory)


def _receipt(connection: sqlite3.Connection) -> dict[str, int] | None:
    if not connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_migration'"
    ).fetchone():
        return None
    counts = dict(connection.execute("SELECT item, count FROM session_migration"))
    if (
        counts.keys() != _MIGRATION_COUNTS
        or any(type(value) is not int or value < 0 for value in counts.values())
        or counts["mismatches"] != 0
    ):
        raise BoardError("invalid board session migration receipt")
    return counts


def _migration_status(store: BoardStore) -> SessionMigration:
    if _has_board(store.path):
        try:
            with store.read() as connection:
                if session_schema(connection):
                    if (
                        connection.execute("PRAGMA foreign_key_check").fetchone()
                        is not None
                    ):
                        raise BoardError("board migration foreign key check failed")
                    return SessionMigration(False, _receipt(connection))
        except SchemaMigrationRequired:
            pass
    return SessionMigration(True, None)


def _migrate_sessions(registry: Store, board: BoardStore) -> dict[str, int] | None:
    for row in registry.parents.values():
        managed(row)
    session_counts, finalize = prepare_legacy_sessions(registry)

    def save_receipt(
        connection: sqlite3.Connection, board_counts: dict[str, int]
    ) -> None:
        finalize()
        connection.execute(
            "CREATE TABLE session_migration (item TEXT PRIMARY KEY, count INTEGER NOT NULL)"
        )
        counts = {**session_counts, **board_counts}
        connection.executemany(
            "INSERT INTO session_migration VALUES (?, ?)", counts.items()
        )
        if _receipt(connection) != counts:
            raise BoardError("could not verify the board session migration receipt")

    board_counts = board.migrate_sessions(
        registry.ownership_index(), finalize=save_receipt, initialize=True
    )
    return None if board_counts is None else {**session_counts, **board_counts}


def _migration_error(exc: Exception) -> BoardError:
    if isinstance(exc, (BoardError, LegacySessionError)):
        return BoardError(str(exc))
    # Other exceptions may carry SQLite input, paths, or session values.
    return BoardError(
        f"session migration inputs could not be validated ({type(exc).__name__})"
    )


def session_migration_dry_run() -> SessionMigration:
    """Rehearse on a private, matched copy of the registry, session files and DB/WAL."""
    source = state_directory()
    board = BoardStore(board_directory(os.environ))
    try:
        with TemporaryDirectory(prefix="tl-board-verify-") as temporary:
            root = Path(temporary)
            copy = BoardStore(root / "board")
            copy.directory.mkdir(mode=0o700)
            copied_registry = Store(root / "parent-sessions")
            with _registry_snapshot(source) as registry:
                owners = registry.ownership_index()
                records = registry.read_data()
                _copy_registry(source, copied_registry.directory)
                _copy_board(board.path, copy)
                if (
                    records != registry.read_data()
                    or records != copied_registry.read_data()
                ):
                    raise BoardError(
                        "registry copy disagrees with the live registry snapshot"
                    )
                with copied_registry.snapshot():
                    if owners != copied_registry.ownership_index():
                        raise BoardError(
                            "ownership index changed while copying board inputs"
                        )
            status = _migration_status(copy)
            if not status.required:
                return status
            with copied_registry.ownership(), copied_registry.locked():
                return SessionMigration(True, _migrate_sessions(copied_registry, copy))
    except RegistryLockBusy:
        raise
    except Exception as exc:
        raise _migration_error(exc) from None


def _activate_sessions(store: BoardStore) -> dict[str, int] | None:
    from .board_activation import guard
    from .context import current

    status = _migration_status(store)
    if not status.required:
        return status.counts
    registry = Store(state_directory())
    with guard(current()) as predecessor, registry.ownership(), registry.locked():
        if not predecessor and (_has_board(store.path) or registry.ownership_index()):
            raise BoardError(
                "the shared state requires an active board-compatible generation"
            )
        return _migrate_sessions(registry, store)


def migrate_board(*, session_migration: bool = False) -> dict[str, int] | None:
    """Migrate the live board as part of activation, after verification."""
    try:
        store = BoardStore(board_directory(os.environ))
        if session_migration:
            try:
                return _activate_sessions(store)
            except Exception as exc:
                raise _migration_error(exc) from None
        if _signature(store.path) is not None:
            _signature(store.path.with_name(store.path.name + "-wal"))
            if _requires_migration(store):
                _migrate_board(store)
    except ValueError as exc:
        raise StateIncompatible(f"{BOARD_STATE}: activation {exc}") from None
    except OSError as exc:
        raise StateIncompatible(
            f"{BOARD_STATE}: activation database check failed ({type(exc).__name__})"
        ) from None
    return None


def check() -> list[str]:
    """Check shared state and return the paths that were checked."""
    paths, _, _ = check_for_activation()
    return paths


def check_for_activation(
    *, session_migration: bool = False
) -> tuple[list[str], bool, dict[str, int] | None]:
    """Return checked paths and whether the board snapshot needed migration."""
    parent = state_directory()
    root = state_root()
    checks: dict[str, Callable[[], object]] = {
        REGISTRY_STATE: lambda: _registry(parent),
        "parent-sessions/progressions": lambda: _progressions(parent),
        "dispatcher/schedule.json": Schedule(root / "dispatcher").read_optional,
        BOARD_STATE: session_migration_dry_run if session_migration else _check_board,
        f"shared-memory/{STATE_FILE}": lambda: read_state(
            root / "shared-memory" / STATE_FILE
        ),
    }
    checked = {}
    for name, verify in checks.items():
        try:
            checked[name] = verify()
        except (
            BoardError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            OverflowError,
            RecursionError,
        ) as exc:
            if session_migration and name == REGISTRY_STATE:
                raise StateIncompatible(
                    f"{name}: invalid parent-session record ({type(exc).__name__})"
                ) from None
            raise StateIncompatible(f"{name}: {exc}") from exc
    status = checked[BOARD_STATE]
    if isinstance(status, SessionMigration):
        return list(checked), status.required, status.counts
    return list(checked), status is True, None
