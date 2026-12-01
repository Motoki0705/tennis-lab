"""Check the shared operational state through the candidate's readers."""

from __future__ import annotations

import fcntl
import os
import shutil
import stat
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

from board.errors import BoardError, SchemaMigrationRequired
from board.storage import Store as BoardStore
from board.storage import directory as board_directory
from dispatcher.schedule import Schedule
from dispatcher.supervisor import managed
from lib.ops_review.progression import read_controller_state
from lib.state_files import open_state_directory, read_state_lock, state_root
from parent.state import Store, state_directory
from shared_memory.autodream_state import STATE_FILE, read_state


class StateIncompatible(ValueError):
    pass


class RegistryLockBusy(RuntimeError):
    pass


REGISTRY_LOCK_WAIT_SECONDS = 30.0
REGISTRY_LOCK_RETRY_SECONDS = 0.05
BOARD_STATE = "board/board.sqlite3"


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


def _registry(directory: Path) -> None:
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


def _board(directory: Path) -> bool:
    db = BoardStore(directory).path
    if _signature(db) is None:
        return False
    wal = db.with_name(db.name + "-wal")
    # SQLite can write WAL sidecars even with mode=ro. Open a private copy of
    # a stable DB/WAL pair for both migration and reading.
    with TemporaryDirectory(prefix="tl-board-verify-") as temporary:
        copy = BoardStore(Path(temporary))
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
            if before[0] is not None and before == [
                _signature(path) for path in (db, wal)
            ]:
                if not _requires_migration(copy):
                    return False
                _migrate_board(copy)
                with copy.read():
                    return True
    raise ValueError("board database changed while checking its schema")


def _check_board() -> bool:
    try:
        return _board(board_directory(os.environ))
    except OSError as exc:
        raise BoardError(f"database snapshot failed ({type(exc).__name__})") from None


def migrate_board() -> None:
    """Migrate the live board as part of activation, after verification."""
    try:
        store = BoardStore(board_directory(os.environ))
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


def check() -> list[str]:
    """Check shared state and return the paths that were checked."""
    paths, _ = check_for_activation()
    return paths


def check_for_activation() -> tuple[list[str], bool]:
    """Return checked paths and whether the board snapshot needed migration."""
    parent = state_directory()
    root = state_root()
    checks: dict[str, Callable[[], object]] = {
        "parent-sessions/registry.json": lambda: _registry(parent),
        "parent-sessions/progressions": lambda: _progressions(parent),
        "dispatcher/schedule.json": Schedule(root / "dispatcher").read_optional,
        BOARD_STATE: _check_board,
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
            raise StateIncompatible(f"{name}: {exc}") from exc
    return list(checked), checked[BOARD_STATE] is True
