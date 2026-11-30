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

from board.errors import BoardError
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


def _board(directory: Path) -> None:
    db = BoardStore(directory).path
    if _signature(db) is None:
        return
    wal = db.with_name(db.name + "-wal")
    # SQLite can write WAL sidecars even with mode=ro. Open a private copy of
    # a stable DB/WAL pair so the candidate's normal reader cannot touch them.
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
                with copy.read():
                    return
    raise ValueError("board database changed while checking its schema")


def check() -> list[str]:
    parent = state_directory()
    root = state_root()
    checks: dict[str, Callable[[], object]] = {
        "parent-sessions/registry.json": lambda: _registry(parent),
        "parent-sessions/progressions": lambda: _progressions(parent),
        "dispatcher/schedule.json": Schedule(root / "dispatcher").read_optional,
        "board/board.sqlite3": lambda: _board(board_directory(os.environ)),
        f"shared-memory/{STATE_FILE}": lambda: read_state(
            root / "shared-memory" / STATE_FILE
        ),
    }
    for name, verify in checks.items():
        try:
            verify()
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
    return list(checks)
