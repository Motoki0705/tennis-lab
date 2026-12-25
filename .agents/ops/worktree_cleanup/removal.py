"""Empty an opened directory without leaving its mount or following a link."""

from __future__ import annotations

import os
import stat
from collections.abc import Collection
from contextlib import suppress
from dataclasses import dataclass

from storage_tier.filesystem import StorageError, fd_mount_id

from .storage import CleanupError

DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
Identity = tuple[int, int]


@dataclass
class _Level:
    name: str
    identity: Identity
    directories: list[tuple[str, Identity]]


def _identity(info: os.stat_result) -> Identity:
    return info.st_dev, info.st_ino


def grant_owner_access(fd: int) -> None:
    """Let this user list and empty one opened directory of its own.

    tl-runtime freezes generation copies as 0o555 trees. The descriptor's magic
    link names the opened inode, so a renamed entry cannot redirect the change.
    Unlike fchmod it accepts O_PATH, the only way to open a 0o000 directory.
    """
    info = os.fstat(fd)
    mode = stat.S_IMODE(info.st_mode)
    if info.st_uid == os.geteuid() and mode & stat.S_IRWXU != stat.S_IRWXU:
        os.chmod(f"/proc/self/fd/{fd}", mode | stat.S_IRWXU)


def _verify(fd: int, name: str, identity: Identity, mount: int) -> None:
    if _identity(os.fstat(fd)) != identity:
        raise CleanupError(f"{name!r} was replaced during removal")
    if fd_mount_id(fd) != mount:
        raise CleanupError(f"{name!r} is a mount point; unmount it first")


def _open_child(parent: int, name: str, identity: Identity, mount: int) -> int | None:
    """Pin and verify the directory before its mode changes or its entries go."""
    try:
        pinned = os.open(
            name, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent
        )
    except FileNotFoundError:
        return None
    try:
        _verify(pinned, name, identity, mount)
        grant_owner_access(pinned)
        return os.open(".", DIRECTORY, dir_fd=pinned)
    except OSError as exc:  # Its own path is "." or a descriptor number.
        raise CleanupError(f"cannot open {name!r}: {exc}") from exc
    finally:
        os.close(pinned)


def _open_parent(child: int, level: _Level, mount: int) -> int:
    parent = os.open("..", DIRECTORY, dir_fd=child)
    try:
        _verify(parent, level.name, level.identity, mount)
    except BaseException:
        os.close(parent)
        raise
    return parent


def _unlink_files(fd: int, keep: Collection[str] = ()) -> list[tuple[str, Identity]]:
    """Unlink all but directories, which are returned; links go, not targets."""
    with os.scandir(fd) as entries:
        found = [entry for entry in entries if entry.name not in keep]
    directories = []
    for entry in found:
        with suppress(FileNotFoundError):
            if entry.is_dir(follow_symlinks=False):
                info = entry.stat(follow_symlinks=False)
                directories.append((entry.name, _identity(info)))
            else:
                os.unlink(entry.name, dir_fd=fd)
    return directories


def empty_directory(root: int, *, keep: Collection[str] = ()) -> None:
    """Remove everything below an opened directory except ``keep`` in its top level.

    Walks with a loop and one open directory, returning through a verified "..",
    so depth exhausts neither the Python stack nor the descriptor limit. Stops at
    the first refusal; the remaining entries are left for a later call.
    """
    levels: list[_Level] = []
    current = os.dup(root)
    try:
        mount = fd_mount_id(current)
        levels.append(_Level(".", _identity(os.fstat(current)), []))
        levels[-1].directories = _unlink_files(current, keep)
        while True:
            if levels[-1].directories:
                name, identity = levels[-1].directories.pop()
                child = _open_child(current, name, identity, mount)
                if child is None:
                    continue
                os.close(current)
                current = child
                levels.append(_Level(name, identity, []))
                levels[-1].directories = _unlink_files(current)
            elif len(levels) > 1:
                emptied = levels.pop()
                parent = _open_parent(current, levels[-1], mount)
                os.close(current)
                current = parent
                with suppress(FileNotFoundError):
                    os.rmdir(emptied.name, dir_fd=current)
            else:
                return
    except (OSError, StorageError, CleanupError) as exc:
        location = "/".join(level.name for level in levels)
        raise CleanupError(f"cannot empty {location!r}: {exc}") from exc
    finally:
        os.close(current)
