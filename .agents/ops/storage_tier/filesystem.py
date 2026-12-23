"""No-atime snapshots, verified copies and Linux atomic publication."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import stat
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ATOMIC_TEMPORARY = re.compile(r"\..+\.[0-9a-f]{32}\.tmp")


class StorageError(RuntimeError):
    """The operation cannot establish its safety conditions."""


def read_bytes(path: Path) -> bytes:
    """Never fall back to an ordinary read if O_NOATIME is unavailable."""
    fd = os.open(path, os.O_RDONLY | os.O_NOATIME | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        return stream.read()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(read_bytes(path))
    if not isinstance(value, dict):
        raise StorageError(f"expected a JSON object: {path}")
    return value


def names(path: Path) -> list[str]:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOATIME | os.O_NOFOLLOW)
    try:
        with os.scandir(fd) as entries:
            return sorted(entry.name for entry in entries)
    finally:
        os.close(fd)


def json_records(path: Path) -> list[str]:
    """Committed records only; retain interrupted atomic-write temporaries."""
    result = []
    for name in names(path) if path.exists() else []:
        if ATOMIC_TEMPORARY.fullmatch(name):
            if not stat.S_ISREG((path / name).lstat().st_mode):
                raise StorageError(f"invalid atomic-write temporary: {path / name}")
            continue
        if name.startswith(".") or not name.endswith(".json"):
            raise StorageError(f"unexpected transaction record: {path / name}")
        result.append(name)
    return result


def fd_mount_id(fd: int) -> int:
    """Device IDs alone cannot distinguish a bind mount of the same filesystem."""
    for line in read_bytes(Path(f"/proc/self/fdinfo/{fd}")).decode().splitlines():
        if line.startswith("mnt_id:"):
            return int(line.split()[1])
    raise StorageError("kernel did not provide a mount ID for the opened directory")


def tree_size(path: Path) -> dict[str, Any]:
    """du-like allocation, deduplicated per top level, without reading payloads."""
    result = {
        "logical_bytes": 0,
        "allocated_bytes": 0,
        "files": 0,
        "directories": 0,
        "symlinks": 0,
    }
    seen: set[tuple[int, int]] = set()
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOATIME | os.O_NOFOLLOW
    root_info = path.lstat()

    def account(info: os.stat_result) -> None:
        kind = (
            "directories"
            if stat.S_ISDIR(info.st_mode)
            else "symlinks"
            if stat.S_ISLNK(info.st_mode)
            else "files"
        )
        result[kind] += 1
        key = (info.st_dev, info.st_ino)
        if key not in seen:
            seen.add(key)
            result["allocated_bytes"] += info.st_blocks * 512
            if stat.S_ISREG(info.st_mode):
                result["logical_bytes"] += info.st_size

    def walk(fd: int, mount_id: int) -> None:
        with os.scandir(fd) as entries:
            children = sorted(entry.name for entry in entries)
        for name in children:
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if info.st_dev != root_info.st_dev:
                raise StorageError("nested filesystem in unmanaged size inventory")
            account(info)
            if stat.S_ISDIR(info.st_mode):
                child = os.open(name, flags, dir_fd=fd)
                try:
                    actual = os.fstat(child)
                    if (actual.st_dev, actual.st_ino) != (info.st_dev, info.st_ino):
                        raise StorageError("directory changed during size inventory")
                    if fd_mount_id(child) != mount_id:
                        raise StorageError("nested mount in unmanaged size inventory")
                    walk(child, mount_id)
                finally:
                    os.close(child)

    account(root_info)
    if stat.S_ISDIR(root_info.st_mode):
        root = os.open(path, flags)
        try:
            actual = os.fstat(root)
            if (actual.st_dev, actual.st_ino) != (root_info.st_dev, root_info.st_ino):
                raise StorageError("root changed during size inventory")
            walk(root, fd_mount_id(root))
        finally:
            os.close(root)
    return {
        **result,
        "method": "metadata-only; no-follow; hardlinks deduplicated per top level",
    }


def remove_tree(
    path: Path,
    expected: Snapshot,
    *,
    retained: Path,
    retained_identity: tuple[int, int],
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Remove a verified plan through an isolated, recoverable entry namespace."""
    from .removal import remove_verified_tree

    remove_verified_tree(
        path,
        expected,
        retained=retained,
        retained_identity=retained_identity,
        progress=progress,
    )


def sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOATIME | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path: Path, value: dict[str, Any]) -> None:
    if path.exists() or path.is_symlink():
        if not stat.S_ISREG(path.lstat().st_mode):
            raise StorageError(f"invalid committed JSON record: {path}")
        read_json(path)  # Preserve corrupt committed evidence for manual inspection.
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, ensure_ascii=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_dir(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def write_bytes_atomic(path: Path, value: bytes) -> None:
    """Commit control bytes only after their complete temporary is durable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_dir(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def append_json(path: Path, value: dict[str, Any]) -> None:
    if path.exists() or path.is_symlink():
        if not stat.S_ISREG(path.lstat().st_mode):
            raise StorageError(f"invalid journal: {path}")
        check = os.open(path, os.O_RDONLY | os.O_NOATIME | os.O_NOFOLLOW)
        try:
            size = os.fstat(check).st_size
            if size and os.pread(check, 1, size - 1) != b"\n":
                raise StorageError(
                    f"journal has an incomplete tail; run recover: {path}"
                )
        finally:
            os.close(check)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True, ensure_ascii=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    sync_dir(path.parent)


def rename(source: Path, target: Path, *, exchange: bool = False) -> None:
    """RENAME_NOREPLACE or RENAME_EXCHANGE; never overwrite a successor."""
    libc = ctypes.CDLL(None, use_errno=True)
    call = libc.renameat2
    call.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    call.restype = ctypes.c_int
    if call(-100, os.fsencode(source), -100, os.fsencode(target), 2 if exchange else 1):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(target))
    sync_dir(source.parent)
    if target.parent != source.parent:
        sync_dir(target.parent)


def rename_at(source_fd: int, source: str, target_fd: int, target: str) -> None:
    """Atomically claim/restore a name between pinned directories, no overwrite."""
    libc = ctypes.CDLL(None, use_errno=True)
    call = libc.renameat2
    call.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    call.restype = ctypes.c_int
    if call(source_fd, os.fsencode(source), target_fd, os.fsencode(target), 1):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), target)
    os.fsync(source_fd)
    if target_fd != source_fd:
        os.fsync(target_fd)


@contextmanager
def real_directory_handle(path: Path, base: Path) -> Iterator[tuple[int, int]]:
    """Pin the final directory after checking each ancestor without symlinks."""
    relative = path.relative_to(base)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOATIME | os.O_NOFOLLOW
    info = base.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise StorageError(
            f"real directory required (migration may be pending): {base}"
        )
    fd = os.open(base, flags)
    try:
        if (os.fstat(fd).st_dev, os.fstat(fd).st_ino) != (info.st_dev, info.st_ino):
            raise StorageError(f"directory identity changed: {base}")
        mount_id = fd_mount_id(fd)
        device = os.fstat(fd).st_dev
        current = base
        for part in relative.parts:
            current /= part
            info = os.stat(part, dir_fd=fd, follow_symlinks=False)
            if not stat.S_ISDIR(info.st_mode):
                raise StorageError(
                    f"real directory required (migration may be pending): {current}"
                )
            child = os.open(part, flags, dir_fd=fd)
            try:
                actual = os.fstat(child)
                if (actual.st_dev, actual.st_ino) != (info.st_dev, info.st_ino):
                    raise StorageError(f"directory identity changed: {current}")
                if actual.st_dev != device or fd_mount_id(child) != mount_id:
                    raise StorageError(
                        f"unexpected nested mount in managed path: {current}"
                    )
            except BaseException:
                os.close(child)
                raise
            os.close(fd)
            fd = child
        yield fd, mount_id
    finally:
        os.close(fd)


def real_directory(path: Path, base: Path) -> int:
    """Reject symlinks and same-device bind mounts along the entire path."""
    with real_directory_handle(path, base) as (_, mount_id):
        return mount_id


def checkpoint_directory_inodes(base: Path) -> set[tuple[int, int]]:
    """Inspect directory identities only; never follow checkpoint symlinks."""
    checkpoint = base / "ckpt"
    if not os.path.lexists(checkpoint):
        return set()
    mount_id = real_directory(checkpoint, base)
    result: set[tuple[int, int]] = set()
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOATIME | os.O_NOFOLLOW
    root = os.open(checkpoint, flags)

    def walk(fd: int) -> None:
        info = os.fstat(fd)
        result.add((info.st_dev, info.st_ino))
        with os.scandir(fd) as entries:
            children = sorted(entry.name for entry in entries)
        for name in children:
            before = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if not stat.S_ISDIR(before.st_mode):
                continue
            child = os.open(name, flags, dir_fd=fd)
            try:
                after = os.fstat(child)
                if (after.st_dev, after.st_ino) != (
                    before.st_dev,
                    before.st_ino,
                ) or fd_mount_id(child) != mount_id:
                    raise StorageError("checkpoint directory identity/mount changed")
                walk(child)
            finally:
                os.close(child)
        if identity(stamp(info)) != identity(stamp(os.fstat(fd))):
            raise StorageError("checkpoint directory changed during identity inventory")

    try:
        if fd_mount_id(root) != mount_id:
            raise StorageError("checkpoint mount changed during identity inventory")
        original = os.fstat(root)
        walk(root)
        current = checkpoint.lstat()
        if (original.st_dev, original.st_ino) != (current.st_dev, current.st_ino):
            raise StorageError("checkpoint root changed during identity inventory")
    finally:
        os.close(root)
    return result


def stamp(info: os.stat_result) -> dict[str, Any]:
    kind = (
        "file"
        if stat.S_ISREG(info.st_mode)
        else "dir"
        if stat.S_ISDIR(info.st_mode)
        else "link"
        if stat.S_ISLNK(info.st_mode)
        else "unsupported"
    )
    return {
        "kind": kind,
        "size": info.st_size,
        "mtime_ns": info.st_mtime_ns,
        "ctime_ns": info.st_ctime_ns,
        "atime_ns": info.st_atime_ns,
        "dev": info.st_dev,
        "ino": info.st_ino,
        "nlink": info.st_nlink,
        "blocks": info.st_blocks,
        "mode": stat.S_IMODE(info.st_mode),
    }


def identity_keys(entry: dict[str, Any]) -> tuple[str, ...]:
    # Directory atime/size/link count are not content. Directory mtime/ctime
    # still detect additions, removals and replacements during a snapshot.
    keys: tuple[str, ...] = ("kind", "dev", "ino", "mtime_ns", "ctime_ns", "mode")
    if entry["kind"] != "dir":
        keys += ("size", "nlink", "link")
    return keys


def identity(entry: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(entry.get(key) for key in identity_keys(entry))


def changed_keys(entry: dict[str, Any], current: dict[str, Any]) -> list[str]:
    return [key for key in identity_keys(entry) if entry.get(key) != current.get(key)]


def first_few(items: list[str], *, limit: int = 3) -> str:
    rest = [f"and {len(items) - limit} more"] if len(items) > limit else []
    return "; ".join(items[:limit] + rest)


@dataclass
class Snapshot:
    entries: dict[str, dict[str, Any]]
    mount_id: int | None = None  # Runtime identity; never persisted across boots.

    @property
    def bytes(self) -> int:
        return sum(e["size"] for e in self.entries.values() if e["kind"] == "file")

    @property
    def last_access_ns(self) -> int | None:
        times = [e["atime_ns"] for e in self.entries.values() if e["kind"] == "file"]
        return max(times) if times else None

    @property
    def inodes(self) -> set[tuple[int, int]]:
        return {(e["dev"], e["ino"]) for e in self.entries.values()}

    def by_inode(self) -> list[list[str]]:
        """Group file names that share an inode."""
        groups: dict[tuple[int, int], list[str]] = {}
        for name, e in self.entries.items():
            if e["kind"] == "file":
                groups.setdefault((e["dev"], e["ino"]), []).append(name)
        return list(groups.values())

    def shared_files(self) -> list[str]:
        """Name files that also have a hardlink outside this tree."""
        return sorted(
            name
            for group in self.by_inode()
            if self.entries[group[0]]["nlink"] > len(group)
            for name in group
        )

    def allocation(self) -> dict[str, int]:
        groups = [[self.entries[name] for name in group] for group in self.by_inode()]
        external = [es[0] for es in groups if es[0]["nlink"] > len(es)]
        return {
            "logical_bytes": self.bytes,
            "unique_allocated_bytes": sum(es[0]["blocks"] * 512 for es in groups),
            "estimated_reclaim_bytes": sum(
                es[0]["blocks"] * 512 for es in groups if es[0]["nlink"] == len(es)
            ),
            "external_hardlink_inodes": len(external),
            "external_hardlink_bytes": sum(e["size"] for e in external),
        }

    def same_metadata(self, other: Snapshot, *, moved: bool = False) -> bool:
        if (
            self.mount_id is not None
            and other.mount_id is not None
            and self.mount_id != other.mount_id
        ):
            return False
        if self.entries.keys() != other.entries.keys():
            return False
        for name, entry in self.entries.items():
            other_entry = other.entries[name]
            if moved and name == ".":
                keys = ("dev", "ino", "mode", "mtime_ns")
                if tuple(entry[k] for k in keys) != tuple(other_entry[k] for k in keys):
                    return False
            elif identity(entry) != identity(other_entry):
                return False
        return True

    def differences(self, current: Snapshot) -> str:
        """Name the entries and properties that differ, for an operator."""
        found = []
        for name in sorted(self.entries.keys() | current.entries.keys()):
            if name not in current.entries:
                found.append(f"{name}: missing")
            elif name not in self.entries:
                found.append(f"{name}: added")
            elif keys := changed_keys(self.entries[name], current.entries[name]):
                found.append(f"{name}: {'/'.join(keys)}")
        return first_few(found)

    def different_contents(self, current: Snapshot) -> str:
        """Name the entries whose bytes, type, link target or mode differ."""
        before, after = self.content(), current.content()
        return first_few(
            sorted(
                name
                for name in before.keys() | after.keys()
                if before.get(name) != after.get(name)
            )
        )

    def relinked(self, current: Snapshot) -> dict[str, tuple[int, int]]:
        """Return old and new link counts of files whose inode status alone changed.

        A hardlink made or removed outside the unit changes a file's link count and
        ctime, not its bytes. One that has come and gone leaves only the ctime. Any
        other difference gives an empty result. This is no proof of contents: callers
        must compare hashes.
        """
        if self.entries.keys() != current.entries.keys():
            return {}
        counts: dict[str, tuple[int, int]] = {}
        for name, entry in self.entries.items():
            changed = set(changed_keys(entry, current.entries[name]))
            if not changed:
                continue
            if entry["kind"] != "file" or changed - {"nlink", "ctime_ns"}:
                return {}
            counts[name] = (entry["nlink"], current.entries[name]["nlink"])
        return counts

    def content(self) -> dict[str, tuple[Any, ...]]:
        return {
            name: (
                e["kind"],
                e.get("sha256"),
                e.get("link"),
                e["size"] if e["kind"] == "file" else None,
                e["mode"],
            )
            for name, e in self.entries.items()
        }


def snapshot(
    path: Path, *, hashes: bool = False, root_files_only: bool = False
) -> Snapshot:
    """Walk pinned directory FDs, rejecting mounts, special files and symlinks."""
    entries: dict[str, dict[str, Any]] = {}
    inode_hashes: dict[tuple[int, int], tuple[tuple[Any, ...], str]] = {}
    root = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOATIME | os.O_NOFOLLOW)
    device = os.fstat(root).st_dev
    mount_id = fd_mount_id(root)

    def visit(fd: int, relative: str) -> None:
        before = stamp(os.fstat(fd))
        entries[relative or "."] = before
        with os.scandir(fd) as iterator:
            children = sorted(entry.name for entry in iterator)
        for name in children:
            label = f"{relative}/{name}" if relative else name
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            entry = stamp(info)
            if info.st_dev != device:
                raise StorageError(f"nested mount in unit: {path / label}")
            if entry["kind"] == "dir":
                if root_files_only:
                    continue
                child = os.open(
                    name,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOATIME | os.O_NOFOLLOW,
                    dir_fd=fd,
                )
                try:
                    if (os.fstat(child).st_dev, os.fstat(child).st_ino) != (
                        info.st_dev,
                        info.st_ino,
                    ):
                        raise StorageError(
                            f"directory changed while opening: {path / label}"
                        )
                    if fd_mount_id(child) != mount_id:
                        raise StorageError(f"nested mount in unit: {path / label}")
                    visit(child, label)
                finally:
                    os.close(child)
                continue
            if entry["kind"] == "link":
                raise StorageError(
                    "symlinks inside units are unsupported: readlink cannot preserve "
                    f"symlink atime on D: {path / label}; replace it with a regular file "
                    "or hardlink, or remove it if it is no longer needed"
                )
            elif entry["kind"] == "file" and hashes:
                key = (info.st_dev, info.st_ino)
                cached = inode_hashes.get(key)
                if cached is not None and cached[0] == identity(entry):
                    entry["sha256"] = cached[1]
                else:
                    child = os.open(
                        name, os.O_RDONLY | os.O_NOATIME | os.O_NOFOLLOW, dir_fd=fd
                    )
                    with os.fdopen(child, "rb") as stream:
                        if identity(stamp(os.fstat(stream.fileno()))) != identity(
                            entry
                        ):
                            raise StorageError(
                                f"file changed while opening: {path / label}"
                            )
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                        if identity(stamp(os.fstat(stream.fileno()))) != identity(
                            entry
                        ):
                            raise StorageError(
                                f"file changed while hashing: {path / label}"
                            )
                    entry["sha256"] = digest
                    inode_hashes[key] = (identity(entry), digest)
            elif entry["kind"] != "file":
                raise StorageError(f"unsupported entry: {path / label}")
            entries[label] = entry
            after_entry = stamp(os.stat(name, dir_fd=fd, follow_symlinks=False))
            if identity(after_entry) != identity(entry):
                raise StorageError(f"entry changed during snapshot: {path / label}")
        if identity(before) != identity(stamp(os.fstat(fd))):
            raise StorageError(f"directory changed during snapshot: {path / relative}")

    try:
        visit(root, "")
    finally:
        os.close(root)
    result = Snapshot(entries, mount_id=mount_id)
    if root_files_only:
        # Child-unit publication may change the container's timestamps. Its
        # identity/mode still matter, but only direct regular files are payload.
        result.entries["."] = {**entries["."], "mtime_ns": 0, "ctime_ns": 0}
    if hashes:
        after = snapshot(path, root_files_only=root_files_only)
        if not result.same_metadata(after):
            raise StorageError(f"unit changed during hashing: {path}")
    return result


def copy_tree(
    source: Path, target: Path, expected: Snapshot, *, now_ns: int | None = None
) -> None:
    """Copy to a new staging tree, preserving hardlinks only inside this unit."""
    target.mkdir(mode=0o700)
    links: dict[tuple[int, int], Path] = {}
    for name, entry in expected.entries.items():
        if name == ".":
            continue
        destination = target / name
        if entry["kind"] == "dir":
            destination.mkdir(mode=0o700)
        else:
            key = (entry["dev"], entry["ino"])
            if key in links:
                os.link(links[key], destination)
            else:
                fd = os.open(source / name, os.O_RDONLY | os.O_NOATIME | os.O_NOFOLLOW)
                with (
                    os.fdopen(fd, "rb") as incoming,
                    destination.open("xb") as outgoing,
                ):
                    if identity(stamp(os.fstat(incoming.fileno()))) != identity(entry):
                        raise StorageError(
                            f"source changed before copying: {source / name}"
                        )
                    while block := incoming.read(8 * 1024 * 1024):
                        outgoing.write(block)
                    outgoing.flush()
                    os.fsync(outgoing.fileno())
                os.chmod(destination, entry["mode"])
                os.utime(
                    destination,
                    ns=(
                        now_ns if now_ns is not None else entry["atime_ns"],
                        entry["mtime_ns"],
                    ),
                )
                links[key] = destination
    for name, entry in reversed(list(expected.entries.items())):
        if entry["kind"] == "dir":
            directory = target if name == "." else target / name
            os.chmod(directory, entry["mode"])
            os.utime(
                directory,
                ns=(
                    now_ns if now_ns is not None else entry["atime_ns"],
                    entry["mtime_ns"],
                ),
            )
            sync_dir(directory)
