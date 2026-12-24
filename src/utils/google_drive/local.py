"""The local side of a transfer: which files there are, and what they contain."""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Protocol

from .connection import DriveError


class _Entry(Protocol):
    @property
    def directory(self) -> bool: ...


def local_tree(root: Path) -> dict[str, Path]:
    """Map every regular file and folder below a local folder to its path."""

    def refuse(error: OSError) -> None:
        if not isinstance(error, FileNotFoundError):
            raise error

    paths: dict[str, Path] = {}
    for current, folders, files in os.walk(root, onerror=refuse):
        for name in (*folders, *files):
            path = Path(current) / name
            if path.is_symlink():
                raise DriveError(f"Symbolic links cannot be transferred: {path}")
            if path.is_file() or path.is_dir():
                paths[path.relative_to(root).as_posix()] = path
            elif path.exists():
                raise DriveError(f"Only files and folders can be transferred: {path}")
    return paths


def refuse_other_kinds(paths: Mapping[str, Path], files: Mapping[str, _Entry]) -> None:
    """Stop before a file would replace a folder; Drive would even keep both."""
    names = sorted(
        name
        for name in paths.keys() & files.keys()
        if paths[name].is_dir() != files[name].directory
    )
    if names:
        more = f" (+{len(names) - 10} more)" if len(names) > 10 else ""
        raise DriveError(
            "Nothing was changed. A file on one side is a folder on the other: "
            f"{', '.join(names[:10])}{more}. Rename one of them, or choose another "
            "destination."
        )


class LocalHashes:
    """Digests of local files; a file that has not changed is read only once."""

    def __init__(
        self,
        *,
        also: Iterable[str] = (),
        count: Callable[[Path, int], None] | None = None,
    ) -> None:
        self._algorithms = {"md5", *also}
        self._count = count
        self._known: dict[Path, tuple[tuple[int, int, int], dict[str, str]]] = {}

    def __call__(self, path: Path, algorithm: str = "md5") -> str:
        with path.open("rb") as stream:
            status = os.fstat(stream.fileno())
            state = status.st_ino, status.st_size, status.st_mtime_ns
            known, digests = self._known.get(path, (None, {}))
            if known == state:
                return digests[algorithm]
            hashers = {name: hashlib.new(name) for name in self._algorithms}
            while block := stream.read(1024 * 1024):
                for hasher in hashers.values():
                    hasher.update(block)
                if self._count is not None:
                    self._count(path, len(block))
        digests = {name: hasher.hexdigest() for name, hasher in hashers.items()}
        # A file written just now can change once more without getting a new time.
        if time.time() - status.st_mtime > 2:
            self._known[path] = state, digests
        return digests[algorithm]
