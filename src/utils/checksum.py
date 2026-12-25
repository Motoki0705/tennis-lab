"""Independent SHA-256 computation with file identity and length checks.

``hash_files`` also runs this file alone in other interpreters. It imports only the
standard library for that reason.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path
from typing import Protocol, cast

_CHUNK_SIZE = 1024 * 1024
# Hashing this much takes ten times as long as starting an interpreter for it.
_GROUP_BYTES = 64 * 1024**2
_PROCESSES = max(1, (os.cpu_count() or 1) // 2)
_OTHER_PROCESS = "import runpy, sys; runpy.run_path(sys.argv[1])['_answer_request']()"
# Two changes within one tick of the kernel clock carry the same timestamps, so a
# digest is only worth remembering once the last change is older than any tick.
_TIMESTAMP_TICK_NS = 50_000_000
_KNOWN_DIGESTS: ContextVar[dict[tuple[int, ...], str] | None] = ContextVar(
    "known_digests", default=None
)
# CPython 3.12 merged the SHA-2 constructors into the built-in _sha2 module.
_INDEPENDENT_PROVIDER = "_sha2" if sys.version_info >= (3, 12) else "_sha256"


class FileIntegrityError(Exception):
    """Hash computation or file stability could not be verified; never retry silently."""

    def __init__(self, reason: str, *, details: dict[str, object]) -> None:
        self.reason = reason
        self.details = details
        super().__init__(f"{reason}: {json.dumps(details, sort_keys=True)}")


class _Digest(Protocol):
    def update(self, data: bytes) -> None: ...

    def hexdigest(self) -> str: ...


class _SHA256Module(Protocol):
    def sha256(self) -> _Digest: ...


def _stat_identity(stat: os.stat_result) -> dict[str, int]:
    return {
        "dev": stat.st_dev,
        "ino": stat.st_ino,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
    }


@contextmanager
def files_read_once() -> Iterator[None]:
    """Read each unchanged file only once in this context, in either function below.

    Use it for one step that checks the same immutable files repeatedly. A file is
    read again after any change of its inode, size, modification or change time.
    Bytes that change without touching these stay unnoticed until the next step,
    which starts without any known digest.
    """
    token = _KNOWN_DIGESTS.set({})
    try:
        yield
    finally:
        _KNOWN_DIGESTS.reset(token)


def dual_sha256(path: str | Path) -> str:
    """Hash identical immutable chunks using hashlib and CPython's SHA-2 module.

    Reject provider disagreement, changed path/descriptor metadata, and an
    unexpected byte count. Symlinks and hardlinks are followed normally.
    This does not detect the same incorrect bytes supplied to both providers,
    prove general hardware correctness, or replace a trusted expected digest.
    There is no single-provider fallback or automatic retry.
    """
    path = Path(path)
    return _known_digest(path) or _remember(*_read_and_hash(path))


def hash_files(paths: Iterable[Path]) -> dict[Path, str]:
    """Return ``dual_sha256`` of every file, large sets side by side.

    CPython's module holds the GIL, so threads would only take turns. Other
    processes read everything beyond one small group.
    """
    known = {path: _known_digest(path) for path in paths}
    sizes = {
        # Reading a missing file reports the error with its details.
        path: path.stat().st_size if path.is_file() else 0
        for path, digest in known.items()
        if digest is None
    }
    groups: list[list[Path]] = []
    room = 0
    # The largest files start first. Small ones fill the groups.
    for path in sorted(sizes, key=lambda path: -sizes[path]):
        if not groups or room < sizes[path]:
            groups.append([])
            room = _GROUP_BYTES
        groups[-1].append(path)
        room -= sizes[path]
    if sum(sizes.values()) <= _GROUP_BYTES:
        results = [_read_group(group) for group in groups]
    else:
        with ThreadPoolExecutor(_PROCESSES) as threads:
            results = list(threads.map(_read_in_other_process, groups))
    read = {
        path: _remember(digest, identity)
        for group, result in zip(groups, results, strict=True)
        for path, (digest, identity) in zip(group, result, strict=True)
    }
    return {path: digest or read[path] for path, digest in known.items()}


def _read_group(paths: list[Path]) -> list[tuple[str, dict[str, int]]]:
    return [_read_and_hash(path) for path in paths]


def _read_in_other_process(paths: list[Path]) -> list[tuple[str, dict[str, int]]]:
    """Run ``_read_group`` in a new interpreter that loads only this file.

    A ``multiprocessing`` worker would import the caller's main module first,
    which can take longer than the hashing and hundreds of megabytes.
    """
    # Isolated mode keeps modules in the working directory from replacing standard ones.
    process = subprocess.run(
        [sys.executable, "-I", "-c", _OTHER_PROCESS, __file__],
        input=json.dumps([str(path) for path in paths]),
        capture_output=True,
        text=True,
        check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(f"The hashing process failed: {process.stderr[-2000:]}")
    answer = json.loads(process.stdout)
    if "failure" in answer:
        raise FileIntegrityError(answer["failure"], details=answer["details"])
    return [(digest, identity) for digest, identity in answer["files"]]


def _answer_request() -> None:
    """Read the paths of one group from the input and write their digests out."""
    answer: dict[str, object]
    try:
        answer = {"files": _read_group([Path(name) for name in json.load(sys.stdin)])}
    except FileIntegrityError as error:
        answer = {"failure": error.reason, "details": error.details}
    json.dump(answer, sys.stdout)


def _known_digest(path: Path) -> str | None:
    known = _KNOWN_DIGESTS.get()
    if known is not None:
        with suppress(OSError):  # Reading the file reports the error with its details.
            return known.get(tuple(_stat_identity(path.stat()).values()))
    return None


def _remember(digest: str, identity: dict[str, int]) -> str:
    known = _KNOWN_DIGESTS.get()
    if (
        known is not None
        and time.time_ns() - identity["ctime_ns"] > _TIMESTAMP_TICK_NS
    ):
        known[tuple(identity.values())] = digest
    return digest


def _read_and_hash(path: Path) -> tuple[str, dict[str, int]]:
    details: dict[str, object] = {
        "path": str(path),
        "hashlib_sha256": None,
        "cpython_sha256": None,
        "bytes_read": 0,
        "path_before": None,
        "descriptor_before": None,
        "descriptor_after": None,
        "path_after": None,
    }
    try:
        independent = cast(
            _SHA256Module, importlib.import_module(_INDEPENDENT_PROVIDER)
        ).sha256()
    except (ImportError, AttributeError) as error:
        raise FileIntegrityError(
            f"CPython {_INDEPENDENT_PROVIDER} provider is required", details=details
        ) from error
    primary = hashlib.sha256()
    length = 0
    try:
        before = _stat_identity(path.stat())
        details["path_before"] = before
        with path.open("rb") as handle:
            descriptor_before = _stat_identity(os.fstat(handle.fileno()))
            details["descriptor_before"] = descriptor_before
            for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
                primary.update(chunk)
                independent.update(chunk)
                length += len(chunk)
                details["bytes_read"] = length
            digest = primary.hexdigest()
            details["hashlib_sha256"] = digest
            details["cpython_sha256"] = independent.hexdigest()
            descriptor_after = _stat_identity(os.fstat(handle.fileno()))
            details["descriptor_after"] = descriptor_after
            after = _stat_identity(path.stat())
            details["path_after"] = after
    except OSError as error:
        raise FileIntegrityError(
            f"File could not be verified ({error})", details=details
        ) from error
    if not before == descriptor_before == descriptor_after == after:
        raise FileIntegrityError("File identity or metadata changed", details=details)
    if length != before["size"]:
        raise FileIntegrityError(
            "File byte count differs from stat size", details=details
        )
    if digest != details["cpython_sha256"]:
        raise FileIntegrityError("SHA-256 providers disagree", details=details)
    return digest, before
