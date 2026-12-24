"""Independent SHA-256 computation with file identity and length checks."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path
from typing import Protocol, cast

_CHUNK_SIZE = 1024 * 1024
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
    """Let ``dual_sha256`` read each unchanged file only once in this context.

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
    known = _KNOWN_DIGESTS.get()
    if known is None:
        return _read_and_hash(path)[0]
    with suppress(OSError):  # Reading the file reports the error with its details.
        digest = known.get(tuple(_stat_identity(path.stat()).values()))
        if digest is not None:
            return digest
    digest, identity = _read_and_hash(path)
    if time.time_ns() - identity["ctime_ns"] > _TIMESTAMP_TICK_NS:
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
