"""Linux atomic directory rename operations used for publication."""

from __future__ import annotations

import ctypes
import errno
import os
from pathlib import Path

_AT_FDCWD = -100
RENAME_NOREPLACE = 1
RENAME_EXCHANGE = 2


class AtomicPublicationUnavailableError(OSError):
    """The host or filesystem lacks the required rename operation."""


def renameat2(source: Path, destination: Path, *, flags: int) -> None:
    """Invoke Linux renameat2 directly; never substitute a sequential fallback."""
    if flags not in {RENAME_NOREPLACE, RENAME_EXCHANGE}:
        raise ValueError(f"Unsupported renameat2 flags: {flags}.")
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise AtomicPublicationUnavailableError(
            errno.ENOSYS,
            "Linux renameat2 is unavailable; atomic publication is required.",
        )
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    result = renameat2(
        _AT_FDCWD,
        os.fsencode(source),
        _AT_FDCWD,
        os.fsencode(destination),
        flags,
    )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number in {
        errno.ENOSYS,
        errno.EXDEV,
        errno.EINVAL,
        errno.EOPNOTSUPP,
        errno.ENOTSUP,
    }:
        raise AtomicPublicationUnavailableError(
            error_number,
            "Filesystem does not support the required atomic directory rename.",
            str(source),
            str(destination),
        )
    raise OSError(error_number, os.strerror(error_number), str(source), str(destination))
