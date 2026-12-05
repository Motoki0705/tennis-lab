"""Release unused native heap pages after a sequence replay."""

from __future__ import annotations

import ctypes


def release_unused_heap() -> bool:
    """Ask glibc to release free heap pages and report whether it did."""
    try:
        malloc_trim = ctypes.CDLL(None).malloc_trim
    except AttributeError as error:
        raise RuntimeError(
            "Sequence replay memory release requires glibc malloc_trim"
        ) from error

    malloc_trim.argtypes = (ctypes.c_size_t,)
    malloc_trim.restype = ctypes.c_int
    return bool(malloc_trim(0))
