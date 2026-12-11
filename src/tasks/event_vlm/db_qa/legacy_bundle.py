"""Extract JPEG byte strings from the published DB QA v1 NumPy archives."""

from __future__ import annotations

import pickle
import pickletools
from typing import IO

import numpy as np


def read_v1_jpegs(stream: IO[bytes], frame_count: int) -> tuple[bytes, ...]:
    """Recognize the v1 object-array encoding without unpickling its contents."""
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ValueError("Expected an NPY v1 header for DB QA v1 JPEG frames")
    shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
    if shape != (frame_count,) or fortran_order or dtype != np.dtype(object):
        raise ValueError("DB QA v1 JPEG array does not match the frame contract")
    encoded = stream.read()
    frames = tuple(
        value
        for op, value, _ in pickletools.genops(encoded)
        if op.name in {"SHORT_BINBYTES", "BINBYTES"}
        and isinstance(value, bytes)
        and value.startswith(b"\xff\xd8")
        and value.endswith(b"\xff\xd9")
    )
    # Match the complete encoding of an array we construct from inert bytes.
    # Inspecting opcodes and serializing these bytes never reconstructs an object
    # from the input.
    if (
        len(frames) != frame_count
        or pickle.dumps(np.array(frames, dtype=object), protocol=4) != encoded
    ):
        raise ValueError("Unexpected DB QA v1 JPEG array encoding")
    return frames
