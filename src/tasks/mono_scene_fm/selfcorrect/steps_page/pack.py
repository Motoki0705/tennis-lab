"""Points as whole millimetres in few bytes. ``static/scene.js`` has the way back.

The values change little from frame to frame, and from step to step. So the first step
holds differences over time, and every later one those to the step before it.
"""

from __future__ import annotations

from base64 import b64encode

import numpy as np

from ...features.inputs import Row


def varints(values: np.ndarray) -> bytes:
    """Zigzag LEB128: a number between -64 and 63 takes one byte."""
    signed: np.ndarray = values.astype(np.int64).ravel()
    left = ((signed << 1) ^ (signed >> 63)).astype(np.uint64)
    size: np.ndarray = np.ones(len(left), np.int64)
    rest = left >> np.uint64(7)
    while rest.any():
        size += rest > 0
        rest >>= np.uint64(7)
    first = np.cumsum(size) - size
    result: np.ndarray = np.zeros(int(size.sum()), np.uint8)
    for place in range(int(size.max(initial=0))):
        own = size > place
        more = size[own] > place + 1
        low = (left[own] >> np.uint64(7 * place)) & np.uint64(127)
        result[first[own] + place] = low.astype(np.uint8) | (more << 7).astype(np.uint8)
    return result.tobytes()


def millimetres(points: np.ndarray) -> np.ndarray:
    if not np.isfinite(points).all():
        raise ValueError("Points must be finite")
    result: np.ndarray = np.rint(points.astype(np.float64) * 1000).astype(np.int64)
    return result


def pack(points: np.ndarray) -> Row:
    """``points`` are metres [step, frame, point, xyz]."""
    if points.ndim != 4 or points.shape[-1] != 3:
        raise ValueError("Expected points of steps and frames")
    whole = millimetres(points)
    first = np.diff(whole[0], axis=0, prepend=0)
    later = np.diff(whole, axis=0)
    data = varints(np.concatenate((first[None], later)))
    return dict(shape=list(points.shape), mm=b64encode(data).decode())
