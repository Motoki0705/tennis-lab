"""NumPy body-segment angles with explicit degenerate-geometry results.

Positions are in metres in a Z-up frame. Degenerate segments give NaN, which
callers must treat as missing, never as an angle. The torch skeleton features in
``skeleton.py`` serve differentiable training losses; these functions serve
measurements of observed poses. See ``utils/README.md``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _points(value: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim < 1 or array.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (..., 3)")
    return array


def inclination_from_vertical_deg(
    lower: ArrayLike, upper: ArrayLike, *, min_length_m: float,
) -> NDArray[np.float64]:
    """Angle between ``upper - lower`` and +Z in degrees, in [0, 180].

    Segments shorter than ``min_length_m`` give NaN.
    """
    if not min_length_m > 0:
        raise ValueError("The minimum segment length must be positive")
    start, end = _points(lower, "lower"), _points(upper, "upper")
    axis = end - start
    horizontal = np.linalg.norm(axis[..., :2], axis=-1)
    angle = np.degrees(np.arctan2(horizontal, axis[..., 2]))
    return np.where(np.linalg.norm(axis, axis=-1) >= min_length_m, angle, np.nan)


def joint_flexion_deg(
    proximal: ArrayLike, joint: ArrayLike, distal: ArrayLike, *, min_bone_m: float,
) -> NDArray[np.float64]:
    """``180 - angle(proximal, joint, distal)`` in degrees: 0 for a straight limb.

    The value is NaN when either bone is shorter than ``min_bone_m``.
    """
    if not min_bone_m > 0:
        raise ValueError("The minimum bone length must be positive")
    first = _points(proximal, "proximal") - _points(joint, "joint")
    second = _points(distal, "distal") - _points(joint, "joint")
    lengths = np.linalg.norm(first, axis=-1), np.linalg.norm(second, axis=-1)
    product = lengths[0] * lengths[1]
    cosine = np.divide(
        (first * second).sum(-1), product, out=np.zeros_like(product), where=product > 0,
    )
    flexion = 180.0 - np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return np.where((lengths[0] >= min_bone_m) & (lengths[1] >= min_bone_m), flexion, np.nan)
