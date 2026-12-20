"""Count the camera views whose 2D observation agrees with a 3D point.

A view supports a point when its observation is confident, finite and inside
the image, the point lies in front of the camera, and the reprojection
residual is within the pixel limit. See ``utils/README.md``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from src.utils.geometry.triangulation import PinholeCamera


def supporting_views(
    points: NDArray[np.floating],
    cameras: Sequence[PinholeCamera],
    observed_px: NDArray[np.floating],
    confidence: NDArray[np.floating],
    image_size: tuple[int, int],
    *,
    min_confidence: float,
    max_residual_px: float,
) -> NDArray[np.bool_]:
    """Return ``(V, ...)`` support flags for ``points`` of shape ``(..., 3)``.

    ``observed_px`` is ``(V, ..., 2)`` in pixels and ``confidence`` ``(V, ...)``,
    with views in the order of ``cameras``. ``image_size`` is ``(width, height)``.
    """
    width, height = image_size
    if width < 1 or height < 1 or not max_residual_px > 0:
        raise ValueError("Image size and the residual limit must be positive")
    points = np.asarray(points, np.float64)
    observed = np.asarray(observed_px, np.float64)
    scores = np.asarray(confidence, np.float64)
    shape = points.shape[:-1]
    if points.shape[-1:] != (3,) or observed.shape != (len(cameras), *shape, 2) or scores.shape != (len(cameras), *shape):
        raise ValueError("Observations must be (V, ..., 2) and confidences (V, ...) for (..., 3) points")
    size = np.array([width, height], np.float64)
    inside = np.asarray(np.isfinite(observed).all(-1) & (observed >= 0).all(-1) & (observed < size).all(-1), np.bool_)
    support: NDArray[np.bool_] = np.zeros((len(cameras), *shape), np.bool_)
    for index, camera in enumerate(cameras):
        projected, front = camera.project(points)
        residual = np.linalg.norm(projected - np.where(np.isfinite(observed[index]), observed[index], 0.0), axis=-1)
        support[index] = (
            (scores[index] >= min_confidence) & inside[index] & np.asarray(front, np.bool_) & (residual <= max_residual_px)
        )
    return support
