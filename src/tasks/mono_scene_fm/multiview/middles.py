"""Where a player is, without a left and a right, and which view lies off the others.

The middle of the hips and the middle of the shoulders do not depend on the names of the
joints. They stay known at times at which ``handedness`` cannot tell the sides apart, and
two views are enough for them. The centre between both must agree between the views. A
view that lies far off shows another person or a broken skeleton, or its camera moved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.utils.geometry.triangulation import PinholeCamera

from .handedness import TORSO, triangulate


@dataclass(frozen=True)
class CentreRule:
    """In heights of the torso in each view."""

    off: float = 0.3  # with every view: one of them is astray
    fit: float = 0.15  # without it, or with two views only: the rest agrees


CENTRE = CentreRule()


@dataclass(frozen=True)
class Middles:
    """``used`` [view,time] gave the points. ``astray`` [view,time] lies off the others.

    Where the views disagree and no single one can be blamed, all are astray.
    """

    hip: NDArray[np.float64]  # [time,3] metres, 0 when invalid
    shoulder: NDArray[np.float64]
    valid: NDArray[np.bool_]
    used: NDArray[np.bool_]
    astray: NDArray[np.bool_]
    off: NDArray[np.float64]  # [view,time] torso heights of the used views


def middles(
    cameras: tuple[PinholeCamera, ...],
    uv: NDArray[np.floating],
    score: NDArray[np.floating],
    *,
    min_score: float,
    rule: CentreRule = CENTRE,
) -> Middles:
    """``uv`` [view,time,17,2] and ``score`` [view,time,17] of one player on one clock."""
    torso = np.asarray(uv, np.float64)[:, :, TORSO]
    shoulder, hip = torso[:, :, :2].mean(2), torso[:, :, 2:].mean(2)
    height = np.maximum(np.linalg.norm(shoulder - hip, axis=-1), 1e-9)
    centre = ((shoulder + hip) / 2)[:, :, None]
    present = np.all(score[:, :, TORSO] >= min_score, axis=-1)

    def disagreement(use: NDArray[np.bool_]) -> NDArray[np.float64]:
        point = triangulate(cameras, centre, use)[:, 0]
        result: NDArray[np.float64] = np.zeros(use.shape)
        for v, camera in enumerate(cameras):
            error = np.linalg.norm(camera.project(point)[0] - centre[v, :, 0], axis=-1)
            result[v] = np.where(use[v] & (use.sum(0) >= 2), error / height[v], 0)
        return result

    count = present.sum(0)
    worst = disagreement(present).max(0)
    doubt = (count >= 3) & (worst > rule.off)
    used = present & ((count >= 3) | (worst <= rule.fit))
    fits = np.stack(
        [
            present[v] & (disagreement(present & ~only[:, None]).max(0) <= rule.fit)
            for v, only in enumerate(np.eye(len(cameras), dtype=bool))
        ]
    )
    # The one view without which the others agree. Two such views leave it open.
    blamed = fits & (fits.sum(0) == 1)
    astray = present & doubt & (blamed | ~blamed.any(0))
    used &= ~astray
    valid = used.sum(0) >= 2
    used &= valid
    points = triangulate(cameras, np.stack((hip, shoulder), 2), used)
    points = np.where(valid[:, None, None], points, 0)
    return Middles(points[:, 0], points[:, 1], valid, used, astray, disagreement(used))
