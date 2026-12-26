"""Ball positions with explicit gaps, at the frame times of every camera."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.utils.geometry.triangulation import (
    PointTriangulationConfig,
    TriangulatedPoints,
    reject_excessive_speed,
    triangulate_points,
)

from .lens import Array, LensCamera
from .solve import Rig, aligned
from .source import FPS, Clip


@dataclass(frozen=True)
class BallConfig:
    points: PointTriangulationConfig
    max_speed_mps: float


# Pixel gate: three-view errors are below 2.3 px for 95% of the frames and 7 px at 99%.
# Twice the former keeps ordinary noise; 5 px is 7-14 cm at the 15-30 m seen here.
# Ray gate: below 10 degrees one pixel moves the point by more than 9 cm along the ray.
CONFIG = BallConfig(
    PointTriangulationConfig(
        max_reprojection_px=5.0,
        height_range_m=(-0.3, 15.0),
        max_abs_xy_m=25.0,
        min_ray_angle_deg=10.0,
    ),
    max_speed_mps=70.0,
)


def reconstruct(
    rig: Rig, clip: Clip, base: int, config: BallConfig = CONFIG
) -> tuple[TriangulatedPoints, Array]:
    """Points at the frames of camera ``base`` and their error in source pixels [view, F].

    Nothing is filled in: a frame without two agreeing views keeps its reason. The gate
    works on lens-free pixels, which are 1.1-1.5 times larger than those of cam0.
    """
    return located(rig.cameras, aligned(rig, clip, base), config)


def located(
    cameras: Sequence[LensCamera], uv: Array, config: BallConfig = CONFIG
) -> tuple[TriangulatedPoints, Array]:
    """As :func:`reconstruct`, from pixels [view, F, 2] of the same instants."""
    ideal = np.stack([c.ideal(v) for c, v in zip(cameras, uv, strict=True)])
    seen: NDArray[np.bool_] = np.isfinite(ideal).all(-1)
    result = triangulate_points(
        np.where(seen[..., None], ideal, 0),
        seen,
        tuple(c.pinhole for c in cameras),
        config=config.points,
    )
    result = reject_excessive_speed(result, fps=FPS, max_speed_mps=config.max_speed_mps)
    points = np.where(result.valid[:, None], result.positions, np.nan).astype(float)
    error = np.stack(
        [
            np.linalg.norm(c.project(points)[0] - v, axis=1)
            for c, v in zip(cameras, uv, strict=True)
        ]
    )
    return result, error
