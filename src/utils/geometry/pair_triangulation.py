"""Vectorized DLT for batches of correspondences between two pinhole cameras."""

from math import cos, radians

import numpy as np
from numpy.typing import NDArray

from src.utils.geometry.triangulation import PinholeCamera, solve_homogeneous_dlt


def triangulate_point_pairs(
    left_px: NDArray[np.floating],
    right_px: NDArray[np.floating],
    left: PinholeCamera,
    right: PinholeCamera,
    *,
    min_ray_angle_deg: float,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Return zero-filled world points and validity for corresponding pixel pairs.

    Reject poorly separated rays, singular solutions and points behind either
    camera. Callers can impose their own world bounds and reprojection limits.
    """
    if (
        left.camera_id == right.camera_id
        or left_px.ndim != 2
        or left_px.shape[1] != 2
        or left_px.shape != right_px.shape
        or not np.isfinite(left_px).all()
        or not np.isfinite(right_px).all()
        or not 0 < min_ray_angle_deg < 90
    ):
        raise ValueError(
            "Expected finite paired pixels, distinct cameras and an acute minimum angle"
        )

    designs = []
    rays = []
    for uv, camera in ((left_px, left), (right_px, right)):
        matrix = camera.matrix
        designs.append(uv[..., None] * matrix[2] - matrix[None, :2])
        direction = (
            np.column_stack((uv, np.ones(len(uv))))
            @ np.linalg.inv(camera.intrinsic).T
            @ camera.rotation
        )
        rays.append(direction / np.linalg.norm(direction, axis=1, keepdims=True))

    separated = np.abs((rays[0] * rays[1]).sum(axis=1)) <= cos(
        radians(min_ray_angle_deg)
    )
    design = np.concatenate(designs, axis=1)
    xyz, finite = solve_homogeneous_dlt(design[separated])
    front = np.isfinite(xyz).all(axis=1)
    for camera in (left, right):
        front &= (xyz @ camera.rotation[2] + camera.translation[2]) > 1e-6
    valid: NDArray[np.bool_] = np.zeros(len(left_px), bool)
    valid[separated] = finite & front
    points: NDArray[np.float64] = np.zeros((len(left_px), 3), np.float64)
    points[separated] = np.where((finite & front)[:, None], xyz, 0)
    return points, valid
