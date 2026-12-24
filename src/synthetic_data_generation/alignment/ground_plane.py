"""Fit the ground plane and its UV axes from public sparse NHT points."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.synthetic_data_generation.alignment.settings import GroundPlaneSettings
from src.synthetic_data_generation.scene_contract import SceneCamera


@dataclass(frozen=True, slots=True)
class _GroundPlane:
    normal: NDArray[np.float64]
    offset: float
    origin: NDArray[np.float64]
    basis_u: NDArray[np.float64]
    basis_v: NDArray[np.float64]
    support_uv_bounds: tuple[float, float, float, float]

    def to_uv(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        basis = np.stack((self.basis_u, self.basis_v), axis=1)
        return np.asarray((points - self.origin) @ basis, dtype=np.float64)

    def from_uv(self, points_uv: NDArray[np.float64]) -> NDArray[np.float64]:
        basis = np.stack((self.basis_u, self.basis_v), axis=0)
        return np.asarray(points_uv @ basis + self.origin, dtype=np.float64)


def _estimate_ground_plane(
    points: NDArray[np.float64],
    cameras: tuple[SceneCamera, ...],
    *,
    seed: int,
    settings: GroundPlaneSettings,
) -> _GroundPlane:
    if len(points) < settings.minimum_candidate_points:
        raise ValueError(
            "Public NHT point cloud is too small for ground-plane fitting."
        )
    if len(cameras) < 3:
        raise ValueError("Ground-plane fitting requires at least three fit cameras.")
    poses = np.stack([camera.camera_to_scene.matrix() for camera in cameras])
    camera_centers = poses[:, :3, 3]
    camera_ups = poses[:, :3, :3] @ np.asarray([0.0, -1.0, 0.0])
    up = np.mean(camera_ups, axis=0)
    up_norm = float(np.linalg.norm(up))
    if up_norm <= 1.0e-10:
        raise ValueError("Fit cameras do not establish a stable scene-up direction.")
    up /= up_norm
    if float(np.min(camera_ups @ up)) < 0.90:
        raise ValueError("Fit-camera up vectors are not mutually consistent.")

    footprint_u = _project_axis_to_plane(np.asarray([1.0, 0.0, 0.0]), normal=up)
    footprint_v = np.cross(up, footprint_u)
    footprint_basis = np.stack((footprint_u, footprint_v), axis=1)
    point_uv = points @ footprint_basis
    camera_uv = camera_centers @ footprint_basis
    low = (
        np.quantile(camera_uv, settings.footprint_quantile, axis=0)
        - settings.footprint_margin
    )
    high = (
        np.quantile(camera_uv, 1.0 - settings.footprint_quantile, axis=0)
        + settings.footprint_margin
    )
    footprint_mask = np.all((point_uv >= low) & (point_uv <= high), axis=1)
    point_heights = points @ up
    camera_heights = camera_centers @ up
    camera_median = float(np.median(camera_heights))
    eligible = (
        footprint_mask
        & (point_heights >= camera_median - settings.maximum_camera_height)
        & (point_heights <= camera_median - settings.minimum_camera_height)
    )
    eligible_heights = point_heights[eligible]
    if len(eligible_heights) < settings.minimum_candidate_points:
        raise ValueError(
            "Too few public points lie in the configured ground-height band."
        )
    edges = np.arange(
        camera_median - settings.maximum_camera_height,
        camera_median - settings.minimum_camera_height + settings.histogram_bin_width,
        settings.histogram_bin_width,
    )
    if len(edges) < 2:
        raise ValueError("Ground-height histogram settings produce no bins.")
    histogram, edges = np.histogram(eligible_heights, bins=edges)
    peak_index = int(np.argmax(histogram))
    peak_height = float((edges[peak_index] + edges[peak_index + 1]) * 0.5)
    candidates = points[
        footprint_mask
        & (np.abs(point_heights - peak_height) <= settings.candidate_half_width)
    ]
    if len(candidates) < settings.minimum_candidate_points:
        raise ValueError("Ground-height peak has insufficient public point support.")
    normal, offset = _ransac_plane(
        candidates,
        up=up,
        seed=seed,
        settings=settings,
    )
    for _ in range(settings.refine_iterations):
        residuals = np.abs(candidates @ normal + offset)
        inliers = candidates[residuals <= settings.refine_threshold]
        if len(inliers) < settings.minimum_support_points:
            raise ValueError("Ground-plane refinement has insufficient support points.")
        normal, offset = _fit_plane_svd(inliers, up=up)
    support = points[
        footprint_mask & (np.abs(points @ normal + offset) <= settings.refine_threshold)
    ]
    if len(support) < settings.minimum_support_points:
        raise ValueError("Accepted ground plane has insufficient public point support.")
    if float(normal @ up) < settings.minimum_normal_up_cosine:
        raise ValueError(
            "Ground-plane normal disagrees with the camera-derived up direction."
        )
    signed_camera_heights = camera_centers @ normal + offset
    if (
        float(np.mean(signed_camera_heights > 0.0))
        < settings.minimum_positive_camera_fraction
    ):
        raise ValueError(
            "Too many fit cameras lie on or below the measured ground plane."
        )
    basis_u = _project_axis_to_plane(np.asarray([1.0, 0.0, 0.0]), normal=normal)
    basis_v = np.cross(normal, basis_u)
    origin = -offset * normal
    support_uv = (support - origin) @ np.stack((basis_u, basis_v), axis=1)
    quantile = settings.support_bounds_quantile
    uv_low = np.quantile(support_uv, quantile, axis=0)
    uv_high = np.quantile(support_uv, 1.0 - quantile, axis=0)
    if np.any(uv_low >= uv_high):
        raise ValueError("Measured ground-plane support bounds have no area.")
    return _GroundPlane(
        normal=normal,
        offset=offset,
        origin=origin,
        basis_u=basis_u,
        basis_v=np.asarray(basis_v, dtype=np.float64),
        support_uv_bounds=(
            float(uv_low[0]),
            float(uv_high[0]),
            float(uv_low[1]),
            float(uv_high[1]),
        ),
    )


def _ransac_plane(
    candidates: NDArray[np.float64],
    *,
    up: NDArray[np.float64],
    seed: int,
    settings: GroundPlaneSettings,
) -> tuple[NDArray[np.float64], float]:
    rng = np.random.default_rng(seed)
    sample_count = min(settings.ransac_sample_limit, len(candidates))
    sample = candidates[rng.choice(len(candidates), size=sample_count, replace=False)]
    best_score = -1
    best_median = math.inf
    best_normal: NDArray[np.float64] | None = None
    best_offset = 0.0
    for _ in range(settings.ransac_iterations):
        triplet = sample[rng.choice(len(sample), size=3, replace=False)]
        normal = np.cross(triplet[1] - triplet[0], triplet[2] - triplet[0])
        norm = float(np.linalg.norm(normal))
        if norm <= 1.0e-10:
            continue
        normal /= norm
        if float(normal @ up) < 0.0:
            normal = -normal
        if float(normal @ up) < settings.minimum_normal_up_cosine:
            continue
        offset = -float(normal @ triplet[0])
        residuals = np.abs(sample @ normal + offset)
        inlier_residuals = residuals[residuals <= settings.ransac_threshold]
        score = len(inlier_residuals)
        median = float(np.median(inlier_residuals)) if score else math.inf
        if score > best_score or (score == best_score and median < best_median):
            best_score = score
            best_median = median
            best_normal = normal.copy()
            best_offset = offset
    if best_normal is None:
        raise ValueError("Ground-plane RANSAC produced no valid hypothesis.")
    return best_normal, best_offset


def _fit_plane_svd(
    points: NDArray[np.float64],
    *,
    up: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float]:
    centroid = np.mean(points, axis=0)
    _, _, right = np.linalg.svd(points - centroid, full_matrices=False)
    normal = right[-1]
    if float(normal @ up) < 0.0:
        normal = -normal
    return np.asarray(normal, dtype=np.float64), -float(normal @ centroid)


def _project_axis_to_plane(
    axis: NDArray[np.float64],
    *,
    normal: NDArray[np.float64],
) -> NDArray[np.float64]:
    projected = axis - normal * float(axis @ normal)
    if float(np.linalg.norm(projected)) < 0.1:
        fallback = np.asarray([0.0, 1.0, 0.0])
        projected = fallback - normal * float(fallback @ normal)
    projected /= np.linalg.norm(projected)
    return np.asarray(projected, dtype=np.float64)
