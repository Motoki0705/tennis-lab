"""Project line probabilities to the ground plane and bind them as heatmaps."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.synthetic_data_generation.alignment.contracts import (
    GroundPlaneFrame,
    MetricSceneAdapter,
)
from src.synthetic_data_generation.alignment.ground_plane import _GroundPlane
from src.synthetic_data_generation.alignment.heatmaps import (
    AlignmentLineHeatmaps,
    AlignmentLineHeatmapView,
)
from src.synthetic_data_generation.alignment.line_inputs import AlignmentLineInputBatch
from src.synthetic_data_generation.alignment.settings import (
    CourtLineModelSettings,
    LineProjectionSettings,
)
from src.synthetic_data_generation.scene_contract import SceneCamera
from src.tasks.court_detection.model_io.images import CourtInputGeometry


@dataclass(frozen=True, slots=True)
class _ProjectedLineEvidence:
    points_nht_scene: NDArray[np.float64]
    points_uv: NDArray[np.float64]
    probabilities: NDArray[np.float32]
    proximity_weights: NDArray[np.float64]
    selected_line_pixel_count: int


def _alignment_line_heatmaps(
    *,
    camera_prefix: tuple[SceneCamera, ...],
    probabilities: Mapping[str, NDArray[np.float32]],
    line_inputs: AlignmentLineInputBatch,
    projected_by_camera: Mapping[str, _ProjectedLineEvidence],
    metric_adapter: MetricSceneAdapter,
    ground_plane_frame: GroundPlaneFrame,
    settings: LineProjectionSettings,
    aggregate_camera_ids: tuple[str, ...],
) -> AlignmentLineHeatmaps:
    """Bind every selected raw view to its weighted common-ground projection."""
    aggregate_ids = set(aggregate_camera_ids)
    scale = metric_adapter.nht_scene_units_per_metre
    return AlignmentLineHeatmaps(
        bounds_uv=ground_plane_frame.bounds_uv_metres,
        grid_spacing=settings.grid_spacing / scale,
        proximity_scale=settings.proximity_scale / scale,
        proximity_power=settings.proximity_power,
        input_source=line_inputs.source.value,
        input_provenance=line_inputs.cache_identity(),
        views=tuple(
            AlignmentLineHeatmapView(
                camera_id=camera.camera_id,
                input_rgb=line_inputs.image(camera.camera_id),
                probability=probabilities[camera.camera_id],
                points_uv=(projected_by_camera[camera.camera_id].points_uv / scale),
                projected_probabilities=(
                    projected_by_camera[camera.camera_id].probabilities
                ),
                proximity_weights=(
                    projected_by_camera[camera.camera_id].proximity_weights
                ),
                included_in_aggregate=camera.camera_id in aggregate_ids,
            )
            for camera in camera_prefix
        ),
    )


def _fit_alignment_line_heatmaps(
    *,
    camera_prefix: tuple[SceneCamera, ...],
    probabilities: Mapping[str, NDArray[np.float32]],
    line_inputs: AlignmentLineInputBatch,
    projected_by_camera: Mapping[str, _ProjectedLineEvidence],
    plane: _GroundPlane,
    settings: LineProjectionSettings,
    aggregate_camera_ids: tuple[str, ...],
) -> AlignmentLineHeatmaps:
    """Build pre-fit heatmaps in the native NHT ground-plane coordinate system."""
    aggregate_ids = set(aggregate_camera_ids)
    return AlignmentLineHeatmaps(
        bounds_uv=_projection_bounds(plane, settings=settings),
        grid_spacing=settings.grid_spacing,
        proximity_scale=settings.proximity_scale,
        proximity_power=settings.proximity_power,
        input_source=line_inputs.source.value,
        input_provenance=line_inputs.cache_identity(),
        views=tuple(
            AlignmentLineHeatmapView(
                camera_id=camera.camera_id,
                input_rgb=line_inputs.image(camera.camera_id),
                probability=probabilities[camera.camera_id],
                points_uv=projected_by_camera[camera.camera_id].points_uv,
                projected_probabilities=(
                    projected_by_camera[camera.camera_id].probabilities
                ),
                proximity_weights=(
                    projected_by_camera[camera.camera_id].proximity_weights
                ),
                included_in_aggregate=camera.camera_id in aggregate_ids,
            )
            for camera in camera_prefix
        ),
    )


def _project_probability_to_ground(
    probability: NDArray[np.float32],
    *,
    camera: SceneCamera,
    input_geometry: CourtInputGeometry,
    plane: _GroundPlane,
    model_settings: CourtLineModelSettings,
    projection_settings: LineProjectionSettings,
) -> _ProjectedLineEvidence:
    if probability.shape != input_geometry.content_size_hw:
        raise ValueError(
            "Line probability grid disagrees with the detector input geometry; "
            f"camera={camera.camera_id!r}, expected={input_geometry.content_size_hw}, "
            f"actual={probability.shape}."
        )
    selected_y, selected_x = np.nonzero(
        probability >= model_settings.probability_threshold
    )
    if len(selected_y) == 0:
        return _ProjectedLineEvidence(
            points_nht_scene=np.empty((0, 3), dtype=np.float64),
            points_uv=np.empty((0, 2), dtype=np.float64),
            probabilities=np.empty(0, dtype=np.float32),
            proximity_weights=np.empty(0, dtype=np.float64),
            selected_line_pixel_count=0,
        )
    selected_probability = probability[selected_y, selected_x]
    maximum = model_settings.maximum_selected_pixels_per_camera
    if len(selected_y) > maximum:
        order = np.argsort(-selected_probability, kind="stable")[:maximum]
        selected_y = selected_y[order]
        selected_x = selected_x[order]
        selected_probability = selected_probability[order]
    # Grid pixels return through the resize that made the detector input. The two
    # image sizes alone do not tell which pixels it aligned.
    image_from_line = input_geometry.source_from_model
    pixels = (
        np.column_stack((selected_x, selected_y)) * np.array(image_from_line.scale_xy)
        + image_from_line.offset_xy
    )
    intrinsics = np.asarray(camera.intrinsics, dtype=np.float64).reshape(3, 3)
    pose = camera.camera_to_scene.matrix()
    directions_camera = (
        np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(intrinsics).T
    )
    directions_nht = directions_camera @ pose[:3, :3].T
    directions_nht /= np.linalg.norm(directions_nht, axis=1, keepdims=True)
    camera_center = pose[:3, 3]
    denominator = directions_nht @ plane.normal
    numerator = -(float(camera_center @ plane.normal) + plane.offset)
    valid = np.abs(denominator) >= projection_settings.minimum_ray_plane_cosine
    distances = np.divide(
        numerator,
        denominator,
        out=np.full(len(pixels), np.nan, dtype=np.float64),
        where=valid,
    )
    valid &= np.isfinite(distances)
    valid &= distances > 0.0
    valid &= distances <= projection_settings.maximum_ray_distance
    valid_distances = distances[valid]
    points_nht = camera_center + valid_distances[:, None] * directions_nht[valid]
    points_uv = plane.to_uv(points_nht)
    u_min, u_max, v_min, v_max = _projection_bounds(
        plane,
        settings=projection_settings,
    )
    in_bounds = (
        (points_uv[:, 0] >= u_min)
        & (points_uv[:, 0] <= u_max)
        & (points_uv[:, 1] >= v_min)
        & (points_uv[:, 1] <= v_max)
    )
    projected_distances = valid_distances[in_bounds]
    proximity_weights = 1.0 / (
        1.0
        + np.power(
            projected_distances / projection_settings.proximity_scale,
            projection_settings.proximity_power,
        )
    )
    return _ProjectedLineEvidence(
        points_nht_scene=np.asarray(points_nht[in_bounds], dtype=np.float64),
        points_uv=np.asarray(points_uv[in_bounds], dtype=np.float64),
        probabilities=np.asarray(
            selected_probability[valid][in_bounds], dtype=np.float32
        ),
        proximity_weights=np.asarray(proximity_weights, dtype=np.float64),
        selected_line_pixel_count=len(pixels),
    )


def _projection_bounds(
    plane: _GroundPlane,
    *,
    settings: LineProjectionSettings,
) -> tuple[float, float, float, float]:
    u_min, u_max, v_min, v_max = plane.support_uv_bounds
    margin = settings.bounds_margin
    return u_min - margin, u_max + margin, v_min - margin, v_max + margin
