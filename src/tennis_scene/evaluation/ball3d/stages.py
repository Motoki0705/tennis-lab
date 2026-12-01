"""Measure where reference-supported ball observations are lost."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from math import hypot, isfinite

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.evaluation.ball3d.coverage import BallSamples
from src.utils.geometry.triangulation import PinholeCamera


class ReferenceSource(IntEnum):
    UNAVAILABLE = 0
    ANNOTATION_2D = 1
    PROJECTED_3D = 2


def _inside(uv: NDArray[np.floating], size_wh: tuple[int, int]) -> NDArray[np.bool_]:
    return ((uv >= 0) & (uv < size_wh)).all(axis=-1)


def reference_views(
    annotated_px: NDArray[np.floating],
    annotation_valid: NDArray[np.bool_],
    ball: BallSamples,
    cameras: Sequence[PinholeCamera],
    size_wh: tuple[int, int],
) -> tuple[NDArray[np.float64], NDArray[np.uint8]]:
    """Keep available annotations and project missing views in the same camera order."""
    views, frames = len(cameras), len(ball.available)
    if (
        not views
        or min(size_wh) <= 0
        or annotated_px.shape != (views, frames, 2)
        or annotation_valid.shape != (views, frames)
        or annotation_valid.dtype != bool
        or not _inside(annotated_px[annotation_valid], size_wh).all()
    ):
        raise ValueError(
            "Expected in-image 2D labels aligned with cameras and 3D frames"
        )
    coordinates = np.full((views, frames, 2), np.nan)
    source: NDArray[np.uint8] = np.full(
        (views, frames), ReferenceSource.UNAVAILABLE, np.uint8
    )
    coordinates[annotation_valid] = annotated_px[annotation_valid]
    source[annotation_valid] = ReferenceSource.ANNOTATION_2D
    for view, camera in enumerate(cameras):
        missing = np.flatnonzero(ball.available & ~annotation_valid[view])
        projection, front = camera.project(ball.positions[missing])
        in_image = front & _inside(projection, size_wh)
        target = missing[in_image]
        source[view, target] = ReferenceSource.PROJECTED_3D
        coordinates[view, target] = projection[in_image]
    return coordinates, source


def source_radius_px(radius_fhd_px: float, size_wh: tuple[int, int]) -> float:
    """Express an FHD diagonal-scaled tolerance in native source pixels."""
    if not isfinite(radius_fhd_px) or radius_fhd_px <= 0 or min(size_wh) <= 0:
        raise ValueError("Expected a positive radius and image size")
    return radius_fhd_px * hypot(*size_wh) / hypot(1920, 1080)


@dataclass(frozen=True, slots=True)
class ViewMatches:
    candidate: NDArray[np.bool_]
    accepted: NDArray[np.bool_]
    selected_near: NDArray[np.bool_]


def match_view(
    reference_px: NDArray[np.float64],
    candidate_px: NDArray[np.float32],
    candidate_valid: NDArray[np.bool_],
    selected_cell: NDArray[np.bool_],
    before_loess_px: NDArray[np.float32],
    after_loess_px: NDArray[np.float32],
    observed: NDArray[np.bool_],
    radius_px: float,
) -> ViewMatches:
    """Evaluate one view. A NaN reference denotes an unavailable view."""
    row_shape = reference_px.shape
    if (
        reference_px.ndim != 2
        or row_shape[1] != 2
        or candidate_px.ndim != 3
        or candidate_px.shape[::2] != row_shape
        or candidate_valid.shape != candidate_px.shape[:2]
        or selected_cell.shape != candidate_valid.shape
        or before_loess_px.shape != row_shape
        or after_loess_px.shape != row_shape
        or observed.shape != row_shape[:1]
        or any(
            mask.dtype != bool for mask in (candidate_valid, selected_cell, observed)
        )
        or not isfinite(radius_px)
        or radius_px <= 0
    ):
        raise ValueError(
            "Expected a single view on one frame axis with a positive radius"
        )
    candidate_delta = candidate_px - reference_px[:, None, :]
    near = candidate_valid & (np.linalg.norm(candidate_delta, axis=-1) < radius_px)
    before_near = np.linalg.norm(before_loess_px - reference_px, axis=-1) < radius_px
    selected_near = observed & (
        np.linalg.norm(after_loess_px - reference_px, axis=-1) < radius_px
    )
    accepted = (near & selected_cell).any(axis=1) & before_near & selected_near
    return ViewMatches(near.any(axis=1), accepted, selected_near)


class MissingStage(IntEnum):
    NONE = 0
    CANDIDATE_2D = 1
    ACCEPTANCE_2D = 2
    RECONSTRUCTION_3D = 3


@dataclass(frozen=True, slots=True)
class StageMeasurements:
    comparable: NDArray[np.bool_]
    candidate_pair: NDArray[np.bool_]
    accepted_pair: NDArray[np.bool_]
    missing_stage: NDArray[np.uint8]
    position_error_m: NDArray[np.float64]


def measure_stages(
    reference: BallSamples,
    detector: BallSamples,
    has_reference_2d: NDArray[np.bool_],
    candidate: NDArray[np.bool_],
    accepted: NDArray[np.bool_],
) -> StageMeasurements:
    """Attribute absent observed 3D to the earliest failed stage with two usable views."""
    shape = has_reference_2d.shape
    if (
        has_reference_2d.ndim != 2
        or shape[1] != len(reference.available)
        or detector.positions.shape != reference.positions.shape
        or candidate.shape != shape
        or accepted.shape != shape
        or any(mask.dtype != bool for mask in (has_reference_2d, candidate, accepted))
        or (accepted & ~candidate).any()
        or (candidate & ~has_reference_2d).any()
    ):
        raise ValueError("Stage masks must share camera and frame axes and be nested")
    comparable = reference.available & (has_reference_2d.sum(axis=0) >= 2)
    candidate_pair = candidate.sum(axis=0) >= 2
    accepted_pair = accepted.sum(axis=0) >= 2
    absent = comparable & ~detector.observed
    missing: NDArray[np.uint8] = np.full(len(absent), MissingStage.NONE, np.uint8)
    missing[absent & ~candidate_pair] = MissingStage.CANDIDATE_2D
    missing[absent & candidate_pair & ~accepted_pair] = MissingStage.ACCEPTANCE_2D
    missing[absent & accepted_pair] = MissingStage.RECONSTRUCTION_3D
    paired = reference.available & detector.observed
    errors = np.full(len(absent), np.nan)
    delta = detector.positions[paired].astype(np.float64) - reference.positions[paired]
    errors[paired] = np.linalg.norm(delta, axis=-1)
    return StageMeasurements(comparable, candidate_pair, accepted_pair, missing, errors)
