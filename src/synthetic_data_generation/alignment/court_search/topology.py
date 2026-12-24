"""Decide whether a native court pose can coexist with the selected courts."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from src.synthetic_data_generation.alignment.court_search.hypotheses import (
    _CourtHypothesis,
)
from src.synthetic_data_generation.alignment.settings import CourtCandidateFitSettings
from src.synthetic_data_generation.alignment.whole_court import evaluate_court_topology
from src.synthetic_data_generation.scene_contract import RigidTransform
from src.utils.schema.court import HALF_DOUBLES_WIDTH, HALF_LENGTH


def _proposal_topology_compatible(
    proposal: _CourtHypothesis,
    *,
    selected: Sequence[_CourtHypothesis],
    settings: CourtCandidateFitSettings,
) -> bool:
    """Reject native proposals whose regulation footprints overlap an identity."""
    return _native_parameters_topology_compatible(
        np.asarray(
            (
                proposal.native_center_uv[0],
                proposal.native_center_uv[1],
                proposal.native_orientation_radians,
                proposal.native_nht_scene_units_per_metre,
            ),
            dtype=np.float64,
        ),
        selected=selected,
        settings=settings,
    )


def _native_parameters_topology_compatible(
    parameters: NDArray[np.float64],
    *,
    selected: Sequence[_CourtHypothesis],
    settings: CourtCandidateFitSettings,
) -> bool:
    """Return whether a native optimizer placement can represent a new court."""
    center_uv = (float(parameters[0]), float(parameters[1]))
    orientation_radians = float(parameters[2])
    scale = float(parameters[3])
    for existing in selected:
        orientation_difference = abs(
            (orientation_radians - existing.native_orientation_radians + math.pi / 2.0)
            % math.pi
            - math.pi / 2.0
        )
        if orientation_difference > settings.family_orientation_tolerance_radians:
            return False
        scale_difference = abs(scale / existing.native_nht_scene_units_per_metre - 1.0)
        if scale_difference > settings.family_scale_relative_tolerance:
            return False
        common_scale = float(
            np.median(
                np.asarray(
                    (
                        existing.native_nht_scene_units_per_metre,
                        scale,
                    ),
                    dtype=np.float64,
                )
            )
        )
        center_delta_scene = np.asarray(center_uv, dtype=np.float64) - np.asarray(
            existing.native_center_uv,
            dtype=np.float64,
        )
        if (
            float(np.linalg.norm(center_delta_scene)) / common_scale
            < settings.minimum_center_separation_metres - 1.0e-10
        ):
            return False
        if _native_rectangles_have_no_positive_overlap(
            center_delta_scene=center_delta_scene,
            existing_orientation=existing.native_orientation_radians,
            proposal_orientation=orientation_radians,
            common_scale=common_scale,
        ):
            continue
        topology = evaluate_court_topology(
            (
                ("existing", _native_metric_transform(existing, common_scale)),
                (
                    "proposal",
                    _native_parameter_metric_transform(
                        center_uv=center_uv,
                        orientation_radians=orientation_radians,
                        common_scale=common_scale,
                    ),
                ),
            )
        )
        if len(topology) != 1:
            raise RuntimeError("Native proposal topology did not produce one pair.")
        if (
            topology[0].footprint_overlap_fraction
            > settings.maximum_court_footprint_overlap_fraction
        ):
            return False
    return True


def _native_rectangles_have_no_positive_overlap(
    *,
    center_delta_scene: NDArray[np.float64],
    existing_orientation: float,
    proposal_orientation: float,
    common_scale: float,
) -> bool:
    """Use the exact rectangle separating axes to bypass polygon clipping."""

    def axes(orientation: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        cosine = math.cos(orientation)
        sine = math.sin(orientation)
        return (
            np.asarray((cosine, sine), dtype=np.float64),
            np.asarray((-sine, cosine), dtype=np.float64),
        )

    existing_axes = axes(existing_orientation)
    proposal_axes = axes(proposal_orientation)
    half_width_scene = common_scale * HALF_DOUBLES_WIDTH
    half_length_scene = common_scale * HALF_LENGTH
    for axis in (*existing_axes, *proposal_axes):
        existing_radius = half_width_scene * abs(
            float(axis @ existing_axes[0])
        ) + half_length_scene * abs(float(axis @ existing_axes[1]))
        proposal_radius = half_width_scene * abs(
            float(axis @ proposal_axes[0])
        ) + half_length_scene * abs(float(axis @ proposal_axes[1]))
        separation = abs(float(axis @ center_delta_scene))
        if separation >= existing_radius + proposal_radius - 1.0e-12:
            return True
    return False


def _native_metric_transform(
    hypothesis: _CourtHypothesis,
    common_scale: float,
) -> RigidTransform:
    return _native_parameter_metric_transform(
        center_uv=hypothesis.center_uv,
        orientation_radians=hypothesis.orientation_radians,
        common_scale=common_scale,
    )


def _native_parameter_metric_transform(
    *,
    center_uv: tuple[float, float],
    orientation_radians: float,
    common_scale: float,
) -> RigidTransform:
    cosine = math.cos(orientation_radians)
    sine = math.sin(orientation_radians)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:2, :2] = ((cosine, -sine), (sine, cosine))
    matrix[:2, 3] = np.asarray(center_uv) / common_scale
    return RigidTransform.from_matrix(matrix)


def _scale_bound_saturation_reason(
    scale: float,
    *,
    settings: CourtCandidateFitSettings,
) -> str | None:
    lower = settings.minimum_nht_scene_units_per_metre
    upper = settings.maximum_nht_scene_units_per_metre
    margin = (upper - lower) * settings.scale_bound_margin_relative
    if scale - lower <= margin:
        return (
            "scale_bound_saturated(lower; "
            f"scale={scale:.9g}, lower={lower:.9g}, margin={margin:.9g})"
        )
    if upper - scale <= margin:
        return (
            "scale_bound_saturated(upper; "
            f"scale={scale:.9g}, upper={upper:.9g}, margin={margin:.9g})"
        )
    return None
