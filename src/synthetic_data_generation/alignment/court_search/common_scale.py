"""Resolve one physical scale shared by all courts and refit poses to it."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from src.synthetic_data_generation.alignment.court_search.hypotheses import (
    _CourtHypothesis,
    _hypothesis_sort_key,
)
from src.synthetic_data_generation.alignment.court_search.pose_optimization import (
    _optimize_court,
)
from src.synthetic_data_generation.alignment.settings import CourtCandidateFitSettings
from src.synthetic_data_generation.alignment.whole_court import (
    sample_court_line_template,
)


def _resolve_common_scale(
    candidate_scales: NDArray[np.float64],
    *,
    maximum_relative_deviation: float,
) -> tuple[float, float]:
    """Resolve one robust physical scale without privileging the first candidate."""
    scales = np.asarray(candidate_scales, dtype=np.float64)
    if scales.ndim != 1 or len(scales) == 0 or not np.isfinite(scales).all():
        raise ValueError("Court candidate scales must be a non-empty finite vector.")
    if np.any(scales <= 0.0):
        raise ValueError("Court candidate scales must be positive.")
    if (
        not math.isfinite(maximum_relative_deviation)
        or maximum_relative_deviation <= 0.0
    ):
        raise ValueError("maximum_relative_deviation must be positive and finite.")
    common_scale = float(np.median(scales))
    deviation = float(np.max(np.abs(scales / common_scale - 1.0)))
    if deviation > maximum_relative_deviation:
        raise ValueError(
            "Court candidates have scale-inconsistent native hypotheses: "
            f"scales={scales.tolist()}, common={common_scale:.9g}, "
            f"maximum_relative_deviation={deviation:.6f} exceeds "
            f"{maximum_relative_deviation:.6f}."
        )
    return common_scale, deviation


def _native_hypothesis(hypothesis: _CourtHypothesis) -> _CourtHypothesis:
    """Restore the proposal pose retained inside a common-scale refit."""
    return replace(
        hypothesis,
        candidate_id="proposal",
        center_uv=hypothesis.native_center_uv,
        orientation_radians=hypothesis.native_orientation_radians,
        nht_scene_units_per_metre=(hypothesis.native_nht_scene_units_per_metre),
        template_score=hypothesis.native_template_score,
        common_scale_refit_center_displacement_metres=0.0,
    )


def _common_scale_refit_retained_hypotheses(
    hypotheses: Sequence[_CourtHypothesis],
    *,
    points: NDArray[np.float64],
    evidence_weights: NDArray[np.float64],
    bounds: tuple[float, float, float, float],
    seed: int,
    settings: CourtCandidateFitSettings,
) -> tuple[tuple[_CourtHypothesis, ...], float, float, tuple[int, ...]]:
    """Re-resolve scale and pose after fit-only reliability removes proposals."""
    native = tuple(_native_hypothesis(item) for item in hypotheses)
    if not native:
        raise ValueError("Common-scale refit requires at least one court hypothesis.")
    sort_order = tuple(
        sorted(
            range(len(native)),
            key=lambda index: _hypothesis_sort_key(native[index]),
        )
    )
    ordered = tuple(native[index] for index in sort_order)
    common_scale, maximum_deviation = _resolve_common_scale(
        np.asarray(
            [item.native_nht_scene_units_per_metre for item in ordered],
            dtype=np.float64,
        ),
        maximum_relative_deviation=settings.common_scale_relative_tolerance,
    )
    u_min, u_max, v_min, v_max = bounds
    maximum_displacement_metres = settings.maximum_center_refit_displacement_metres()
    maximum_displacement_scene = common_scale * maximum_displacement_metres
    template = sample_court_line_template(settings.samples_per_metre)
    refitted: list[_CourtHypothesis] = []
    for candidate_index, item in enumerate(ordered):
        angle_tolerance = settings.family_orientation_tolerance_radians
        pose_bounds = [
            (
                max(u_min, item.center_uv[0] - maximum_displacement_scene),
                min(u_max, item.center_uv[0] + maximum_displacement_scene),
            ),
            (
                max(v_min, item.center_uv[1] - maximum_displacement_scene),
                min(v_max, item.center_uv[1] + maximum_displacement_scene),
            ),
            (
                max(
                    settings.orientation_minimum_radians,
                    item.orientation_radians - angle_tolerance,
                ),
                min(
                    settings.orientation_maximum_radians,
                    item.orientation_radians + angle_tolerance,
                ),
            ),
        ]
        pose, refit_score = _optimize_court(
            points,
            evidence_weights=evidence_weights,
            template=template,
            bounds=pose_bounds,
            seed=seed + len(ordered) + candidate_index,
            settings=settings,
            fixed_scale=common_scale,
            center_limit=(
                np.asarray(item.center_uv, dtype=np.float64),
                maximum_displacement_scene,
            ),
        )
        if refit_score < settings.minimum_template_score:
            raise ValueError(
                f"Retained common-scale refit candidate {candidate_index} score "
                f"{refit_score:.6f} is below {settings.minimum_template_score:.6f}."
            )
        center_displacement_metres = float(
            np.linalg.norm(np.asarray(pose[:2]) - np.asarray(item.center_uv))
            / common_scale
        )
        if center_displacement_metres > maximum_displacement_metres + 1.0e-10:
            raise ValueError(
                f"Retained common-scale refit candidate {candidate_index} moved "
                f"{center_displacement_metres:.9g} m from its native center, above "
                f"the derived bound {maximum_displacement_metres:.9g} m."
            )
        refitted.append(
            replace(
                item,
                candidate_id=f"candidate-{candidate_index:03d}",
                center_uv=(float(pose[0]), float(pose[1])),
                orientation_radians=float(pose[2]),
                nht_scene_units_per_metre=common_scale,
                template_score=refit_score,
                common_scale_refit_center_displacement_metres=(
                    center_displacement_metres
                ),
                maximum_common_scale_refit_center_displacement_metres=(
                    maximum_displacement_metres
                ),
            )
        )
    return tuple(refitted), common_scale, maximum_deviation, sort_order
