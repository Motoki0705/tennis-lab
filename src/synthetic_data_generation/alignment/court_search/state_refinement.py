"""Refine one complete set of courts and repair a single lattice outlier."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from src.synthetic_data_generation.alignment.court_search.common_scale import (
    _resolve_common_scale,
)
from src.synthetic_data_generation.alignment.court_search.hypotheses import (
    _CourtHypothesis,
    _hypothesis_sort_key,
    _rename_hypothesis,
)
from src.synthetic_data_generation.alignment.court_search.pose_optimization import (
    _measure_court_score,
    _optimize_court,
    _proposal_branch_seed,
)
from src.synthetic_data_generation.alignment.court_search.proposal_states import (
    _ProposalBranchState,
    _RefinedCompleteState,
)
from src.synthetic_data_generation.alignment.court_search.residual_evidence import (
    _proposal_explanation_for_hypotheses,
    _suppress_assigned_evidence,
)
from src.synthetic_data_generation.alignment.court_search.search_space import (
    _CenterTile,
)
from src.synthetic_data_generation.alignment.court_search.topology import (
    _proposal_topology_compatible,
    _scale_bound_saturation_reason,
)
from src.synthetic_data_generation.alignment.settings import CourtCandidateFitSettings
from src.synthetic_data_generation.alignment.whole_court import (
    sample_court_line_template,
)

_LOGGER = logging.getLogger(__name__)


def _refine_complete_proposal_state(
    selected_state: _ProposalBranchState,
    *,
    points: NDArray[np.float64],
    evidence_weights: NDArray[np.float64],
    bounds: tuple[float, float, float, float],
    template: NDArray[np.float64],
    orientation_bands: Sequence[tuple[float, float]],
    center_tiles: Sequence[_CenterTile],
    seed: int,
    settings: CourtCandidateFitSettings,
) -> _RefinedCompleteState:
    """Refine and common-scale refit one ranked complete search state."""
    proposal_hypotheses = list(selected_state.selected)
    try:
        native_hypotheses = list(
            _refine_selected_native_hypotheses(
                selected_state,
                points=points,
                evidence_weights=evidence_weights,
                template=template,
                orientation_bands=orientation_bands,
                center_tiles=center_tiles,
                seed=seed,
                settings=settings,
            )
        )
        common_scale, maximum_deviation = _resolve_common_scale(
            np.asarray(
                [item.native_nht_scene_units_per_metre for item in native_hypotheses],
                dtype=np.float64,
            ),
            maximum_relative_deviation=settings.common_scale_relative_tolerance,
        )
        (
            refined_explained_fractions,
            residual,
            residual_evidence_weights,
        ) = _proposal_explanation_for_hypotheses(
            native_hypotheses,
            points=points,
            evidence_weights=evidence_weights,
            settings=settings,
        )
    except ValueError:
        # The bounded proposal search has already established that this complete
        # branch passes score, topology, scale, and marginal-evidence gates.  A
        # stochastic high-budget refinement may still miss a narrow later-court
        # basin, or move independently fitted scales apart.  Refinement must be
        # monotone: retain the valid proposal branch rather than destroying it.
        native_hypotheses = proposal_hypotheses
        common_scale, maximum_deviation = _resolve_common_scale(
            np.asarray(
                [item.native_nht_scene_units_per_metre for item in native_hypotheses],
                dtype=np.float64,
            ),
            maximum_relative_deviation=settings.common_scale_relative_tolerance,
        )
        (
            refined_explained_fractions,
            residual,
            residual_evidence_weights,
        ) = _proposal_explanation_for_hypotheses(
            native_hypotheses,
            points=points,
            evidence_weights=evidence_weights,
            settings=settings,
        )
    native_score_sum = float(
        sum(item.native_template_score for item in native_hypotheses)
    )
    sort_order = tuple(
        sorted(
            range(len(native_hypotheses)),
            key=lambda index: _hypothesis_sort_key(native_hypotheses[index]),
        )
    )
    selected_proposals = tuple(
        _rename_hypothesis(
            proposal_hypotheses[source_index],
            candidate_id=f"candidate-{index:03d}",
        )
        for index, source_index in enumerate(sort_order)
    )
    native_hypotheses = [native_hypotheses[index] for index in sort_order]
    refined_explained_fractions = tuple(
        refined_explained_fractions[index] for index in sort_order
    )
    selected_orientation_band_indices = tuple(
        selected_state.orientation_band_indices[index] for index in sort_order
    )
    selected_center_tile_indices = tuple(
        selected_state.center_tile_indices[index] for index in sort_order
    )
    native_hypotheses = [
        _rename_hypothesis(item, candidate_id=f"candidate-{index:03d}")
        for index, item in enumerate(native_hypotheses)
    ]
    native_refined = tuple(native_hypotheses)

    refitted: list[_CourtHypothesis] = []
    u_min, u_max, v_min, v_max = bounds
    maximum_displacement_metres = settings.maximum_center_refit_displacement_metres()
    maximum_displacement_scene = common_scale * maximum_displacement_metres
    for candidate_index, native in enumerate(native_hypotheses):
        angle_tolerance = settings.family_orientation_tolerance_radians
        pose_bounds = [
            (
                max(u_min, native.center_uv[0] - maximum_displacement_scene),
                min(u_max, native.center_uv[0] + maximum_displacement_scene),
            ),
            (
                max(v_min, native.center_uv[1] - maximum_displacement_scene),
                min(v_max, native.center_uv[1] + maximum_displacement_scene),
            ),
            (
                max(
                    settings.orientation_minimum_radians,
                    native.orientation_radians - angle_tolerance,
                ),
                min(
                    settings.orientation_maximum_radians,
                    native.orientation_radians + angle_tolerance,
                ),
            ),
        ]
        pose, refit_score = _optimize_court(
            points,
            evidence_weights=evidence_weights,
            template=template,
            bounds=pose_bounds,
            seed=seed + len(native_hypotheses) + candidate_index,
            settings=settings,
            fixed_scale=common_scale,
            center_limit=(
                np.asarray(native.center_uv, dtype=np.float64),
                maximum_displacement_scene,
            ),
            initial_parameters=np.asarray(
                (
                    native.center_uv[0],
                    native.center_uv[1],
                    native.orientation_radians,
                ),
                dtype=np.float64,
            ),
        )
        if refit_score < settings.minimum_template_score:
            raise ValueError(
                f"Common-scale refit candidate {candidate_index} score "
                f"{refit_score:.6f} is below {settings.minimum_template_score:.6f}."
            )
        center_displacement_metres = float(
            np.linalg.norm(np.asarray(pose[:2]) - np.asarray(native.center_uv))
            / common_scale
        )
        if center_displacement_metres > maximum_displacement_metres + 1.0e-10:
            raise ValueError(
                f"Common-scale refit candidate {candidate_index} moved "
                f"{center_displacement_metres:.9g} m from its native center, above "
                f"the derived bound {maximum_displacement_metres:.9g} m."
            )
        refitted.append(
            _CourtHypothesis(
                candidate_id=native.candidate_id,
                center_uv=(float(pose[0]), float(pose[1])),
                orientation_radians=float(pose[2]),
                nht_scene_units_per_metre=common_scale,
                template_score=refit_score,
                native_nht_scene_units_per_metre=(
                    native.native_nht_scene_units_per_metre
                ),
                native_template_score=native.native_template_score,
                native_center_uv=native.center_uv,
                native_orientation_radians=native.native_orientation_radians,
                common_scale_refit_center_displacement_metres=(
                    center_displacement_metres
                ),
                maximum_common_scale_refit_center_displacement_metres=(
                    maximum_displacement_metres
                ),
                proposal_orientation_band_radians=(
                    native.proposal_orientation_band_radians
                ),
                proposal_residual_point_count_before_suppression=(
                    native.proposal_residual_point_count_before_suppression
                ),
                proposal_residual_point_count_after_suppression=(
                    native.proposal_residual_point_count_after_suppression
                ),
            )
        )
    refitted_by_search_depth = tuple(
        refitted[sort_order.index(depth_index)] for depth_index in range(len(refitted))
    )
    (
        depth_explained_fractions,
        residual,
        residual_evidence_weights,
    ) = _proposal_explanation_for_hypotheses(
        refitted_by_search_depth,
        points=points,
        evidence_weights=evidence_weights,
        settings=settings,
    )
    refined_explained_fractions = tuple(
        depth_explained_fractions[index] for index in sort_order
    )
    return _RefinedCompleteState(
        hypotheses=tuple(refitted),
        selected_proposals=selected_proposals,
        native_refined=native_refined,
        common_scale=common_scale,
        maximum_scale_deviation=maximum_deviation,
        explained_evidence_fractions=refined_explained_fractions,
        residual=residual,
        residual_evidence_weights=residual_evidence_weights,
        selected_orientation_band_indices=selected_orientation_band_indices,
        selected_center_tile_indices=selected_center_tile_indices,
        native_score_sum=native_score_sum,
    )


def _repair_one_lattice_outlier(
    state: _RefinedCompleteState,
    *,
    points: NDArray[np.float64],
    evidence_weights: NDArray[np.float64],
    bounds: tuple[float, float, float, float],
    settings: CourtCandidateFitSettings,
    candidate_validator: Callable[[_CourtHypothesis], None],
    complete_state_validator: Callable[[tuple[_CourtHypothesis, ...], float], None],
) -> tuple[_RefinedCompleteState | None, tuple[str, ...]]:
    """Repair one partial-court outlier from a validated equal-spacing lattice."""
    if len(state.hypotheses) < 3:
        return None, ("fewer_than_three_candidates",)
    reliable_indices: list[int] = []
    rejected_indices: list[int] = []
    for index, hypothesis in enumerate(state.hypotheses):
        try:
            candidate_validator(hypothesis)
        except ValueError:
            rejected_indices.append(index)
        else:
            reliable_indices.append(index)
    if len(rejected_indices) != 1 or len(reliable_indices) < 2:
        return None, (
            "requires_exactly_one_outlier("
            f"reliable={len(reliable_indices)},rejected={len(rejected_indices)})",
        )

    rejected_index = rejected_indices[0]
    rejected = state.hypotheses[rejected_index]
    u_min, u_max, v_min, v_max = bounds
    score_tree = cKDTree(points)
    repair_rejections: list[str] = []
    for first_index in reliable_indices:
        first = state.hypotheses[first_index]
        for second_index in reliable_indices:
            if first_index == second_index:
                continue
            second = state.hypotheses[second_index]
            first_center = np.asarray(first.center_uv, dtype=np.float64)
            second_center = np.asarray(second.center_uv, dtype=np.float64)
            predicted_center = 2.0 * first_center - second_center
            if not (
                u_min <= predicted_center[0] <= u_max
                and v_min <= predicted_center[1] <= v_max
            ):
                repair_rejections.append(
                    f"center_out_of_bounds(center={predicted_center.tolist()})"
                )
                continue
            orientation_delta = (
                first.orientation_radians - second.orientation_radians + math.pi / 2.0
            ) % math.pi - math.pi / 2.0
            predicted_orientation = second.orientation_radians + 2.0 * orientation_delta
            while predicted_orientation < settings.orientation_minimum_radians:
                predicted_orientation += math.pi
            while predicted_orientation > settings.orientation_maximum_radians:
                predicted_orientation -= math.pi
            if not (
                settings.orientation_minimum_radians
                <= predicted_orientation
                <= settings.orientation_maximum_radians
            ):
                repair_rejections.append(
                    "orientation_out_of_bounds("
                    f"orientation={predicted_orientation:.9g})"
                )
                continue
            parameters = np.asarray(
                (
                    predicted_center[0],
                    predicted_center[1],
                    predicted_orientation,
                    state.common_scale,
                ),
                dtype=np.float64,
            )
            score = _measure_court_score(
                points,
                evidence_weights=evidence_weights,
                template=sample_court_line_template(settings.samples_per_metre),
                parameters=parameters,
                settings=settings,
                tree=score_tree,
            )
            if score < settings.minimum_template_score:
                repair_rejections.append(
                    "score_below_minimum("
                    f"center={predicted_center.tolist()},score={score:.6f},"
                    f"minimum={settings.minimum_template_score:.6f})"
                )
                continue
            repaired = replace(
                rejected,
                center_uv=(float(predicted_center[0]), float(predicted_center[1])),
                orientation_radians=float(predicted_orientation),
                nht_scene_units_per_metre=state.common_scale,
                template_score=score,
                native_nht_scene_units_per_metre=state.common_scale,
                native_template_score=score,
                native_center_uv=(
                    float(predicted_center[0]),
                    float(predicted_center[1]),
                ),
                native_orientation_radians=float(predicted_orientation),
                common_scale_refit_center_displacement_metres=0.0,
                lattice_assisted_boundary=True,
            )
            other_hypotheses = tuple(
                hypothesis
                for index, hypothesis in enumerate(state.hypotheses)
                if index != rejected_index
            )
            if not _proposal_topology_compatible(
                repaired,
                selected=other_hypotheses,
                settings=settings,
            ):
                repair_rejections.append(
                    f"topology_incompatible(center={predicted_center.tolist()})"
                )
                continue
            hypotheses = tuple(
                repaired if index == rejected_index else hypothesis
                for index, hypothesis in enumerate(state.hypotheses)
            )
            try:
                complete_state_validator(hypotheses, state.common_scale)
            except ValueError as error:
                repair_rejections.append(
                    "complete_state_unreliable("
                    f"center={predicted_center.tolist()},error={error})"
                )
                continue
            try:
                fractions, residual, residual_weights = (
                    _proposal_explanation_for_hypotheses(
                        hypotheses,
                        points=points,
                        evidence_weights=evidence_weights,
                        settings=settings,
                    )
                )
            except ValueError as error:
                repair_rejections.append(
                    "marginal_evidence_unreliable("
                    f"center={predicted_center.tolist()},error={error})"
                )
                continue
            _LOGGER.warning(
                "Repaired one partial-court state from a validated lattice: "
                "candidate_id=%s,old_center=%s,new_center=%s,candidate_count=%d",
                rejected.candidate_id,
                rejected.center_uv,
                repaired.center_uv,
                len(hypotheses),
            )
            return (
                replace(
                    state,
                    hypotheses=hypotheses,
                    explained_evidence_fractions=fractions,
                    residual=residual,
                    residual_evidence_weights=residual_weights,
                    native_score_sum=float(
                        sum(item.native_template_score for item in hypotheses)
                    ),
                ),
                tuple(repair_rejections),
            )
    return None, tuple(repair_rejections)


def _refine_selected_native_hypotheses(
    selected_state: _ProposalBranchState,
    *,
    points: NDArray[np.float64],
    evidence_weights: NDArray[np.float64],
    template: NDArray[np.float64],
    orientation_bands: Sequence[tuple[float, float]],
    center_tiles: Sequence[_CenterTile],
    seed: int,
    settings: CourtCandidateFitSettings,
) -> tuple[_CourtHypothesis, ...]:
    """Fully refine only the ranked branch, preserving its spatial basins."""

    if not (
        len(selected_state.selected)
        == len(selected_state.orientation_band_indices)
        == len(selected_state.center_tile_indices)
        == len(selected_state.explained_evidence_fractions)
    ):
        raise RuntimeError("Selected proposal branch metadata is incomplete.")
    residual = points
    residual_weights = evidence_weights
    refined: list[_CourtHypothesis] = []
    for depth, (band_index, tile_index) in enumerate(
        zip(
            selected_state.orientation_band_indices,
            selected_state.center_tile_indices,
            strict=True,
        )
    ):
        orientation_band = orientation_bands[band_index]
        center_tile = center_tiles[tile_index]
        parameters, measured_score = _optimize_court(
            residual,
            evidence_weights=residual_weights,
            template=template,
            bounds=[
                center_tile.u_bounds,
                center_tile.v_bounds,
                orientation_band,
                (
                    settings.minimum_nht_scene_units_per_metre,
                    settings.maximum_nht_scene_units_per_metre,
                ),
            ],
            seed=_proposal_branch_seed(
                seed,
                selected=refined,
                orientation_band=orientation_band,
                center_tile=center_tile,
            ),
            settings=settings,
            selected=refined,
            initial_parameters=np.asarray(
                (
                    selected_state.selected[depth].center_uv[0],
                    selected_state.selected[depth].center_uv[1],
                    selected_state.selected[depth].orientation_radians,
                    selected_state.selected[depth].nht_scene_units_per_metre,
                ),
                dtype=np.float64,
            ),
        )
        if measured_score < settings.minimum_template_score:
            raise ValueError(
                f"Selected basin refinement at depth {depth} scored "
                f"{measured_score:.6f}, below "
                f"{settings.minimum_template_score:.6f}."
            )
        saturation_reason = _scale_bound_saturation_reason(
            float(parameters[3]),
            settings=settings,
        )
        if saturation_reason is not None:
            raise ValueError(
                f"Selected basin refinement at depth {depth} is invalid: "
                f"{saturation_reason}."
            )
        hypothesis = _CourtHypothesis(
            candidate_id="proposal",
            center_uv=(float(parameters[0]), float(parameters[1])),
            orientation_radians=float(parameters[2]),
            nht_scene_units_per_metre=float(parameters[3]),
            template_score=measured_score,
            native_nht_scene_units_per_metre=float(parameters[3]),
            native_template_score=measured_score,
            native_center_uv=(float(parameters[0]), float(parameters[1])),
            native_orientation_radians=float(parameters[2]),
            common_scale_refit_center_displacement_metres=0.0,
            maximum_common_scale_refit_center_displacement_metres=(
                settings.maximum_center_refit_displacement_metres()
            ),
            proposal_orientation_band_radians=orientation_band,
            proposal_residual_point_count_before_suppression=len(residual),
            proposal_residual_point_count_after_suppression=0,
        )
        if not _proposal_topology_compatible(
            hypothesis,
            selected=refined,
            settings=settings,
        ):
            raise ValueError(
                f"Selected basin refinement at depth {depth} violates topology."
            )
        suppressed, suppressed_weights = _suppress_assigned_evidence(
            residual,
            residual_weights,
            parameters=parameters,
            assignment_distance_metres=settings.evidence_assignment_distance_metres,
        )
        if len(suppressed) >= len(residual):
            raise ValueError(
                f"Selected basin refinement at depth {depth} suppressed no evidence."
            )
        refined.append(
            _CourtHypothesis(
                candidate_id=hypothesis.candidate_id,
                center_uv=hypothesis.center_uv,
                orientation_radians=hypothesis.orientation_radians,
                nht_scene_units_per_metre=hypothesis.nht_scene_units_per_metre,
                template_score=hypothesis.template_score,
                native_nht_scene_units_per_metre=(
                    hypothesis.native_nht_scene_units_per_metre
                ),
                native_template_score=hypothesis.native_template_score,
                native_center_uv=hypothesis.native_center_uv,
                native_orientation_radians=hypothesis.native_orientation_radians,
                common_scale_refit_center_displacement_metres=0.0,
                maximum_common_scale_refit_center_displacement_metres=(
                    hypothesis.maximum_common_scale_refit_center_displacement_metres
                ),
                proposal_orientation_band_radians=orientation_band,
                proposal_residual_point_count_before_suppression=len(residual),
                proposal_residual_point_count_after_suppression=len(suppressed),
            )
        )
        residual = suppressed
        residual_weights = suppressed_weights
    return tuple(refined)
