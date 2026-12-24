"""Infer the court count and poses by bounded weighted residual search."""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.typing import NDArray

from src.synthetic_data_generation.alignment.contracts import (
    ProposalScoreModel,
    ProposalSearchDiagnostics,
    ProposalSearchStopReason,
)
from src.synthetic_data_generation.alignment.court_search.common_scale import (
    _resolve_common_scale,
)
from src.synthetic_data_generation.alignment.court_search.hypotheses import (
    _CourtFitTrace,
    _CourtHypothesis,
)
from src.synthetic_data_generation.alignment.court_search.pose_optimization import (
    _optimize_center_tiles,
)
from src.synthetic_data_generation.alignment.court_search.proposal_states import (
    _complete_proposal_state_sort_key,
    _deduplicate_tiled_proposals,
    _NativeProposal,
    _proposal_frontier_snapshot,
    _proposal_state_sort_key,
    _ProposalFrontierSnapshot,
    _ProposalSearchState,
    _RefinedCompleteState,
    _TiledProposal,
)
from src.synthetic_data_generation.alignment.court_search.residual_evidence import (
    _bounded_fit_evidence,
    _prepare_residual_evidence,
    _suppress_assigned_evidence,
)
from src.synthetic_data_generation.alignment.court_search.search_space import (
    _center_space_tiles,
    _CenterTile,
    _maximum_center_tile_width_scene_units,
    _orientation_search_bands,
    _proposal_search_resource_bounds,
    _template_point_relative_bounds,
    _tile_is_geometrically_impossible,
)
from src.synthetic_data_generation.alignment.court_search.state_refinement import (
    _refine_complete_proposal_state,
    _repair_one_lattice_outlier,
)
from src.synthetic_data_generation.alignment.court_search.topology import (
    _proposal_topology_compatible,
    _scale_bound_saturation_reason,
)
from src.synthetic_data_generation.alignment.settings import CourtCandidateFitSettings
from src.synthetic_data_generation.alignment.whole_court import (
    sample_court_line_template,
)

_MAXIMUM_COMPLETE_STATE_REFINEMENT_WORKERS = 12
_LOGGER = logging.getLogger(__name__)


def _fit_court_hypotheses(
    fit_points_uv: NDArray[np.float64],
    *,
    evidence_weights: NDArray[np.float64],
    bounds: tuple[float, float, float, float],
    seed: int,
    settings: CourtCandidateFitSettings,
    candidate_validator: Callable[[_CourtHypothesis], None] | None = None,
    complete_state_validator: (
        Callable[[tuple[_CourtHypothesis, ...], float], None] | None
    ) = None,
) -> tuple[
    tuple[_CourtHypothesis, ...],
    float,
    float,
    ProposalSearchDiagnostics,
    _CourtFitTrace,
]:
    """Infer a positive court count from bounded weighted residual search."""
    points, weights = _bounded_fit_evidence(
        fit_points_uv,
        evidence_weights=evidence_weights,
        seed=seed,
        settings=settings,
    )
    original_points = points
    original_weights = weights
    original_evidence_sum = float(np.sum(original_weights))
    minimum_explained_evidence = (
        settings.minimum_explained_evidence_fraction * original_evidence_sum
    )
    template = sample_court_line_template(settings.samples_per_metre)
    orientation_bands = _orientation_search_bands(settings)
    maximum_tile_width = _maximum_center_tile_width_scene_units(settings)
    center_tiles = _center_space_tiles(bounds, maximum_width=maximum_tile_width)
    resources = _proposal_search_resource_bounds(
        maximum_candidate_count=settings.maximum_candidate_count,
        maximum_retained_state_count=settings.maximum_retained_state_count,
        orientation_band_count=len(orientation_bands),
        center_tile_count=len(center_tiles),
    )
    measured_maximum_tile_width = max(
        max(
            tile.logical_u_upper - tile.u_bounds[0],
            tile.logical_v_upper - tile.v_bounds[0],
        )
        for tile in center_tiles
    )
    if measured_maximum_tile_width > maximum_tile_width + 1.0e-12:
        raise RuntimeError("Derived center tile exceeded its physical width bound.")
    maximum_bound_magnitude = max(abs(float(item)) for item in bounds)
    center_tolerance = max(
        maximum_tile_width * 1.0e-9,
        float(np.finfo(np.float64).eps) * max(1.0, maximum_bound_magnitude) * 64.0,
    )
    rejection_reasons: list[str] = []
    states: tuple[_ProposalSearchState, ...] = (
        _ProposalSearchState(
            selected=(),
            residual=points.copy(),
            residual_evidence_weights=weights.copy(),
            explained_evidence_fractions=(),
            orientation_band_indices=(),
            center_tile_indices=(),
        ),
    )
    frontiers: list[tuple[_ProposalFrontierSnapshot, ...]] = []
    explored_tile_state_count = 0
    impossible_tile_state_count = 0
    feasible_proposal_count = 0
    duplicate_proposal_count = 0
    retained_proposal_count = 0
    expanded_state_count = 0
    pruned_state_count = 0
    residual_state_count = 0
    residual_tree_build_count = 0
    canonical_band_indices = {
        band: index for index, band in enumerate(sorted(orientation_bands))
    }
    template_bounds_by_band = {
        band: _template_point_relative_bounds(
            template,
            orientation_band=band,
            minimum_scale=settings.minimum_nht_scene_units_per_metre,
            maximum_scale=settings.maximum_nht_scene_units_per_metre,
        )
        for band in orientation_bands
    }
    stopping_reason: ProposalSearchStopReason | None = None
    for depth in range(settings.maximum_candidate_count):
        best_state = min(states, key=_proposal_state_sort_key)
        if depth > 0 and (
            float(np.sum(best_state.residual_evidence_weights))
            < minimum_explained_evidence
        ):
            stopping_reason = ProposalSearchStopReason.RESIDUAL_EVIDENCE_BELOW_MINIMUM
            break
        expanded: list[_ProposalSearchState] = []
        for state in states:
            if len(state.residual) < 3:
                rejection_reasons.append(
                    f"residual_exhausted(points={len(state.residual)})"
                )
                continue
            tiled_proposals: list[_TiledProposal] = []
            residual_evidence = _prepare_residual_evidence(
                state.residual,
                state.residual_evidence_weights,
            )
            residual_state_count += 1
            residual_tree_build_count += 1
            for orientation_band in orientation_bands:
                band_index = canonical_band_indices[orientation_band]
                possible_tiles: list[_CenterTile] = []
                for center_tile in center_tiles:
                    if _tile_is_geometrically_impossible(
                        evidence=residual_evidence,
                        tile=center_tile,
                        template_relative_bounds=(
                            template_bounds_by_band[orientation_band]
                        ),
                        settings=settings,
                        selected=state.selected,
                    ):
                        impossible_tile_state_count += 1
                        continue
                    possible_tiles.append(center_tile)
                explored_tile_state_count += len(possible_tiles)
                optimized_tiles = _optimize_center_tiles(
                    residual_evidence,
                    template=template,
                    center_tiles=possible_tiles,
                    orientation_band=orientation_band,
                    seed=seed,
                    settings=settings,
                    selected=state.selected,
                )
                for center_tile, parameters, measured_score in optimized_tiles:
                    proposal = _NativeProposal(
                        parameters=parameters,
                        measured_score=measured_score,
                        orientation_band_radians=orientation_band,
                        residual_point_count=len(state.residual),
                    )
                    if proposal.measured_score < settings.minimum_template_score:
                        rejection_reasons.append(
                            "score_below_minimum("
                            f"{proposal.measured_score:.6f}<"
                            f"{settings.minimum_template_score:.6f})"
                        )
                        continue
                    parameters = proposal.parameters
                    saturation_reason = _scale_bound_saturation_reason(
                        float(parameters[3]),
                        settings=settings,
                    )
                    if saturation_reason is not None:
                        rejection_reasons.append(saturation_reason)
                        continue
                    provisional = _CourtHypothesis(
                        candidate_id="proposal",
                        center_uv=(float(parameters[0]), float(parameters[1])),
                        orientation_radians=float(parameters[2]),
                        nht_scene_units_per_metre=float(parameters[3]),
                        template_score=proposal.measured_score,
                        native_nht_scene_units_per_metre=float(parameters[3]),
                        native_template_score=proposal.measured_score,
                        native_center_uv=(float(parameters[0]), float(parameters[1])),
                        native_orientation_radians=float(parameters[2]),
                        common_scale_refit_center_displacement_metres=0.0,
                        maximum_common_scale_refit_center_displacement_metres=(
                            settings.maximum_center_refit_displacement_metres()
                        ),
                        proposal_orientation_band_radians=(
                            proposal.orientation_band_radians
                        ),
                        proposal_residual_point_count_before_suppression=(
                            proposal.residual_point_count
                        ),
                        proposal_residual_point_count_after_suppression=0,
                    )
                    if not _proposal_topology_compatible(
                        provisional,
                        selected=state.selected,
                        settings=settings,
                    ):
                        rejection_reasons.append(
                            "topology_incompatible("
                            f"center={provisional.center_uv},"
                            f"angle={provisional.orientation_radians:.9g})"
                        )
                        continue
                    tiled_proposals.append(
                        _TiledProposal(
                            proposal=proposal,
                            orientation_band_index=band_index,
                            center_tile_index=center_tile.flat_index,
                        )
                    )
            feasible_proposal_count += len(tiled_proposals)
            unique_proposals, duplicate_count = _deduplicate_tiled_proposals(
                tiled_proposals,
                center_tolerance=center_tolerance,
            )
            duplicate_proposal_count += duplicate_count
            retained_proposal_count += len(unique_proposals)
            for tiled in unique_proposals:
                proposal = tiled.proposal
                parameters = proposal.parameters
                try:
                    _resolve_common_scale(
                        np.asarray(
                            (
                                *(
                                    item.native_nht_scene_units_per_metre
                                    for item in state.selected
                                ),
                                float(parameters[3]),
                            ),
                            dtype=np.float64,
                        ),
                        maximum_relative_deviation=(
                            settings.common_scale_relative_tolerance
                        ),
                    )
                except ValueError as error:
                    rejection_reasons.append(f"scale_incompatible({error})")
                    continue
                suppressed, suppressed_weights = _suppress_assigned_evidence(
                    state.residual,
                    state.residual_evidence_weights,
                    parameters=parameters,
                    assignment_distance_metres=(
                        settings.evidence_assignment_distance_metres
                    ),
                )
                if len(suppressed) >= len(state.residual):
                    rejection_reasons.append(
                        "proposal_suppressed_no_evidence("
                        f"center={(float(parameters[0]), float(parameters[1]))})"
                    )
                    continue
                explained_evidence_fraction = (
                    float(
                        np.sum(state.residual_evidence_weights)
                        - np.sum(suppressed_weights)
                    )
                    / original_evidence_sum
                )
                if (
                    explained_evidence_fraction + 1.0e-12
                    < settings.minimum_explained_evidence_fraction
                ):
                    rejection_reasons.append(
                        "explained_evidence_below_minimum("
                        f"{explained_evidence_fraction:.6f}<"
                        f"{settings.minimum_explained_evidence_fraction:.6f})"
                    )
                    continue
                selected = _CourtHypothesis(
                    candidate_id="proposal",
                    center_uv=(float(parameters[0]), float(parameters[1])),
                    orientation_radians=float(parameters[2]),
                    nht_scene_units_per_metre=float(parameters[3]),
                    template_score=proposal.measured_score,
                    native_nht_scene_units_per_metre=(float(parameters[3])),
                    native_template_score=proposal.measured_score,
                    native_center_uv=(float(parameters[0]), float(parameters[1])),
                    native_orientation_radians=float(parameters[2]),
                    common_scale_refit_center_displacement_metres=0.0,
                    maximum_common_scale_refit_center_displacement_metres=(
                        settings.maximum_center_refit_displacement_metres()
                    ),
                    proposal_orientation_band_radians=(
                        proposal.orientation_band_radians
                    ),
                    proposal_residual_point_count_before_suppression=len(
                        state.residual
                    ),
                    proposal_residual_point_count_after_suppression=len(suppressed),
                )
                expanded.append(
                    _ProposalSearchState(
                        selected=(*state.selected, selected),
                        residual=suppressed,
                        residual_evidence_weights=suppressed_weights,
                        explained_evidence_fractions=(
                            *state.explained_evidence_fractions,
                            explained_evidence_fraction,
                        ),
                        orientation_band_indices=(
                            *state.orientation_band_indices,
                            tiled.orientation_band_index,
                        ),
                        center_tile_indices=(
                            *state.center_tile_indices,
                            tiled.center_tile_index,
                        ),
                    )
                )
                expanded_state_count += 1
        if candidate_validator is not None and depth == 0 and expanded:

            def validate_expanded_state(
                state: _ProposalSearchState,
            ) -> str | None:
                try:
                    candidate_validator(state.selected[-1])
                except ValueError as error:
                    return str(error)
                return None

            validation_worker_count = min(
                _MAXIMUM_COMPLETE_STATE_REFINEMENT_WORKERS,
                len(expanded),
            )
            with ThreadPoolExecutor(
                max_workers=validation_worker_count
            ) as validator_executor:
                validation_results = tuple(
                    validator_executor.map(validate_expanded_state, expanded)
                )
            validated_expanded: list[_ProposalSearchState] = []
            for state, validation_error in zip(
                expanded,
                validation_results,
                strict=True,
            ):
                if validation_error is not None:
                    rejection_reasons.append(
                        "candidate_fit_unreliable("
                        f"depth={depth},error={validation_error})"
                    )
                    continue
                validated_expanded.append(state)
            pruned_state_count += len(expanded) - len(validated_expanded)
            expanded = validated_expanded
        if not expanded:
            if depth == 0:
                rendered = ";".join(rejection_reasons)
                raise ValueError(
                    "Court-count inference found no reliable court proposal: "
                    f"rejections=[{rendered}]."
                )
            stopping_reason = ProposalSearchStopReason.NO_RELIABLE_PROPOSAL
            break
        expanded.sort(key=_proposal_state_sort_key)
        retained_states = expanded[: settings.maximum_retained_state_count]
        pruned_state_count += len(expanded) - len(retained_states)
        states = tuple(retained_states)
        frontiers.append(tuple(_proposal_frontier_snapshot(state) for state in states))
    else:
        best_state = min(states, key=_proposal_state_sort_key)
        if (
            float(np.sum(best_state.residual_evidence_weights))
            >= minimum_explained_evidence
        ):
            stopping_reason = ProposalSearchStopReason.MAXIMUM_CANDIDATE_COUNT_REACHED
        else:
            stopping_reason = ProposalSearchStopReason.RESIDUAL_EVIDENCE_BELOW_MINIMUM

    if stopping_reason is None:
        raise RuntimeError("Court-count inference ended without a stopping reason.")
    if not frontiers:
        raise RuntimeError("Court-count inference stopped without a positive frontier.")
    terminal_candidate_count = len(frontiers)

    complete_states: list[
        tuple[_ProposalFrontierSnapshot, float, float, float, int, float]
    ] = []
    feasible_complete_state_counts: list[int] = []
    for candidate_count, frontier in enumerate(frontiers, start=1):
        complete_frontier: list[
            tuple[_ProposalFrontierSnapshot, float, float, float, int, float]
        ] = []
        for snapshot in frontier:
            try:
                common_scale, maximum_deviation = _resolve_common_scale(
                    np.asarray(
                        [
                            item.native_nht_scene_units_per_metre
                            for item in snapshot.selected
                        ],
                        dtype=np.float64,
                    ),
                    maximum_relative_deviation=(
                        settings.common_scale_relative_tolerance
                    ),
                )
            except ValueError as error:
                rejection_reasons.append(
                    f"candidate_count={candidate_count}:scale_incompatible({error})"
                )
                continue
            explained_evidence = original_evidence_sum - snapshot.residual_evidence_sum
            explained_count = len(original_points) - snapshot.residual_point_count
            native_score_sum = float(
                sum(item.native_template_score for item in snapshot.selected)
            )
            complete_frontier.append(
                (
                    snapshot,
                    common_scale,
                    maximum_deviation,
                    explained_evidence,
                    explained_count,
                    native_score_sum,
                )
            )
        complete_frontier.sort(key=_complete_proposal_state_sort_key)
        feasible_complete_state_counts.append(len(complete_frontier))
        complete_states.extend(complete_frontier)

    if not complete_states:
        rendered = ";".join(rejection_reasons)
        raise ValueError(
            "Court-count inference retained no common-scale complete state: "
            f"remaining_states={sum(len(frontier) for frontier in frontiers)}, "
            f"rejections=[{rendered}]."
        )
    if complete_state_validator is not None:
        # Residual heatmaps contain projected false positives and markings that do
        # not form another court.  Once a whole-court validator is available,
        # infer the count from the largest independently identifiable complete
        # set instead of treating all residual mass as evidence for another
        # court.  Ranking remains deterministic within each candidate count.
        complete_states.sort(
            key=lambda value: (
                -len(value[0].selected),
                *_complete_proposal_state_sort_key(value),
            )
        )
    refinement_rejection_reasons: list[str] = []
    representative_rejection_by_candidate_count: dict[int, str] = {}
    refined_state: _RefinedCompleteState | None = None
    selected_complete_state_rank: int | None = None

    def refine_complete_state(
        value: tuple[_ProposalFrontierSnapshot, float, float, float, int, float],
    ) -> tuple[_RefinedCompleteState | None, str | None]:
        candidate_state = value[0]
        try:
            candidate_refined_state = _refine_complete_proposal_state(
                candidate_state,
                points=original_points,
                evidence_weights=original_weights,
                bounds=bounds,
                template=template,
                orientation_bands=orientation_bands,
                center_tiles=center_tiles,
                seed=seed,
                settings=settings,
            )
            refined_residual_evidence = float(
                np.sum(candidate_refined_state.residual_evidence_weights)
            )
            candidate_count = len(candidate_state.selected)
            terminal_no_proposal = (
                stopping_reason is ProposalSearchStopReason.NO_RELIABLE_PROPOSAL
                and candidate_count == terminal_candidate_count
            )
            if (
                complete_state_validator is None
                and refined_residual_evidence >= minimum_explained_evidence
                and not terminal_no_proposal
            ):
                raise ValueError(
                    "Refined complete state left enough weighted residual evidence "
                    "for another court: "
                    f"candidate_count={candidate_count},"
                    f"residual_fraction="
                    f"{refined_residual_evidence / original_evidence_sum:.6f},"
                    f"minimum={settings.minimum_explained_evidence_fraction:.6f}."
                )
            if complete_state_validator is not None:
                try:
                    complete_state_validator(
                        candidate_refined_state.hypotheses,
                        candidate_refined_state.common_scale,
                    )
                except ValueError as complete_state_error:
                    if candidate_validator is None:
                        raise
                    repaired_state, repair_rejections = _repair_one_lattice_outlier(
                        candidate_refined_state,
                        points=original_points,
                        evidence_weights=original_weights,
                        bounds=bounds,
                        settings=settings,
                        candidate_validator=candidate_validator,
                        complete_state_validator=complete_state_validator,
                    )
                    if repaired_state is None:
                        raise ValueError(
                            f"{complete_state_error} "
                            f"lattice_repair_rejections={list(repair_rejections)}."
                        ) from complete_state_error
                    candidate_refined_state = repaired_state
        except ValueError as error:
            return None, str(error)
        return candidate_refined_state, None

    worker_count = min(
        _MAXIMUM_COMPLETE_STATE_REFINEMENT_WORKERS,
        len(complete_states),
    )
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        for batch_start in range(0, len(complete_states), worker_count):
            batch = complete_states[batch_start : batch_start + worker_count]
            batch_results = tuple(executor.map(refine_complete_state, batch))
            for batch_offset, (candidate_refined_state, rejection_reason) in enumerate(
                batch_results
            ):
                rank = batch_start + batch_offset
                if candidate_refined_state is None:
                    if rejection_reason is None:
                        raise RuntimeError(
                            "Rejected complete state has no rejection reason."
                        )
                    refinement_rejection_reasons.append(
                        f"rank={rank}({rejection_reason})"
                    )
                    representative_rejection_by_candidate_count.setdefault(
                        len(batch[batch_offset][0].selected),
                        rejection_reason,
                    )
                    continue
                refined_state = candidate_refined_state
                selected_complete_state_rank = rank
                break
            if selected_complete_state_rank is not None:
                break
    if refined_state is None or selected_complete_state_rank is None:
        rendered = ";".join(refinement_rejection_reasons)
        maximum_prefix = (
            "Court-count inference reached maximum_candidate_count and "
            if stopping_reason
            is ProposalSearchStopReason.MAXIMUM_CANDIDATE_COUNT_REACHED
            else "Court-count inference "
        )
        raise ValueError(
            f"{maximum_prefix}rejected every common-scale complete state "
            "during refinement: "
            f"feasible_complete_states={len(complete_states)},"
            f"rejections=[{rendered}]."
        )
    if complete_state_validator is not None:
        _LOGGER.warning(
            "Whole-court selection accepted candidate_count=%d after ranked "
            "larger-state validation; representative_rejections=%s",
            len(refined_state.hypotheses),
            representative_rejection_by_candidate_count,
        )
    selected_complete_state_candidate_count = len(refined_state.hypotheses)

    refitted = refined_state.hypotheses
    common_scale = refined_state.common_scale
    maximum_deviation = refined_state.maximum_scale_deviation
    refined_explained_fractions = refined_state.explained_evidence_fractions
    original_residual = refined_state.residual
    original_residual_weights = refined_state.residual_evidence_weights
    selected_orientation_band_indices = refined_state.selected_orientation_band_indices
    selected_center_tile_indices = refined_state.selected_center_tile_indices
    native_score_sum = refined_state.native_score_sum
    explained_count = len(original_points) - len(original_residual)
    explained_evidence = original_evidence_sum - float(
        np.sum(original_residual_weights)
    )
    diagnostic_stopping_reason = (
        ProposalSearchStopReason.NO_ADDITIONAL_COMPLETE_COURT
        if complete_state_validator is not None
        else stopping_reason
    )
    proposal_search = ProposalSearchDiagnostics(
        score_model=(ProposalScoreModel.WEIGHTED_COVERAGE_FLOOR_GAUSSIAN_V1),
        orientation_band_count=len(orientation_bands),
        center_tile_count=len(center_tiles),
        maximum_center_tile_width_scene_units=maximum_tile_width,
        maximum_candidate_count=settings.maximum_candidate_count,
        maximum_retained_state_count=settings.maximum_retained_state_count,
        maximum_tile_state_count=resources.maximum_tile_state_count,
        maximum_residual_state_count=resources.maximum_residual_state_count,
        residual_state_count=residual_state_count,
        residual_tree_build_count=residual_tree_build_count,
        explored_tile_state_count=explored_tile_state_count,
        geometrically_impossible_tile_state_count=impossible_tile_state_count,
        feasible_proposal_count_before_deduplication=feasible_proposal_count,
        duplicate_proposal_count=duplicate_proposal_count,
        retained_proposal_count=retained_proposal_count,
        expanded_state_count=expanded_state_count,
        pruned_state_count=pruned_state_count,
        feasible_complete_state_count=len(complete_states),
        frontier_state_counts=tuple(len(frontier) for frontier in frontiers),
        feasible_complete_state_counts=tuple(feasible_complete_state_counts),
        refinement_attempt_count=selected_complete_state_rank + 1,
        refinement_rejected_state_count=selected_complete_state_rank,
        selected_complete_state_rank=selected_complete_state_rank,
        selected_complete_state_candidate_count=(
            selected_complete_state_candidate_count
        ),
        inferred_candidate_count=len(refitted),
        stopping_reason=diagnostic_stopping_reason,
        minimum_explained_evidence_fraction=(
            settings.minimum_explained_evidence_fraction
        ),
        selected_orientation_band_indices=selected_orientation_band_indices,
        selected_center_tile_indices=selected_center_tile_indices,
        selected_candidate_explained_evidence_fractions=tuple(
            refined_explained_fractions
        ),
        original_point_count=len(original_points),
        selected_residual_point_count=len(original_residual),
        selected_explained_point_count=explained_count,
        original_evidence_sum=original_evidence_sum,
        selected_residual_evidence_sum=float(np.sum(original_residual_weights)),
        selected_explained_evidence_sum=explained_evidence,
        selected_explained_evidence_fraction=(
            explained_evidence / original_evidence_sum
        ),
        selected_native_score_sum=native_score_sum,
    )
    fit_trace = _CourtFitTrace(
        selected_proposals=refined_state.selected_proposals,
        native_refined=refined_state.native_refined,
        common_scale_refitted=refitted,
        orientation_band_indices=selected_orientation_band_indices,
        center_tile_indices=selected_center_tile_indices,
    )
    return refitted, common_scale, maximum_deviation, proposal_search, fit_trace
