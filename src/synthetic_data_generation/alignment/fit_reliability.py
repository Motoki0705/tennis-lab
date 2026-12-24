"""Reject fitted courts that fit cameras alone cannot identify reliably."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from src.synthetic_data_generation.alignment.candidate_evidence import (
    _assign_candidate_evidence,
    _candidate_correspondences,
)
from src.synthetic_data_generation.alignment.contracts import (
    AlignmentAcceptancePolicy,
    AlignmentStatus,
    MetricSceneAdapter,
    ProposalSearchDiagnostics,
)
from src.synthetic_data_generation.alignment.court_search.common_scale import (
    _common_scale_refit_retained_hypotheses,
)
from src.synthetic_data_generation.alignment.court_search.hypotheses import (
    _CourtFitTrace,
    _CourtHypothesis,
    _rename_hypothesis,
)
from src.synthetic_data_generation.alignment.court_search.residual_evidence import (
    _bounded_fit_evidence,
    _proposal_explanation_for_hypotheses,
)
from src.synthetic_data_generation.alignment.evaluation import evaluate_partition
from src.synthetic_data_generation.alignment.fitting import fit_rigid_transform
from src.synthetic_data_generation.alignment.ground_plane import _GroundPlane
from src.synthetic_data_generation.alignment.line_projection import (
    _ProjectedLineEvidence,
)
from src.synthetic_data_generation.alignment.settings import (
    AlignmentEvidenceSettings,
    CourtCandidateFitSettings,
)
from src.synthetic_data_generation.alignment.whole_court import (
    CourtIdentifiabilityMetrics,
    evaluate_boundary_lattice_identifiability,
    evaluate_court_identifiability,
    evaluate_court_topology,
    transform_template_2d,
)
from src.synthetic_data_generation.scene_contract import RigidTransform, SceneCamera
from src.utils.schema.court import HALF_DOUBLES_WIDTH, HALF_LENGTH


def _fit_reliable_hypothesis_indices(
    hypotheses: tuple[_CourtHypothesis, ...],
    *,
    common_scale: float,
    plane: _GroundPlane,
    fit_cameras: tuple[SceneCamera, ...],
    projected_by_camera: Mapping[str, _ProjectedLineEvidence],
    settings: AlignmentEvidenceSettings,
    policy: AlignmentAcceptancePolicy,
) -> tuple[tuple[int, ...], tuple[RigidTransform, ...], tuple[str, ...]]:
    """Gate court-count candidates with fit correspondences only."""
    metric_adapter = MetricSceneAdapter.from_nht_scene_from_metric_scene(
        np.diag((common_scale, common_scale, common_scale, 1.0))
    )
    fit_projection = {
        camera.camera_id: projected_by_camera[camera.camera_id]
        for camera in fit_cameras
    }
    assigned = _assign_candidate_evidence(
        hypotheses,
        plane=plane,
        projected_by_camera=fit_projection,
        settings=settings.candidate_fit,
    )
    whole_settings = settings.candidate_fit.whole_court_evidence(
        required_court_count=len(hypotheses),
        minimum_matches_per_offset_level=(
            settings.correspondences.minimum_correspondences_per_camera
        ),
    )
    retained_indices: list[int] = []
    retained_transforms: list[RigidTransform] = []
    rejection_reasons: list[str] = []
    assistance_candidates: dict[
        int, tuple[RigidTransform, CourtIdentifiabilityMetrics, tuple[str, ...]]
    ] = {}
    for index, hypothesis in enumerate(hypotheses):
        try:
            fit_correspondences = _candidate_correspondences(
                hypothesis,
                plane=plane,
                metric_adapter=metric_adapter,
                cameras=fit_cameras,
                assigned_by_camera=assigned[hypothesis.candidate_id],
                settings=settings,
            )
            scene_from_court = fit_rigid_transform(fit_correspondences)
            fit_assessment = evaluate_partition(
                fit_correspondences,
                scene_from_court=scene_from_court,
                thresholds=policy.fit,
            )
            identifiability_metrics = evaluate_court_identifiability(
                fit_correspondences,
                minimum_camera_count=policy.fit.minimum_camera_count,
                settings=whole_settings,
            )
            identifiability = identifiability_metrics.to_dict(
                minimum_camera_count=policy.fit.minimum_camera_count,
                settings=whole_settings,
            )
        except ValueError as error:
            rejection_reasons.append(
                f"{hypothesis.candidate_id}:fit_evidence_error("
                f"{type(error).__name__}:{error})"
            )
            continue
        reasons: list[str] = []
        if fit_assessment.status is not AlignmentStatus.ACCEPTED:
            reasons.append("fit_partition_rejected")
        if identifiability["accepted"] is not True:
            reasons.append(
                "semantic_identifiability_rejected("
                f"{_identifiability_rejection_details(identifiability)})"
            )
        if reasons:
            if (
                hypothesis.lattice_assisted_boundary
                and fit_assessment.status is AlignmentStatus.ACCEPTED
            ):
                assistance_candidates[index] = (
                    scene_from_court,
                    identifiability_metrics,
                    tuple(reasons),
                )
            else:
                rejection_reasons.append(
                    f"{hypothesis.candidate_id}:{'+'.join(reasons)}"
                )
            continue
        retained_indices.append(index)
        retained_transforms.append(scene_from_court)
    for index, (
        transform,
        assisted_identifiability,
        assisted_reasons,
    ) in assistance_candidates.items():
        if _boundary_lattice_hypothesis_is_supported(
            hypotheses,
            candidate_index=index,
            reliable_indices=tuple(retained_indices),
            identifiability=assisted_identifiability,
            plane=plane,
            settings=settings.candidate_fit,
            minimum_camera_count=policy.fit.minimum_camera_count,
        ):
            retained_indices.append(index)
            retained_transforms.append(transform)
        else:
            rejection_reasons.append(
                f"{hypotheses[index].candidate_id}:{'+'.join(assisted_reasons)}+"
                "boundary_lattice_assistance_rejected"
            )
    ordered = sorted(
        zip(retained_indices, retained_transforms, strict=True),
        key=lambda item: item[0],
    )
    return (
        tuple(index for index, _transform in ordered),
        tuple(transform for _index, transform in ordered),
        tuple(rejection_reasons),
    )


def _boundary_lattice_hypothesis_is_supported(
    hypotheses: tuple[_CourtHypothesis, ...],
    *,
    candidate_index: int,
    reliable_indices: tuple[int, ...],
    identifiability: CourtIdentifiabilityMetrics,
    plane: _GroundPlane,
    settings: CourtCandidateFitSettings,
    minimum_camera_count: int,
) -> bool:
    """Accept only a positive boundary half-court on a strict two-court lattice."""
    if len(reliable_indices) < 2:
        return False
    candidate = hypotheses[candidate_index]
    assistance = evaluate_boundary_lattice_identifiability(
        identifiability,
        minimum_camera_count=minimum_camera_count,
    )
    if assistance["accepted"] is not True:
        return False
    maximum_lattice_error = (
        settings.maximum_center_refit_displacement_metres()
        * candidate.nht_scene_units_per_metre
    )
    candidate_center = np.asarray(candidate.center_uv, dtype=np.float64)
    lattice_supported = any(
        float(
            np.linalg.norm(
                candidate_center
                - (
                    2.0 * np.asarray(hypotheses[first].center_uv, dtype=np.float64)
                    - np.asarray(hypotheses[second].center_uv, dtype=np.float64)
                )
            )
        )
        <= maximum_lattice_error
        for first in reliable_indices
        for second in reliable_indices
        if first != second
    )
    if not lattice_supported:
        return False
    corners = np.asarray(
        (
            (-HALF_DOUBLES_WIDTH, -HALF_LENGTH),
            (HALF_DOUBLES_WIDTH, -HALF_LENGTH),
            (HALF_DOUBLES_WIDTH, HALF_LENGTH),
            (-HALF_DOUBLES_WIDTH, HALF_LENGTH),
        ),
        dtype=np.float64,
    )
    transformed = transform_template_2d(
        corners,
        (
            candidate.center_uv[0],
            candidate.center_uv[1],
            candidate.orientation_radians,
            candidate.nht_scene_units_per_metre,
        ),
    )
    u_min, u_max, v_min, v_max = plane.support_uv_bounds
    return bool(
        np.any(transformed[:, 0] < u_min)
        or np.any(transformed[:, 0] > u_max)
        or np.any(transformed[:, 1] < v_min)
        or np.any(transformed[:, 1] > v_max)
    )


def _identifiability_rejection_details(
    identifiability: Mapping[str, Any],
) -> dict[str, object]:
    """Render compact positive-evidence failures for ranked-state backtracking."""
    details: dict[str, object] = {}
    for family_name in ("longitudinal", "transverse"):
        family = cast(Mapping[str, Any], identifiability[family_name])
        pair = cast(Mapping[str, Any], family["qualifying_anchor_secondary_pair"])
        levels = cast(Sequence[Mapping[str, Any]], family["offset_levels"])
        details[family_name] = {
            "accepted": family["accepted"],
            "family_camera_count": len(cast(Sequence[str], family["camera_ids"])),
            "supported_offsets": [
                level["offset_metres"] for level in levels if level["supported"]
            ],
            "anchor_offsets": [
                level["offset_metres"] for level in levels if level["anchor_eligible"]
            ],
            "secondary_offsets": [
                level["offset_metres"]
                for level in levels
                if level["secondary_eligible"]
            ],
            "best_pair": {
                "anchor_offset_metres": pair["anchor_offset_metres"],
                "secondary_offset_metres": pair["secondary_offset_metres"],
                "offset_separation_metres": pair["offset_separation_metres"],
                "camera_count": len(cast(Sequence[str], pair["camera_ids"])),
                "rejection_reasons": pair["rejection_reasons"],
            },
        }
    return details


def _proposal_search_after_fit_reliability(
    proposal_search: ProposalSearchDiagnostics,
    hypotheses: tuple[_CourtHypothesis, ...],
    *,
    source_indices: tuple[int, ...],
    fit_points_uv: NDArray[np.float64],
    evidence_weights: NDArray[np.float64],
    seed: int,
    settings: CourtCandidateFitSettings,
) -> ProposalSearchDiagnostics:
    """Rebuild selected-branch diagnostics after rejecting fit-unreliable courts."""
    points, weights = _bounded_fit_evidence(
        fit_points_uv,
        evidence_weights=evidence_weights,
        seed=seed,
        settings=settings,
    )
    depth_order = tuple(
        sorted(
            range(len(hypotheses)),
            key=lambda index: (
                -hypotheses[index].proposal_residual_point_count_before_suppression,
                source_indices[index],
            ),
        )
    )
    ordered = tuple(hypotheses[index] for index in depth_order)
    depth_fractions, residual, residual_weights = _proposal_explanation_for_hypotheses(
        ordered,
        points=points,
        evidence_weights=weights,
        settings=settings,
    )
    fractions = [0.0] * len(hypotheses)
    for depth_index, candidate_index in enumerate(depth_order):
        fractions[candidate_index] = depth_fractions[depth_index]
    original_evidence_sum = float(np.sum(weights))
    residual_evidence_sum = float(np.sum(residual_weights))
    explained_evidence_sum = original_evidence_sum - residual_evidence_sum
    return replace(
        proposal_search,
        inferred_candidate_count=len(hypotheses),
        selected_orientation_band_indices=tuple(
            proposal_search.selected_orientation_band_indices[index]
            for index in source_indices
        ),
        selected_center_tile_indices=tuple(
            proposal_search.selected_center_tile_indices[index]
            for index in source_indices
        ),
        selected_candidate_explained_evidence_fractions=tuple(fractions),
        original_point_count=len(points),
        selected_residual_point_count=len(residual),
        selected_explained_point_count=len(points) - len(residual),
        original_evidence_sum=original_evidence_sum,
        selected_residual_evidence_sum=residual_evidence_sum,
        selected_explained_evidence_sum=explained_evidence_sum,
        selected_explained_evidence_fraction=(
            explained_evidence_sum / original_evidence_sum
        ),
        selected_native_score_sum=float(
            sum(item.native_template_score for item in hypotheses)
        ),
    )


def _retain_fit_reliable_hypotheses(
    hypotheses: tuple[_CourtHypothesis, ...],
    *,
    fit_trace: _CourtFitTrace,
    common_scale: float,
    maximum_deviation: float,
    proposal_search: ProposalSearchDiagnostics,
    fit_points_uv: NDArray[np.float64],
    evidence_weights: NDArray[np.float64],
    bounds: tuple[float, float, float, float],
    seed: int,
    plane: _GroundPlane,
    fit_cameras: tuple[SceneCamera, ...],
    projected_by_camera: Mapping[str, _ProjectedLineEvidence],
    settings: AlignmentEvidenceSettings,
    policy: AlignmentAcceptancePolicy,
) -> tuple[
    tuple[_CourtHypothesis, ...],
    float,
    float,
    ProposalSearchDiagnostics,
    _CourtFitTrace,
]:
    """Finalize court count without ever consulting holdout observations."""
    if not (
        len(hypotheses)
        == len(fit_trace.selected_proposals)
        == len(fit_trace.native_refined)
        == len(fit_trace.common_scale_refitted)
    ):
        raise RuntimeError(
            "Fit trace lost correspondence before reliability filtering."
        )
    retained = hypotheses
    source_indices = tuple(range(len(hypotheses)))
    search = proposal_search
    for _iteration in range(len(hypotheses) + 1):
        reliable_indices, transforms, rejection_reasons = (
            _fit_reliable_hypothesis_indices(
                retained,
                common_scale=common_scale,
                plane=plane,
                fit_cameras=fit_cameras,
                projected_by_camera=projected_by_camera,
                settings=settings,
                policy=policy,
            )
        )
        if not reliable_indices:
            raise ValueError(
                "Fit-only court-count inference rejected every proposed court: "
                f"rejections={list(rejection_reasons)}."
            )
        if len(reliable_indices) == len(retained):
            whole_settings = settings.candidate_fit.whole_court_evidence(
                required_court_count=len(retained),
                minimum_matches_per_offset_level=(
                    settings.correspondences.minimum_correspondences_per_camera
                ),
            )
            topology = evaluate_court_topology(
                tuple(
                    (hypothesis.candidate_id, transform)
                    for hypothesis, transform in zip(
                        retained,
                        transforms,
                        strict=True,
                    )
                )
            )
            rejected_topology = tuple(
                item.to_dict(settings=whole_settings)
                for item in topology
                if not all(item.threshold_checks(whole_settings).values())
            )
            if rejected_topology:
                raise ValueError(
                    "Fit-only court-count inference produced invalid court topology: "
                    f"rejections={list(rejected_topology)}."
                )
            retained_trace = _CourtFitTrace(
                selected_proposals=tuple(
                    _rename_hypothesis(
                        fit_trace.selected_proposals[source_index],
                        candidate_id=hypothesis.candidate_id,
                    )
                    for hypothesis, source_index in zip(
                        retained,
                        source_indices,
                        strict=True,
                    )
                ),
                native_refined=tuple(
                    _rename_hypothesis(
                        fit_trace.native_refined[source_index],
                        candidate_id=hypothesis.candidate_id,
                    )
                    for hypothesis, source_index in zip(
                        retained,
                        source_indices,
                        strict=True,
                    )
                ),
                common_scale_refitted=retained,
                orientation_band_indices=search.selected_orientation_band_indices,
                center_tile_indices=search.selected_center_tile_indices,
            )
            return (
                retained,
                common_scale,
                maximum_deviation,
                search,
                retained_trace,
            )

        selected_source_indices = tuple(
            source_indices[index] for index in reliable_indices
        )
        selected_hypotheses = tuple(retained[index] for index in reliable_indices)
        points, weights = _bounded_fit_evidence(
            fit_points_uv,
            evidence_weights=evidence_weights,
            seed=seed,
            settings=settings.candidate_fit,
        )
        retained, common_scale, maximum_deviation, sort_order = (
            _common_scale_refit_retained_hypotheses(
                selected_hypotheses,
                points=points,
                evidence_weights=weights,
                bounds=bounds,
                seed=seed,
                settings=settings.candidate_fit,
            )
        )
        source_indices = tuple(selected_source_indices[index] for index in sort_order)
        search = _proposal_search_after_fit_reliability(
            proposal_search,
            retained,
            source_indices=source_indices,
            fit_points_uv=fit_points_uv,
            evidence_weights=evidence_weights,
            seed=seed,
            settings=settings.candidate_fit,
        )
    raise RuntimeError("Fit-only court-count inference did not converge.")
