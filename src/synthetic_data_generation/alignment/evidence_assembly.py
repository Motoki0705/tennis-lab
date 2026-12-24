"""Assemble typed alignment evidence and its trace from one measured selection."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from src.synthetic_data_generation.alignment.candidate_evidence import (
    _assign_candidate_evidence,
    _candidate_evidence,
)
from src.synthetic_data_generation.alignment.contracts import (
    AlignmentAcceptancePolicy,
    AlignmentEvaluationDiagnostics,
    AlignmentEvaluationOutcome,
    AlignmentEvaluationPolicy,
    AlignmentEvidence,
    AlignmentEvidenceDiagnostics,
    AlignmentPartitions,
    AlignmentTrace,
    AlignmentTraceCandidateState,
    AlignmentTracePhase,
    AlignmentTraceStep,
    CameraLineDiagnostics,
    CandidateEvidence,
    CandidateScaleDiagnostics,
    FixedCameraSelectionDiagnostics,
    GroundPlaneFrame,
    LineInferenceDeterminismDiagnostics,
    MeasuredCameraLines,
    MetricSceneAdapter,
)
from src.synthetic_data_generation.alignment.court_search.hypotheses import (
    _CourtFitTrace,
    _CourtHypothesis,
)
from src.synthetic_data_generation.alignment.court_search.proposal_search import (
    _fit_court_hypotheses,
)
from src.synthetic_data_generation.alignment.fit_reliability import (
    _fit_reliable_hypothesis_indices,
    _retain_fit_reliable_hypotheses,
)
from src.synthetic_data_generation.alignment.fitting import fit_rigid_transform
from src.synthetic_data_generation.alignment.ground_plane import _GroundPlane
from src.synthetic_data_generation.alignment.heatmaps import weighted_projection_samples
from src.synthetic_data_generation.alignment.line_inputs import AlignmentLineInputBatch
from src.synthetic_data_generation.alignment.line_projection import (
    _fit_alignment_line_heatmaps,
    _ProjectedLineEvidence,
    _projection_bounds,
)
from src.synthetic_data_generation.alignment.settings import AlignmentEvidenceSettings
from src.synthetic_data_generation.reconstruction.scene_export import (
    StandardSceneExport,
)
from src.synthetic_data_generation.scene_contract import SceneCamera


def _alignment_evidence_for_fixed_selection(
    *,
    scene: StandardSceneExport,
    plane: _GroundPlane,
    fit_cameras: tuple[SceneCamera, ...],
    holdout_cameras: tuple[SceneCamera, ...],
    probabilities: Mapping[str, NDArray[np.float32]],
    line_inputs: AlignmentLineInputBatch,
    projected_by_camera: Mapping[str, _ProjectedLineEvidence],
    settings: AlignmentEvidenceSettings,
    policy: AlignmentAcceptancePolicy,
    selection: FixedCameraSelectionDiagnostics,
    determinism: LineInferenceDeterminismDiagnostics,
) -> AlignmentEvidence:
    """Build evidence from the one already measured immutable prefix."""
    excluded_cameras = selection.excluded_cameras
    camera_order = fit_cameras + holdout_cameras
    observable_projected_by_camera = {
        camera.camera_id: projected_by_camera[camera.camera_id]
        for camera in camera_order
    }
    fit_heatmaps = _fit_alignment_line_heatmaps(
        camera_prefix=camera_order,
        probabilities=probabilities,
        line_inputs=line_inputs,
        projected_by_camera=observable_projected_by_camera,
        plane=plane,
        settings=settings.projection,
        aggregate_camera_ids=tuple(camera.camera_id for camera in fit_cameras),
    )
    fit_points_uv, fit_evidence_weights = weighted_projection_samples(fit_heatmaps)

    def require_fit_reliable_complete_state(
        hypotheses: tuple[_CourtHypothesis, ...],
        common_scale: float,
    ) -> None:
        reliable_indices, _transforms, rejection_reasons = (
            _fit_reliable_hypothesis_indices(
                hypotheses,
                common_scale=common_scale,
                plane=plane,
                fit_cameras=fit_cameras,
                projected_by_camera=observable_projected_by_camera,
                settings=settings,
                policy=policy,
            )
        )
        if len(reliable_indices) != len(hypotheses):
            geometry = [
                {
                    "candidate_id": item.candidate_id,
                    "center_uv": item.center_uv,
                    "orientation_radians": item.orientation_radians,
                    "native_scale": item.native_nht_scene_units_per_metre,
                    "common_scale": item.nht_scene_units_per_metre,
                }
                for item in hypotheses
            ]
            raise ValueError(
                "Complete proposal state contains fit-unreliable courts: "
                f"reliable={len(reliable_indices)}/{len(hypotheses)},"
                f"geometry={geometry},rejections={list(rejection_reasons)}."
            )

    def require_fit_reliable_candidate(hypothesis: _CourtHypothesis) -> None:
        reliable_indices, _transforms, rejection_reasons = (
            _fit_reliable_hypothesis_indices(
                (hypothesis,),
                common_scale=hypothesis.nht_scene_units_per_metre,
                plane=plane,
                fit_cameras=fit_cameras,
                projected_by_camera=observable_projected_by_camera,
                settings=settings,
                policy=policy,
            )
        )
        if reliable_indices != (0,):
            raise ValueError(
                "Candidate is not an independently identifiable complete court: "
                f"center_uv={hypothesis.center_uv},"
                f"orientation_radians={hypothesis.orientation_radians:.9g},"
                f"scale={hypothesis.nht_scene_units_per_metre:.9g},"
                f"rejections={list(rejection_reasons)}."
            )

    hypotheses, common_scale, maximum_deviation, proposal_search, fit_trace = (
        _fit_court_hypotheses(
            fit_points_uv,
            evidence_weights=fit_evidence_weights,
            bounds=plane.support_uv_bounds,
            seed=settings.seed,
            settings=settings.candidate_fit,
            candidate_validator=require_fit_reliable_candidate,
            complete_state_validator=require_fit_reliable_complete_state,
        )
    )
    hypotheses, common_scale, maximum_deviation, proposal_search, fit_trace = (
        _retain_fit_reliable_hypotheses(
            hypotheses,
            fit_trace=fit_trace,
            common_scale=common_scale,
            maximum_deviation=maximum_deviation,
            proposal_search=proposal_search,
            fit_points_uv=fit_points_uv,
            evidence_weights=fit_evidence_weights,
            bounds=plane.support_uv_bounds,
            seed=settings.seed,
            plane=plane,
            fit_cameras=fit_cameras,
            projected_by_camera=observable_projected_by_camera,
            settings=settings,
            policy=policy,
        )
    )
    nht_from_metric = np.eye(4, dtype=np.float64)
    nht_from_metric[:3, :3] *= common_scale
    metric_adapter = MetricSceneAdapter.from_nht_scene_from_metric_scene(
        nht_from_metric
    )
    ground_plane_frame = GroundPlaneFrame.from_nht_frame(
        metric_adapter=metric_adapter,
        origin_nht_scene=plane.origin,
        basis_u_nht_scene=plane.basis_u,
        basis_v_nht_scene=plane.basis_v,
        normal_nht_scene=plane.normal,
        bounds_uv_nht_scene=_projection_bounds(
            plane,
            settings=settings.projection,
        ),
    )
    assigned_by_candidate = _assign_candidate_evidence(
        hypotheses,
        plane=plane,
        projected_by_camera=observable_projected_by_camera,
        settings=settings.candidate_fit,
    )
    candidates = tuple(
        _candidate_evidence(
            hypothesis,
            plane=plane,
            metric_adapter=metric_adapter,
            fit_cameras=fit_cameras,
            holdout_cameras=holdout_cameras,
            assigned_by_camera=assigned_by_candidate[hypothesis.candidate_id],
            settings=settings,
        )
        for hypothesis in hypotheses
    )
    alignment_trace = _alignment_trace(
        fit_trace,
        candidates=candidates,
        ground_plane_frame=ground_plane_frame,
        common_scale=common_scale,
    )
    diagnostics = AlignmentEvidenceDiagnostics(
        cameras=tuple(
            CameraLineDiagnostics(
                camera_id=camera.camera_id,
                selected_line_pixel_count=projected_by_camera[
                    camera.camera_id
                ].selected_line_pixel_count,
                projected_line_point_count=len(
                    projected_by_camera[camera.camera_id].points_nht_scene
                ),
            )
            for camera in camera_order
        ),
        candidate_scales=tuple(
            CandidateScaleDiagnostics(
                candidate_id=hypothesis.candidate_id,
                nht_scene_units_per_metre=(hypothesis.native_nht_scene_units_per_metre),
                template_score=hypothesis.native_template_score,
                common_scale_refit_template_score=hypothesis.template_score,
                common_scale_refit_center_uv_metres=(
                    hypothesis.center_uv[0] / common_scale,
                    hypothesis.center_uv[1] / common_scale,
                ),
                common_scale_refit_orientation_radians=(hypothesis.orientation_radians),
                common_scale_refit_center_displacement_metres=(
                    hypothesis.common_scale_refit_center_displacement_metres
                ),
                maximum_common_scale_refit_center_displacement_metres=(
                    hypothesis.maximum_common_scale_refit_center_displacement_metres
                ),
                proposal_orientation_band_minimum_radians=(
                    hypothesis.proposal_orientation_band_radians[0]
                ),
                proposal_orientation_band_maximum_radians=(
                    hypothesis.proposal_orientation_band_radians[1]
                ),
                proposal_residual_point_count_before_suppression=(
                    hypothesis.proposal_residual_point_count_before_suppression
                ),
                proposal_residual_point_count_after_suppression=(
                    hypothesis.proposal_residual_point_count_after_suppression
                ),
                native_center_uv_metres=(
                    hypothesis.native_center_uv[0] / common_scale,
                    hypothesis.native_center_uv[1] / common_scale,
                ),
                native_orientation_radians=hypothesis.native_orientation_radians,
            )
            for hypothesis in hypotheses
        ),
        common_nht_scene_units_per_metre=(metric_adapter.nht_scene_units_per_metre),
        maximum_relative_scale_deviation=maximum_deviation,
        selection=selection,
        evaluation=AlignmentEvaluationDiagnostics(
            policy=(AlignmentEvaluationPolicy.FIT_SELECT_ONCE_HOLDOUT_EVALUATE_ONCE_V1),
            evaluation_index=0,
            fit_camera_ids=tuple(camera.camera_id for camera in fit_cameras),
            holdout_camera_ids=tuple(camera.camera_id for camera in holdout_cameras),
            candidate_ids=tuple(item.candidate_id for item in hypotheses),
            fit_evaluation_count=1,
            holdout_evaluation_count=1,
            outcome=AlignmentEvaluationOutcome.FULL_VALIDATION_PASS,
        ),
        determinism=determinism,
        proposal_search=proposal_search,
        excluded_cameras=excluded_cameras,
        ground_plane_frame=ground_plane_frame,
        alignment_trace=alignment_trace,
        lattice_assisted_candidate_ids=tuple(
            hypothesis.candidate_id
            for hypothesis in hypotheses
            if hypothesis.lattice_assisted_boundary
        ),
    )
    return AlignmentEvidence(
        partitions=AlignmentPartitions(
            fit_camera_ids=tuple(camera.camera_id for camera in fit_cameras),
            holdout_camera_ids=tuple(camera.camera_id for camera in holdout_cameras),
        ),
        candidates=candidates,
        measured_camera_lines=tuple(
            MeasuredCameraLines(
                camera_id=camera.camera_id,
                points_nht_scene=projected_by_camera[camera.camera_id].points_nht_scene,
            )
            for camera in camera_order
        ),
        complex_points_scene=metric_adapter.metric_from_nht_points(
            np.asarray(scene.points_scene[:, :3], dtype=np.float64)
        ),
        primary_candidate_id=hypotheses[0].candidate_id,
        metric_adapter=metric_adapter,
        diagnostics=diagnostics,
        whole_court_settings=settings.candidate_fit.whole_court_evidence(
            required_court_count=len(hypotheses),
            minimum_matches_per_offset_level=(
                settings.correspondences.minimum_correspondences_per_camera
            ),
        ),
    )


def _alignment_trace(
    trace: _CourtFitTrace,
    *,
    candidates: tuple[CandidateEvidence, ...],
    ground_plane_frame: GroundPlaneFrame,
    common_scale: float,
) -> AlignmentTrace:
    """Convert optimizer snapshots to metric UV after all ranking is complete."""
    candidate_ids = tuple(item.candidate_id for item in candidates)
    if not (
        len(candidate_ids)
        == len(trace.selected_proposals)
        == len(trace.native_refined)
        == len(trace.common_scale_refitted)
        == len(trace.orientation_band_indices)
        == len(trace.center_tile_indices)
    ):
        raise RuntimeError("Alignment trace snapshots lost candidate correspondence.")

    def hypothesis_states(
        hypotheses: tuple[_CourtHypothesis, ...],
    ) -> tuple[AlignmentTraceCandidateState, ...]:
        return tuple(
            AlignmentTraceCandidateState(
                candidate_id=candidate_id,
                center_uv_metres=(
                    hypothesis.center_uv[0] / common_scale,
                    hypothesis.center_uv[1] / common_scale,
                ),
                orientation_radians=hypothesis.orientation_radians,
                nht_scene_units_per_metre=(hypothesis.nht_scene_units_per_metre),
                template_score=hypothesis.template_score,
                orientation_band_index=trace.orientation_band_indices[index],
                center_tile_index=trace.center_tile_indices[index],
                residual_point_count_before_suppression=(
                    hypothesis.proposal_residual_point_count_before_suppression
                ),
                residual_point_count_after_suppression=(
                    hypothesis.proposal_residual_point_count_after_suppression
                ),
            )
            for index, (candidate_id, hypothesis) in enumerate(
                zip(candidate_ids, hypotheses, strict=True)
            )
        )

    common_refit_states = hypothesis_states(trace.common_scale_refitted)
    basis_u = np.asarray(ground_plane_frame.basis_u_metric_scene, dtype=np.float64)
    basis_v = np.asarray(ground_plane_frame.basis_v_metric_scene, dtype=np.float64)
    final_states: list[AlignmentTraceCandidateState] = []
    for index, (candidate, refit_state) in enumerate(
        zip(candidates, common_refit_states, strict=True)
    ):
        final_transform = fit_rigid_transform(candidate.fit).matrix()
        center_uv = ground_plane_frame.to_uv(final_transform[None, :3, 3])[0]
        court_x = final_transform[:3, 0]
        final_states.append(
            AlignmentTraceCandidateState(
                candidate_id=candidate.candidate_id,
                center_uv_metres=(float(center_uv[0]), float(center_uv[1])),
                orientation_radians=math.atan2(
                    float(court_x @ basis_v),
                    float(court_x @ basis_u),
                ),
                nht_scene_units_per_metre=common_scale,
                template_score=refit_state.template_score,
                orientation_band_index=trace.orientation_band_indices[index],
                center_tile_index=trace.center_tile_indices[index],
                residual_point_count_before_suppression=(
                    refit_state.residual_point_count_before_suppression
                ),
                residual_point_count_after_suppression=(
                    refit_state.residual_point_count_after_suppression
                ),
            )
        )
    phase_states = (
        (
            AlignmentTracePhase.PROPOSAL_SELECTION,
            hypothesis_states(trace.selected_proposals),
        ),
        (
            AlignmentTracePhase.NATIVE_REFINEMENT,
            hypothesis_states(trace.native_refined),
        ),
        (AlignmentTracePhase.COMMON_SCALE_REFIT, common_refit_states),
        (AlignmentTracePhase.FINAL_ALIGNMENT, tuple(final_states)),
    )
    return AlignmentTrace(
        final_candidate_ids=candidate_ids,
        steps=tuple(
            AlignmentTraceStep(
                step_index=index,
                phase=phase,
                candidates=states,
                score_sum=math.fsum(item.template_score for item in states),
            )
            for index, (phase, states) in enumerate(phase_states)
        ),
    )
