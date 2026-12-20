"""Tests for fixed-path output, projection, binding, and stage validation."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.synthetic_data_generation.alignment.contracts import (
    AlignmentAcceptancePolicy,
    AlignmentEvidence,
    CandidateEvidence,
    CorrespondenceSet,
    EvaluatedAlignment,
    FixedCameraSelectionDiagnostics,
)
from src.synthetic_data_generation.alignment.fitting import fit_alignment
from src.synthetic_data_generation.alignment.settings import WholeCourtEvidenceSettings
from src.synthetic_data_generation.alignment.validation import (
    load_alignment_evidence,
    validate_alignment_outputs,
    validate_court_transform_binding,
    validate_projection_equivalence,
    write_alignment_outputs,
)
from src.synthetic_data_generation.alignment.whole_court import (
    sample_court_line_template,
)
from src.synthetic_data_generation.scene_contract import RigidTransform
from src.utils.schema.court import HALF_DOUBLES_WIDTH, HALF_LENGTH
from tests.support.synthetic_data_generation.alignment_cases.validation_fixtures import (
    _line_heatmaps,
)


def test_ground_line_archive_rejects_wrong_dtype(
    tmp_path: Path,
    alignment_evidence: AlignmentEvidence,
    alignment_policy: AlignmentAcceptancePolicy,
) -> None:
    result = fit_alignment(alignment_evidence, policy=alignment_policy)
    staging = tmp_path / "alignment" / "staging"
    staging.mkdir(parents=True)
    write_alignment_outputs(
        staging,
        evidence=alignment_evidence,
        result=result,
        heatmaps=_line_heatmaps(alignment_evidence),
    )
    archive_path = staging / "ground-line-map.npz"
    with np.load(archive_path, allow_pickle=False) as loaded:
        arrays = {name: np.asarray(loaded[name]) for name in loaded.files}
    arrays["fit_points_scene"] = arrays["fit_points_scene"].astype(np.float32)
    np.savez_compressed(archive_path, **arrays)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="dtype float64"):
        validate_alignment_outputs(staging)


def test_evaluated_alignment_rejects_heatmap_plane_binding_drift(
    alignment_evidence: AlignmentEvidence,
    alignment_policy: AlignmentAcceptancePolicy,
) -> None:
    heatmaps = _line_heatmaps(alignment_evidence)
    drifted = replace(
        heatmaps,
        bounds_uv=(
            heatmaps.bounds_uv[0] - 1.0,
            heatmaps.bounds_uv[1],
            heatmaps.bounds_uv[2],
            heatmaps.bounds_uv[3],
        ),
    )

    with pytest.raises(ValueError, match="ground-plane bounds"):
        EvaluatedAlignment(
            evidence=alignment_evidence,
            result=fit_alignment(alignment_evidence, policy=alignment_policy),
            heatmaps=drifted,
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("missing-plane", "archive keys do not match"),
        ("reordered-trace", "reordered"),
        ("nonorthonormal-plane", "orthonormal"),
        ("foreign-plane", "disagrees with the metric ground plane"),
    ),
)
def test_ground_line_archive_rejects_missing_or_mismatched_alignment_diagnostics(
    tmp_path: Path,
    alignment_evidence: AlignmentEvidence,
    alignment_policy: AlignmentAcceptancePolicy,
    mutation: str,
    message: str,
) -> None:
    result = fit_alignment(alignment_evidence, policy=alignment_policy)
    staging = tmp_path / mutation
    staging.mkdir()
    write_alignment_outputs(
        staging,
        evidence=alignment_evidence,
        result=result,
        heatmaps=_line_heatmaps(alignment_evidence),
    )
    archive_path = staging / "ground-line-map.npz"
    assert load_alignment_evidence(archive_path).alignment_trace == (
        alignment_evidence.alignment_trace
    )
    with np.load(archive_path, allow_pickle=False) as loaded:
        arrays = {name: np.asarray(loaded[name]) for name in loaded.files}
    if mutation == "missing-plane":
        del arrays["ground_plane_frame_json"]
    elif mutation == "reordered-trace":
        trace = json.loads(str(arrays["diagnostic_alignment_trace_json"].item()))
        trace["steps"][1], trace["steps"][2] = trace["steps"][2], trace["steps"][1]
        arrays["diagnostic_alignment_trace_json"] = np.asarray(
            json.dumps(trace, sort_keys=True, separators=(",", ":"))
        )
    else:
        plane = json.loads(str(arrays["ground_plane_frame_json"].item()))
        if mutation == "nonorthonormal-plane":
            plane["basis_v_metric_scene"] = plane["basis_u_metric_scene"]
        else:
            plane["origin_metric_scene"][2] = 1.0
        arrays["ground_plane_frame_json"] = np.asarray(
            json.dumps(plane, sort_keys=True, separators=(",", ":"))
        )
    np.savez_compressed(archive_path, **arrays)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=message):
        validate_alignment_outputs(staging)


def test_current_ground_line_archive_requires_whole_court_policy(
    tmp_path: Path,
    alignment_evidence: AlignmentEvidence,
    alignment_policy: AlignmentAcceptancePolicy,
) -> None:
    result = fit_alignment(alignment_evidence, policy=alignment_policy)
    staging = tmp_path / "alignment" / "staging"
    staging.mkdir(parents=True)
    write_alignment_outputs(
        staging,
        evidence=alignment_evidence,
        result=result,
        heatmaps=_line_heatmaps(alignment_evidence),
    )
    archive_path = staging / "ground-line-map.npz"
    with np.load(archive_path, allow_pickle=False) as loaded:
        arrays = {name: np.asarray(loaded[name]) for name in loaded.files}
    del arrays["whole_court_minimum_matches_per_offset_level"]
    np.savez_compressed(archive_path, **arrays)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="archive keys do not match"):
        validate_alignment_outputs(staging)


def test_fixed_selection_archive_rejects_requested_count_tampering(
    tmp_path: Path,
    alignment_evidence: AlignmentEvidence,
    alignment_policy: AlignmentAcceptancePolicy,
) -> None:
    selection = alignment_evidence.diagnostics.selection
    assert FixedCameraSelectionDiagnostics.from_dict(selection.to_dict()) == selection
    result = fit_alignment(alignment_evidence, policy=alignment_policy)
    staging = tmp_path / "alignment"
    staging.mkdir()
    write_alignment_outputs(
        staging,
        evidence=alignment_evidence,
        result=result,
        heatmaps=_line_heatmaps(alignment_evidence),
    )
    archive_path = staging / "ground-line-map.npz"
    with np.load(archive_path, allow_pickle=False) as loaded:
        arrays = {name: np.asarray(loaded[name]) for name in loaded.files}
    payload = json.loads(str(arrays["diagnostic_fixed_selection_json"].item()))
    payload["requested_camera_count"] = 5
    payload["available_camera_count"] = 5
    arrays["diagnostic_fixed_selection_json"] = np.asarray(
        json.dumps(payload, sort_keys=True, separators=(",", ":"))
    )
    np.savez_compressed(archive_path, **arrays)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Requested camera count"):
        validate_alignment_outputs(staging)


def test_fixed_selection_archive_rejects_contiguous_partition_tampering(
    tmp_path: Path,
    alignment_evidence: AlignmentEvidence,
    alignment_policy: AlignmentAcceptancePolicy,
) -> None:
    result = fit_alignment(alignment_evidence, policy=alignment_policy)
    staging = tmp_path / "alignment"
    staging.mkdir()
    write_alignment_outputs(
        staging,
        evidence=alignment_evidence,
        result=result,
        heatmaps=_line_heatmaps(alignment_evidence),
    )
    archive_path = staging / "ground-line-map.npz"
    with np.load(archive_path, allow_pickle=False) as loaded:
        arrays = {name: np.asarray(loaded[name]) for name in loaded.files}
    payload = json.loads(str(arrays["diagnostic_fixed_selection_json"].item()))
    payload["camera_prefix_ids"] = ["c00", "c01", "c02", "c03"]
    payload["fit_camera_ids"] = ["c00", "c01"]
    payload["holdout_camera_ids"] = ["c02", "c03"]
    payload["observed_camera_ids"] = ["c00", "c01", "c02", "c03"]
    arrays["diagnostic_fixed_selection_json"] = np.asarray(
        json.dumps(payload, sort_keys=True, separators=(",", ":"))
    )
    np.savez_compressed(archive_path, **arrays)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="unit slot rule"):
        validate_alignment_outputs(staging)


def test_proposal_search_archive_round_trip_rejects_weighted_gate_tampering(
    tmp_path: Path,
    alignment_evidence: AlignmentEvidence,
    alignment_policy: AlignmentAcceptancePolicy,
) -> None:
    result = fit_alignment(alignment_evidence, policy=alignment_policy)
    staging = tmp_path / "alignment"
    staging.mkdir()
    write_alignment_outputs(
        staging,
        evidence=alignment_evidence,
        result=result,
        heatmaps=_line_heatmaps(alignment_evidence),
    )
    assert validate_alignment_outputs(staging).to_dict() == result.to_dict()

    archive_path = staging / "ground-line-map.npz"
    with np.load(archive_path, allow_pickle=False) as loaded:
        arrays = {name: np.asarray(loaded[name]) for name in loaded.files}
    payload = json.loads(str(arrays["diagnostic_proposal_search_json"].item()))
    assert payload == alignment_evidence.diagnostics.proposal_search.to_dict()
    payload["selected_candidate_explained_evidence_fractions"][0] = 0.01
    arrays["diagnostic_proposal_search_json"] = np.asarray(
        json.dumps(payload, sort_keys=True, separators=(",", ":"))
    )
    np.savez_compressed(archive_path, **arrays)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="explained-evidence gate"):
        validate_alignment_outputs(staging)


def test_proposal_search_archive_rejects_refinement_rank_tampering(
    tmp_path: Path,
    alignment_evidence: AlignmentEvidence,
    alignment_policy: AlignmentAcceptancePolicy,
) -> None:
    result = fit_alignment(alignment_evidence, policy=alignment_policy)
    staging = tmp_path / "alignment"
    staging.mkdir()
    write_alignment_outputs(
        staging,
        evidence=alignment_evidence,
        result=result,
        heatmaps=_line_heatmaps(alignment_evidence),
    )

    archive_path = staging / "ground-line-map.npz"
    with np.load(archive_path, allow_pickle=False) as loaded:
        arrays = {name: np.asarray(loaded[name]) for name in loaded.files}
    payload = json.loads(str(arrays["diagnostic_proposal_search_json"].item()))
    payload["refinement_attempt_count"] = 2
    arrays["diagnostic_proposal_search_json"] = np.asarray(
        json.dumps(payload, sort_keys=True, separators=(",", ":"))
    )
    np.savez_compressed(archive_path, **arrays)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="attempts must equal rejected states"):
        validate_alignment_outputs(staging)


def test_proposal_search_rejects_inconsistent_frontier_history(
    alignment_evidence: AlignmentEvidence,
) -> None:
    proposal = alignment_evidence.diagnostics.proposal_search

    with pytest.raises(ValueError, match="disagree with their total"):
        replace(
            proposal,
            feasible_complete_state_counts=(1, 1),
        )
    with pytest.raises(ValueError, match="rank disagrees with per-depth ordering"):
        replace(
            proposal,
            selected_complete_state_candidate_count=1,
        )
    with pytest.raises(ValueError, match="expanded and pruned state counts"):
        replace(
            proposal,
            frontier_state_counts=(1,),
            feasible_complete_state_counts=(1,),
            selected_complete_state_candidate_count=1,
        )


def test_whole_court_policy_and_recomputed_metrics_round_trip(
    tmp_path: Path,
    alignment_evidence: AlignmentEvidence,
    alignment_policy: AlignmentAcceptancePolicy,
) -> None:
    settings = WholeCourtEvidenceSettings(
        required_court_count=2,
        maximum_common_scale_relative_deviation=0.07290400972053463,
        maximum_center_refit_displacement_metres=(
            0.07290400972053463 * np.hypot(HALF_DOUBLES_WIDTH, HALF_LENGTH) + 0.3
        ),
        minimum_distinct_offset_levels=2,
        minimum_matches_per_offset_level=3,
        minimum_level_camera_count=2,
        minimum_secondary_tangential_span_metres=0.6,
        minimum_longitudinal_offset_span_metres=8.23,
        minimum_longitudinal_tangential_span_metres=12.8,
        minimum_transverse_offset_span_metres=12.8,
        minimum_transverse_tangential_span_metres=8.23,
        samples_per_metre=3.0,
        inlier_distance_metres=0.3,
        minimum_inlier_fraction=0.9,
        maximum_q95_error_metres=0.1,
        minimum_semantic_segment_inlier_fraction=0.8,
        minimum_center_separation_metres=10.97,
        maximum_footprint_overlap_fraction=1.0e-9,
    )
    template = sample_court_line_template(settings.samples_per_metre)
    points_court = np.column_stack((template, np.zeros(len(template))))
    baseline = fit_alignment(alignment_evidence, policy=alignment_policy)
    measured_metric = np.concatenate(
        [court.scene_from_court.apply(points_court) for court in baseline.candidates]
    )
    measured_nht = alignment_evidence.metric_adapter.nht_from_metric_points(
        measured_metric
    )
    measured_lines = tuple(
        replace(item, points_nht_scene=measured_nht)
        for item in alignment_evidence.measured_camera_lines
    )
    diagnostics = replace(
        alignment_evidence.diagnostics,
        cameras=tuple(
            replace(item, projected_line_point_count=len(measured_nht))
            for item in alignment_evidence.diagnostics.cameras
        ),
    )
    candidates = tuple(
        CandidateEvidence(
            court_instance_id=source.court_instance_id,
            candidate_id=source.candidate_id,
            fit=_exact_correspondences(
                points_court,
                scene_from_court=fitted.scene_from_court,
                camera_ids=alignment_evidence.partitions.fit_camera_ids,
            ),
            holdout=_exact_correspondences(
                points_court,
                scene_from_court=fitted.scene_from_court,
                camera_ids=alignment_evidence.partitions.holdout_camera_ids,
            ),
        )
        for source, fitted in zip(
            alignment_evidence.candidates,
            baseline.candidates,
            strict=True,
        )
    )
    evidence = replace(
        alignment_evidence,
        candidates=candidates,
        measured_camera_lines=measured_lines,
        diagnostics=diagnostics,
        whole_court_settings=settings,
    )
    result = fit_alignment(evidence, policy=alignment_policy)
    staging = tmp_path / "alignment"
    staging.mkdir()

    write_alignment_outputs(
        staging,
        evidence=evidence,
        result=result,
        heatmaps=_line_heatmaps(evidence),
    )
    validated = validate_alignment_outputs(staging)
    metrics = json.loads(
        (staging / "diagnostics/candidate-metrics.json").read_text(encoding="utf-8")
    )

    assert validated.to_dict() == result.to_dict()
    assert metrics["schema"] == "alignment_candidate_metrics_v6"
    assert metrics["whole_court"]["required_court_count_check"] is True
    assert all(
        candidate["common_scale_refit"]["accepted"]
        for candidate in metrics["whole_court"]["candidates"]
    )
    assert all(
        candidate["fit"]["identifiability"]["accepted"]
        and candidate["holdout"]["identifiability"]["accepted"]
        for candidate in metrics["whole_court"]["candidates"]
    )


def _exact_correspondences(
    points_court: np.ndarray,
    *,
    scene_from_court: RigidTransform,
    camera_ids: tuple[str, ...],
) -> CorrespondenceSet:
    repeated = np.concatenate([points_court for _camera_id in camera_ids])
    return CorrespondenceSet(
        points_court=repeated,
        points_scene=scene_from_court.apply(repeated),
        camera_ids=tuple(
            camera_id for camera_id in camera_ids for _point in points_court
        ),
    )


def test_projection_and_target_binding_share_the_exact_court_transform(
    alignment_evidence: AlignmentEvidence,
    alignment_policy: AlignmentAcceptancePolicy,
) -> None:
    result = fit_alignment(alignment_evidence, policy=alignment_policy)
    court = result.layout.courts[0]
    camera_matrix = np.eye(4, dtype=np.float64)
    camera_matrix[:3, 3] = (0.0, 0.0, -10.0)
    camera_to_court = RigidTransform.from_matrix(camera_matrix)
    points = np.asarray(
        [[-2.0, -3.0, 0.0], [2.0, -3.0, 0.0], [0.0, 3.0, 0.0]],
        dtype=np.float64,
    )
    error = validate_projection_equivalence(
        court,
        camera_to_court=camera_to_court,
        intrinsics=(1000.0, 0.0, 640.0, 0.0, 1000.0, 360.0, 0.0, 0.0, 1.0),
        points_court=points,
    )
    assert error <= 1.0e-7

    selected = validate_court_transform_binding(
        result.layout,
        court_instance_id=court.court_instance_id,
        candidate_id=court.candidate_id,
        transforms={
            "camera": court.scene_from_court,
            "ball": court.scene_from_court,
            "player": court.scene_from_court,
        },
    )
    assert selected == court

    mismatched = RigidTransform.from_matrix(
        court.scene_from_court.matrix()
        @ np.asarray(
            [
                [1.0, 0.0, 0.0, 0.1],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )
    with pytest.raises(ValueError, match="transform mismatch"):
        validate_court_transform_binding(
            result.layout,
            court_instance_id=court.court_instance_id,
            candidate_id=court.candidate_id,
            transforms={"camera": court.scene_from_court, "trajectory": mismatched},
        )
