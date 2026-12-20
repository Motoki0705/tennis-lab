from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from src.synthetic_data_generation.alignment.contracts import (
    AlignmentAcceptancePolicy,
    AlignmentEvidence,
    CameraEvidencePartition,
    CameraExclusionReason,
    CandidateEvidence,
    CorrespondenceSet,
    EvaluatedAlignment,
    ExcludedCameraDiagnostics,
)
from src.synthetic_data_generation.alignment.fitting import fit_alignment
from src.synthetic_data_generation.alignment.handler import AlignmentStageHandler
from src.synthetic_data_generation.alignment.validation import (
    load_accepted_layout,
    validate_alignment_outputs,
    write_alignment_outputs,
)
from src.synthetic_data_generation.pipeline.contracts import (
    DatasetTarget,
    ScenePipelineRequest,
    StageDefinition,
    StageExecutionContext,
    StageExecutionSummary,
    StageInput,
    StageName,
)
from src.synthetic_data_generation.pipeline.publication import (
    AtomicDirectoryPublication,
)
from src.synthetic_data_generation.pipeline.reuse import (
    RequiredOutputsReusablePublicationValidator,
)
from src.synthetic_data_generation.reconstruction.scene_export import (
    StandardSceneExport,
)
from tests.support.synthetic_data_generation.alignment_cases.validation_fixtures import (
    _line_heatmaps,
)
from tests.unit.synthetic_data_generation.alignment.conftest import (
    alignment_evidence as alignment_evidence,
)
from tests.unit.synthetic_data_generation.alignment.conftest import (
    alignment_policy as alignment_policy,
)


def test_fixed_outputs_round_trip_and_reject_cross_file_tampering(
    tmp_path: Path,
    alignment_evidence: AlignmentEvidence,
    alignment_policy: AlignmentAcceptancePolicy,
) -> None:
    result = fit_alignment(alignment_evidence, policy=alignment_policy)
    staging = tmp_path / "alignment"
    staging.mkdir(parents=True)
    write_alignment_outputs(
        staging,
        evidence=alignment_evidence,
        result=result,
        heatmaps=_line_heatmaps(alignment_evidence),
    )

    validated = validate_alignment_outputs(staging)
    layout = load_accepted_layout(staging)
    assert validated.to_dict() == result.to_dict()
    assert layout.to_dict() == result.layout.to_dict()
    assert {path.name for path in staging.iterdir()} == {
        "ground-line-map.npz",
        "court-geometry.json",
        "alignment.json",
        "diagnostics",
        "line-heatmaps",
    }

    geometry_path = staging / "court-geometry.json"
    original_geometry = geometry_path.read_text(encoding="utf-8")
    geometry = json.loads(original_geometry)
    geometry["fit_camera_ids"] = ["tampered"]
    geometry_path.write_text(json.dumps(geometry), encoding="utf-8")
    with pytest.raises(ValueError, match="court-geometry.json disagrees"):
        validate_alignment_outputs(staging)

    geometry_path.write_text(original_geometry, encoding="utf-8")
    archive_path = staging / "ground-line-map.npz"
    with np.load(archive_path, allow_pickle=False) as loaded:
        arrays = {name: np.asarray(loaded[name]) for name in loaded.files}
    arrays["fit_points_scene"] = arrays["fit_points_scene"].copy()
    arrays["fit_points_scene"][0, 0] += 0.1
    np.savez_compressed(archive_path, **arrays)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Ground-line evidence"):
        validate_alignment_outputs(staging)


def test_excluded_camera_diagnostics_round_trip_and_reject_reason_tampering(
    tmp_path: Path,
    alignment_evidence: AlignmentEvidence,
    alignment_policy: AlignmentAcceptancePolicy,
) -> None:
    excluded = ExcludedCameraDiagnostics(
        camera_id="excluded-holdout",
        original_partition=CameraEvidencePartition.HOLDOUT,
        selected_line_pixel_count=17,
        projected_line_point_count=4,
        reason=CameraExclusionReason.INSUFFICIENT_PROJECTED_POINTS,
    )
    no_lines = ExcludedCameraDiagnostics(
        camera_id="no-lines-holdout",
        original_partition=CameraEvidencePartition.HOLDOUT,
        selected_line_pixel_count=0,
        projected_line_point_count=0,
        reason=CameraExclusionReason.NO_DETECTED_LINE_PIXELS,
    )
    exclusions = (excluded, no_lines)
    evidence = replace(
        alignment_evidence,
        diagnostics=replace(
            alignment_evidence.diagnostics,
            selection=replace(
                alignment_evidence.diagnostics.selection,
                requested_camera_count=6,
                available_camera_count=6,
                holdout_cameras_per_unit=2,
                camera_prefix_ids=(
                    "holdout-0",
                    "fit-0",
                    excluded.camera_id,
                    "holdout-1",
                    "fit-1",
                    no_lines.camera_id,
                ),
                holdout_camera_ids=(
                    "holdout-0",
                    excluded.camera_id,
                    "holdout-1",
                    no_lines.camera_id,
                ),
                observed_camera_ids=(
                    "holdout-0",
                    "fit-0",
                    "holdout-1",
                    "fit-1",
                ),
                excluded_cameras=exclusions,
            ),
            excluded_cameras=exclusions,
        ),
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
    persisted_evidence = json.loads(
        (staging / "diagnostics/evidence.json").read_text(encoding="utf-8")
    )

    assert validated.to_dict() == result.to_dict()
    assert persisted_evidence["schema"] == "alignment_measured_evidence_v13"
    assert persisted_evidence["excluded_cameras"] == [
        item.to_dict() for item in exclusions
    ]

    archive_path = staging / "ground-line-map.npz"
    with np.load(archive_path, allow_pickle=False) as loaded:
        arrays = {name: np.asarray(loaded[name]) for name in loaded.files}
    arrays["diagnostic_excluded_camera_reasons"][0] = "unclassified"
    np.savez_compressed(archive_path, **arrays)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Excluded camera reasons are invalid"):
        validate_alignment_outputs(staging)


@dataclass
class _EvidenceSource:
    evidence: AlignmentEvidence
    policy: AlignmentAcceptancePolicy
    preflight_calls: int = 0
    evaluation_calls: int = 0

    def preflight(self, scene: StandardSceneExport) -> None:
        assert scene.scene_path.name == "scene.json"
        assert scene.scene_id == "scene-a"
        self.preflight_calls += 1

    def collect_evaluated(self, scene: StandardSceneExport) -> EvaluatedAlignment:
        assert scene.scene_path.name == "scene.json"
        assert scene.scene_id == "scene-a"
        self.evaluation_calls += 1
        return EvaluatedAlignment(
            evidence=self.evidence,
            result=fit_alignment(self.evidence, policy=self.policy),
            heatmaps=_line_heatmaps(self.evidence),
        )


@dataclass(frozen=True)
class _Context:
    request: ScenePipelineRequest
    stage: StageDefinition[StageExecutionSummary]
    owner_path: Path
    staging_path: Path


@dataclass(frozen=True)
class _UnusedLifecycle:
    def preflight(self, context: StageExecutionContext) -> None:
        pass

    def execute(self, context: StageExecutionContext) -> StageExecutionSummary:
        return StageExecutionSummary({})

    def validate(self, context: StageExecutionContext) -> None:
        pass


def test_stage_handler_consumes_fixed_export_and_writes_only_to_staging(
    tmp_path: Path,
    alignment_evidence: AlignmentEvidence,
    alignment_policy: AlignmentAcceptancePolicy,
) -> None:
    context = _context(tmp_path)
    source = _EvidenceSource(alignment_evidence, alignment_policy)
    handler = AlignmentStageHandler(
        evidence_source=source,
        policy=alignment_policy,
        scene_loader=_load_test_scene,
    )

    handler.preflight(context)
    handler.preflight(context)
    summary = handler.execute(context)
    handler.validate(context)

    assert source.preflight_calls == 1
    assert source.evaluation_calls == 1
    assert summary.values["accepted_court_count"] == 2
    assert not context.owner_path.exists()
    assert (context.staging_path / "alignment.json").is_file()

    wrong_context = _Context(
        request=context.request,
        stage=context.stage,
        owner_path=context.owner_path,
        staging_path=tmp_path / "fallback",
    )
    with pytest.raises(ValueError, match="transaction snapshot"):
        handler.execute(wrong_context)


def test_stage_handler_leaves_no_outputs_when_holdout_gate_fails(
    tmp_path: Path,
    alignment_evidence: AlignmentEvidence,
    alignment_policy: AlignmentAcceptancePolicy,
) -> None:
    first = alignment_evidence.candidates[0]
    rejected = CandidateEvidence(
        court_instance_id=first.court_instance_id,
        candidate_id=first.candidate_id,
        fit=first.fit,
        holdout=CorrespondenceSet(
            points_court=first.holdout.points_court,
            points_scene=first.holdout.points_scene + 2.0,
            camera_ids=first.holdout.camera_ids,
        ),
    )
    second = alignment_evidence.candidates[1]
    second_rejected = replace(
        second,
        holdout=CorrespondenceSet(
            points_court=second.holdout.points_court,
            points_scene=second.holdout.points_scene + 2.0,
            camera_ids=second.holdout.camera_ids,
        ),
    )
    failed_evidence = AlignmentEvidence(
        partitions=alignment_evidence.partitions,
        candidates=(rejected, second_rejected),
        measured_camera_lines=alignment_evidence.measured_camera_lines,
        complex_points_scene=alignment_evidence.complex_points_scene,
        primary_candidate_id=None,
        metric_adapter=alignment_evidence.metric_adapter,
        diagnostics=alignment_evidence.diagnostics,
        whole_court_settings=alignment_evidence.whole_court_settings,
    )
    context = _context(tmp_path)
    handler = AlignmentStageHandler(
        evidence_source=_EvidenceSource(failed_evidence, alignment_policy),
        policy=alignment_policy,
        scene_loader=_load_test_scene,
    )

    with pytest.raises(ValueError, match='selected_correspondence_accepted":false'):
        handler.preflight(context)
    assert not any(context.staging_path.iterdir())


def _context(tmp_path: Path) -> _Context:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    owner = tmp_path / "scene-a" / "alignment"
    staging = owner.parent / ".transactions" / "alignment" / "snapshot"
    staging.mkdir(parents=True)
    export = owner.parent / "reconstruction" / "export"
    export.mkdir(parents=True)
    (export / "scene.json").write_text("{}", encoding="utf-8")
    (export / "cameras.json").write_text("{}", encoding="utf-8")
    np.save(export / "points_scene.npy", np.zeros((1, 6), dtype=np.float32))
    (export / "images").mkdir()
    (export / "model").mkdir()
    request = ScenePipelineRequest(
        scene_id="scene-a",
        source_video=video,
        targets=frozenset({DatasetTarget.COURT}),
        from_stage=StageName.ALIGNMENT,
        through_stage=StageName.ALIGNMENT,
        config_schema="test-v1",
    )
    definition = StageDefinition(
        name=StageName.ALIGNMENT,
        dependencies=(StageName.RECONSTRUCTION,),
        owner_relative_path=Path("alignment"),
        required_inputs=(
            StageInput.resolved_configuration(),
            StageInput.stage_output(StageName.RECONSTRUCTION, "export"),
        ),
        required_outputs=(
            Path("ground-line-map.npz"),
            Path("court-geometry.json"),
            Path("alignment.json"),
            Path("diagnostics"),
            Path("line-heatmaps"),
        ),
        handler=_UnusedLifecycle(),
        publication=AtomicDirectoryPublication(),
        reusable_publication_validator=RequiredOutputsReusablePublicationValidator(),
        summary_type=StageExecutionSummary,
    )
    return _Context(
        request=request,
        stage=definition,
        owner_path=owner,
        staging_path=staging,
    )


def _load_test_scene(scene_path: str | Path) -> StandardSceneExport:
    path = Path(scene_path)
    return StandardSceneExport(
        scene_id="scene-a",
        export_root=path.parent,
        scene_path=path,
        cameras=(),
        points_scene=np.zeros((1, 6), dtype=np.float32),
        scene_from_sfm=tuple(float(value) for value in np.eye(4).ravel()),
        sfm_from_scene=tuple(float(value) for value in np.eye(4).ravel()),
        checkpoint_path=path.parent / "model" / "checkpoint.pt",
        runtime_config_path=path.parent / "model" / "config.json",
    )
