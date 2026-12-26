"""Build the pinned fixed-camera geometry from the match's own clips."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.tasks.court_detection.geometry.video_drift import DriftConfig
from src.tasks.court_detection.inference.regions import legacy_court_candidates
from src.tennis_scene.ball_positions import load_ball_positions
from src.tennis_scene.camera_calibration import load_camera_calibration
from src.tennis_scene.camera_clock import (
    CameraClock,
    clock_clip,
    estimate_camera_clock,
)
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.pipeline.components.court.court_kp import (
    CourtKPModule,
    read_court_frame,
)
from src.tennis_scene.pipeline.imports.external_ball_geometry import (
    AnnotatedBallSideInputs,
    PinnedBallCourt,
    PreparedBallGeometry,
    prepare_ball_geometry,
    read_prepared_geometry,
    require_match_side,
)
from src.tennis_scene.pipeline.orchestration.clip_inputs import (
    InputSnapshot,
    PreparedDatasetClip,
)
from src.tennis_scene.pipeline.provenance.video_artifact import VideoArtifactConfig
from src.tennis_scene.pipeline.recipes.assets import (
    declared_model_identities,
    enabled_model_assets,
    standard_model_components,
)
from src.tennis_scene.pipeline.recipes.standard import standard_definition
from src.tennis_scene.pipeline.runtime.batching import BatchConfig, BatchSizes
from src.tennis_scene.pipeline.runtime.cpu_workers import CpuPool
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ExecutionPlan,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import InferenceRuntime
from src.tennis_scene.pipeline.runtime.model_assets import (
    ModelAssetSnapshot,
    asset_hashes,
)
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.video_court.diagnostics import (
    DriftReference,
    clip_report,
    load_video_drift,
)
from src.tennis_scene.pipeline.video_court.drift_build import build_video_drift
from src.tennis_scene.pipeline.video_court.estimator import PROFILE, sample_indices
from src.tennis_scene.pipeline.video_court.policy import require_accepted_drift
from src.tennis_scene.pipeline.video_court.prepare import prepare_video_court
from src.tennis_scene.pipeline.video_court.store import (
    VideoCourtArtifact,
    VideoCourtStore,
)
from src.tennis_scene.pipeline.video_court_side.prepare import build_video_court_side
from src.utils.checksum import dual_sha256
from src.utils.configuration import PathResolver, PathRole
from src.utils.io import json_value, write_json_atomic

from .progress import StageResult

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from src.tasks.court_detection.geometry.hybrid_homography import (
        HybridHomographyResult,
    )
    from src.tasks.court_detection.inference.predictor import CourtPredictor
    from src.tasks.court_detection.inference.regions import (
        CourtRegionSearchConfig,
        LegacyRegionCandidate,
    )
    from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
    from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef

LOG = logging.getLogger(__name__)


def match_model_identity(runtime: PipelineRuntimeConfig) -> dict[str, Any]:
    components = standard_model_components(runtime, ())
    stages = (
        "court_detection",
        "person_detection",
        "person_pose_features",
        "person_appearance_features",
        "hmr2_features",
        "gvhmr",
        "body_placement",
    )
    identity = {
        "checkpoints": {
            name: runtime.court_kp.asset_catalog.file_identity(path)
            for name, path in enabled_model_assets(runtime).items()
            if name not in {"aflink", "association_encoder"}
        },
        "models": {
            stage: declared_model_identities(runtime, stage, components[stage])
            for stage in stages
        },
        "court_model_assets": CourtKPModule(runtime.court_kp).asset_identities(),
    }
    ModelAssetSnapshot.capture(identity).assert_unchanged()
    return identity


def artifact_files(root: Path, reference: ArtifactRef) -> tuple[Path, ...]:
    return tuple(
        path for path in (root / reference.path).parent.iterdir() if path.is_file()
    )


def geometry_config(
    match: MatchLayout, directory: Path, digest: str
) -> VideoArtifactConfig:
    return VideoArtifactConfig(
        "load", directory, match.match_id, match.match_id, None, None, digest, False
    )


def _first_frame_regions(
    predictor: CourtPredictor,
    clips: Sequence[PreparedDatasetClip],
    camera: str,
    config: CourtRegionSearchConfig,
    source_frames: dict[str, dict[str, str]],
) -> Iterator[
    tuple[
        tuple[dict[str, Any], LegacyRegionCandidate], Callable[[], HybridHomographyResult]
    ]
]:
    """Run the network on every region of each clip's first frame, without the fits."""
    for clip in clips:
        source = clip.media.source
        video = source.video(camera)
        rgb = read_court_frame(video)
        rgb_digest = hashlib.sha256(rgb.tobytes()).hexdigest()
        source_frames[f"{source.clip_id}/0"] = {
            "media_sha256": video.sha256,
            "rgb_sha256": rgb_digest,
        }
        for index, region in enumerate(legacy_court_candidates(predictor, rgb, config)):
            row = {
                "candidate_id": f"{source.clip_id}/{camera}/region_{index:02d}",
                "clip_id": source.clip_id,
                "frame_index": 0,
                "source_sha256": rgb_digest,
            }
            yield (row, region), region.fit.run


def seed_courts(
    match: MatchLayout,
    clips: Sequence[PreparedDatasetClip],
    runtime: PipelineRuntimeConfig,
    workspace: Path,
    code: str,
) -> StageResult:
    first = clips[0].media.source
    paths = []
    component = CourtKPModule(runtime.court_kp)
    node = (match.match_id, "court_seeds")
    inference = InferenceRuntime(
        {node: component.model_specs()},
        expected_assets={node: asset_hashes(component.asset_identities())},
    )
    # The network takes a few percent of the time of the fits. Every fit is independent
    # and uses one CPU thread. On 12 threads 8 processes were as fast as 12.
    workers = max(1, (os.cpu_count() or 1) * 2 // 3)
    with (
        CpuPool(workers, threads=1) as fits,
        inference,
        inference.node(node) as models,
    ):
        predictor: CourtPredictor = models.borrow("court")
        for camera in first.camera_ids:
            rows = []
            source_frames: dict[str, dict[str, str]] = {}
            regions = _first_frame_regions(
                predictor, clips, camera, runtime.court_kp.region_search, source_frames
            )
            for (row, region), homography in fits.stream(
                node, regions, ahead=3 * workers
            ):
                _, diagnostic = region.finish(homography)
                matrix = homography.matrix
                rows.append(
                    {
                        **row,
                        "matrix": None if matrix is None else matrix.tolist(),
                        "model_accepted": diagnostic["accepted"],
                        "region_xyxy": diagnostic["region_xyxy"],
                    }
                )
            path = workspace / f"{camera}.json"
            write_json_atomic(
                path,
                {
                    "schema": "court_seed_manifest_v1",
                    "dataset_id": match.match_id,
                    "video_id": match.match_id,
                    "camera_id": camera,
                    "size_wh": list(first.size),
                    "provenance": {
                        "implementation": code,
                        "coordinate_convention": "crop_pixels",
                        "source_frames": source_frames,
                    },
                    "candidates": rows,
                },
            )
            paths.append(path)
            LOG.info(
                "Court seeds %s: %d crops, %d fitted, %d accepted by the model gate",
                camera,
                len(rows),
                sum(row["matrix"] is not None for row in rows),
                sum(bool(row["model_accepted"]) for row in rows),
            )
    files = {
        file
        for clip in clips
        for snapshot in (clip.inputs.snapshot, clip.media.snapshot)
        for file in snapshot.files
    }
    InputSnapshot(tuple(files)).assert_unchanged()
    return StageResult(tuple(paths))


def build_court(
    match: MatchLayout,
    clips: Sequence[PreparedDatasetClip],
    runtime: PipelineRuntimeConfig,
    workspace: Path,
    code: str,
) -> StageResult:
    request = workspace / "court-request.json"
    resolver = PathResolver(replace(runtime.resolver.roots, artifact_root=workspace))
    seeds = {
        camera: workspace / f"{camera}.json"
        for camera in clips[0].media.source.camera_ids
    }
    write_json_atomic(
        request,
        {
            "schema": "video_court_build_v2",
            "profile": PROFILE,
            "match_directory": resolver.relative(PathRole.DATA, match.root).as_posix(),
            "candidate_manifests": {
                camera: {
                    "path": resolver.relative(PathRole.ARTIFACT, path).as_posix(),
                    "sha256": dual_sha256(path),
                }
                for camera, path in seeds.items()
            },
            "seed_clip_ids": None,
            "fit_clip_ids": None,
            "bootstrap_clip_ids": None,
            "fit_numerators": [1, 2, 3],
            "diagnostic_numerators": [4],
            "denominator": 5,
            "workers": 4,
        },
    )
    config = VideoArtifactConfig(
        "build",
        match.court_store,
        match.match_id,
        match.match_id,
        request,
        dual_sha256(request),
        None,
        False,
    )
    common = prepare_video_court(config, resolver, code_identity=code)
    failed = {
        camera_id: camera["diagnostics"]["reasons"]
        for camera_id, camera in common.cameras.items()
        if camera["status"] != "accepted"
    }
    if failed:
        raise ValueError(f"Shared court estimation failed for cameras: {failed}")
    sources = tuple(clip.media.source for clip in clips)
    frames = {
        source.clip_id: list(sample_indices(source.num_frames, [1, 3, 7, 8, 9], 10))
        for source in sources
    }
    drift = build_video_drift(
        common,
        sources,
        frame_plan={camera: frames for camera in common.cameras},
        directory=match.court_drift_store,
        config=DriftConfig(),
        provenance={"implementation": code},
        workers=4,
    )
    for camera_id, camera in common.cameras.items():
        for source in sources:
            report = require_accepted_drift(
                camera,
                source.clip_id,
                clip_report(drift, camera_id, source.clip_id),
                runtime.video_court_unobservable_policy,
                artifact_digest=common.digest,
                drift_digest=drift.drift.digest,
            )
            LOG.info(
                "Shared court %s/%s: %s", source.clip_id, camera_id, report["status"]
            )
    pointer = match.shared_scene_dir / "court.json"
    write_json_atomic(
        pointer,
        {"schema_version": 1, "court": common.digest, "drift": drift.drift.digest},
    )
    return StageResult(
        (
            request,
            pointer,
            *match.court_store.rglob("*.json"),
            *match.court_drift_store.rglob("*.json"),
        ),
        {"court": common.digest, "drift": drift.drift.digest},
    )


def bind_court(
    match: MatchLayout,
    runtime: PipelineRuntimeConfig,
    pins: dict[str, str],
) -> tuple[VideoCourtArtifact, PipelineRuntimeConfig]:
    drift = DriftReference(match.court_drift_store, pins["drift"])
    court = load_video_drift(
        VideoCourtStore(match.court_store).load(pins["court"]), drift
    )
    return court, replace(
        runtime,
        video_court=geometry_config(match, match.court_store, court.digest),
        video_court_drift=drift,
    )


def observe(
    clips: Sequence[PreparedDatasetClip],
    runtime: PipelineRuntimeConfig,
    court: VideoCourtArtifact,
    code: str,
) -> StageResult:
    runs = []
    for clip in clips:
        source = clip.media.source
        nodes = standard_definition(
            runtime,
            source,
            code_identity=code,
            video_court=court,
            observations_only=True,
        )
        store = ClipStore(clip.inputs.scene_dir, json_value(source), memory_entries=0)
        runs.append(
            ClipExecution(
                source.clip_id,
                nodes,
                store,
                targets=(
                    "court_calibration",
                    *(
                        f"{name}/{camera}"
                        for camera in source.camera_ids
                        for name in (
                            "person_pose_features",
                            "person_appearance_features",
                        )
                    ),
                ),
            )
        )
    executor = PlanExecutor(
        ExecutionPlan(runs),
        batching=BatchConfig(
            enabled=True,
            sizes=replace(BatchSizes(), **runtime.people.batch_sizes),
            # The default limit would end the stage at 200,000 people in one camera of a clip.
            max_working_bytes=8 * 1024**3,
        ),
    )
    executor.run()
    court.verify()
    return StageResult(
        tuple(
            path
            for (clip_id, _), ref in executor.plan.references.items()
            for path in artifact_files(executor.plan.clips[clip_id].store.root, ref)
        )
    )


def build_court_side(
    match: MatchLayout,
    clips: Sequence[PreparedDatasetClip],
    runtime: PipelineRuntimeConfig,
    court: VideoCourtArtifact,
    code: str,
) -> StageResult:
    side = build_video_court_side(
        {
            clip.inputs.record.clip_id: AnnotatedBallSideInputs.read(
                clip, match.ball_positions_json(clip.inputs.record.clip_name)
            )
            for clip in clips
        },
        court=court,
        directory=match.court_side_store,
        thresholds=runtime.court_side,
        max_frames=runtime.sampling_max_frames,
        code_identity=code,
        court_policy=runtime.video_court_unobservable_policy,
    )
    # Fixed cameras share one orientation, so a clip without enough evidence uses it.
    unresolved = {}
    for clip in clips:
        clip_id = clip.inputs.record.clip_id
        verdict = require_match_side(side, clip_id)
        if verdict["status"] == "warning":
            unresolved[clip_id] = verdict["reason"]
    if unresolved:
        LOG.warning(
            "The shared court side decides %d of %d clips: %s",
            len(unresolved),
            len(clips),
            unresolved,
        )
    orientation = side.output()
    return StageResult(
        tuple(match.court_side_store.rglob("*.json")),
        {
            "side": side.digest,
            "reference_camera": orientation.reference_camera,
            "view_half_turns": list(orientation.view_half_turns),
            "scored_frames": orientation.frames,
            "clips_using_video_decision": unresolved,
        },
    )


def prepare_geometry(
    clip: PreparedDatasetClip, court: PinnedBallCourt, code: str, positions: Path
) -> StageResult:
    reference = prepare_ball_geometry(clip, court, code, positions_path=positions)
    geometry = read_prepared_geometry(clip, reference)
    return StageResult(
        artifact_files(clip.inputs.scene_dir, reference),
        {
            "geometry": json_value(reference),
            "camera_sides": geometry.camera_sides,
            "court_reprojection_rmse_px": {
                camera: fit["rmse_px"]
                for camera, fit in zip(
                    geometry.alignment.camera_ids,
                    geometry.alignment.document["camera_fits"],
                    strict=True,
                )
            },
            "court_side_verdict": geometry.provenance["shared_side_clip_verdict"],
        },
    )


def build_camera_clock(
    match: MatchLayout,
    clips: Sequence[PreparedDatasetClip],
    geometry: Mapping[str, PreparedBallGeometry],
) -> StageResult:
    """Take the clocks of a calibrated match, or measure them from the annotated ball."""
    calibration = load_camera_calibration(match)
    if calibration is not None:
        clocks = [
            calibration.match_clock(json.loads(clip.inputs.manifest_path.read_text()))
            for clip in clips
        ]
        if any(clock != clocks[0] for clock in clocks):
            raise ValueError("The clips were exported with different camera offsets")
        if clocks[0] is not None:
            return _save_camera_clock(match, clocks[0])
    rows = []
    for clip in clips:
        name, inputs = clip.inputs.record.clip_name, clip.inputs
        balls = load_ball_positions(
            match.ball_positions_json(name),
            ClipManifest.load(inputs.clip_dir),
            media_sha256=inputs.media_sha256,
        ).observations
        rows.append(
            clock_clip(
                json.loads(inputs.manifest_path.read_text()),
                balls,
                geometry[name].alignment.cameras,
            )
        )
    return _save_camera_clock(match, estimate_camera_clock(rows))


def _save_camera_clock(match: MatchLayout, clock: CameraClock) -> StageResult:
    write_json_atomic(match.camera_clock_json, clock.document())
    return StageResult(
        (match.camera_clock_json,),
        {"status": clock.status, "cameras": clock.report.get("cameras")},
    )


def scene_config_snapshot(runtime: PipelineRuntimeConfig) -> str:
    # The publication helper converts the roots and their owned paths into
    # portable references before saving the expanded configuration.
    return json.dumps(
        {
            **json_value(runtime.processing_settings),
            "paths": json_value(runtime.resolver.roots),
        }
    )
