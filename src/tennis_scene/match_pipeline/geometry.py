"""Build the pinned fixed-camera geometry from the match's own clips."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from src.tasks.court_detection.geometry.video_drift import DriftConfig
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.pipeline.components.court.court_kp import CourtKPResult
from src.tennis_scene.pipeline.orchestration.clip_inputs import PreparedDatasetClip
from src.tennis_scene.pipeline.provenance.video_artifact import VideoArtifactConfig
from src.tennis_scene.pipeline.recipes.standard import standard_definition
from src.tennis_scene.pipeline.runtime.batching import BatchConfig
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ExecutionPlan,
)
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.video_court.diagnostics import (
    DriftReference,
    load_video_drift,
)
from src.tennis_scene.pipeline.video_court.drift_build import build_video_drift
from src.tennis_scene.pipeline.video_court.estimator import PROFILE, sample_indices
from src.tennis_scene.pipeline.video_court.prepare import prepare_video_court
from src.tennis_scene.pipeline.video_court.store import (
    VideoCourtArtifact,
    VideoCourtStore,
)
from src.tennis_scene.pipeline.video_court_side.artifact import VideoCourtSideArtifact
from src.tennis_scene.pipeline.video_court_side.inputs import PinnedSideInputs
from src.tennis_scene.pipeline.video_court_side.prepare import build_video_court_side
from src.utils.checksum import dual_sha256
from src.utils.configuration import PathRole
from src.utils.io import json_value, write_json_atomic

from .progress import StageResult

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
    from src.tennis_scene.pipeline.contracts import ClipSource
    from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef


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


def execute(
    clips: Sequence[PreparedDatasetClip],
    runtime: PipelineRuntimeConfig,
    *,
    code: str,
    store_path: Callable[[PreparedDatasetClip], Path],
    targets: Callable[[ClipSource], tuple[str, ...]],
    court: VideoCourtArtifact | None = None,
    side: VideoCourtSideArtifact | None = None,
    scene: bool = False,
) -> PlanExecutor:
    runs = []
    for clip in clips:
        source = clip.media.source
        nodes = standard_definition(
            runtime,
            source,
            code_identity=code,
            video_court=court,
            video_court_side=side,
            assemble_ball=False,
        )
        store = ClipStore(store_path(clip), json_value(source), memory_entries=0)
        runs.append(
            ClipExecution(
                source.clip_id,
                nodes,
                store,
                targets=targets(source),
                scene_node="scene_assembly" if scene else None,
            )
        )
    plan = ExecutionPlan(runs)
    executor = PlanExecutor(plan, batching=BatchConfig())
    bindings = {clip.inputs.record.clip_id: clip for clip in clips}

    def verify(key: str) -> None:
        bindings[key].inputs.snapshot.assert_unchanged()
        bindings[key].media.snapshot.assert_unchanged()

    executor.run(before_export=verify if scene else None)
    return executor


def seed_courts(
    match: MatchLayout,
    clips: Sequence[PreparedDatasetClip],
    runtime: PipelineRuntimeConfig,
    workspace: Path,
    code: str,
) -> StageResult:
    paths = [
        workspace / f"{camera}.json" for camera in clips[0].media.source.camera_ids
    ]
    with TemporaryDirectory(prefix=".court-frames-", dir=workspace) as temporary:
        executor = execute(
            clips,
            runtime,
            code=code,
            store_path=lambda clip: Path(temporary) / clip.inputs.record.clip_name,
            targets=lambda source: tuple(
                f"court_detection/{camera}" for camera in source.camera_ids
            ),
        )
        for path, camera in zip(paths, clips[0].media.source.camera_ids, strict=True):
            rows = []
            for clip in clips:
                source = clip.media.source
                key = (source.clip_id, f"court_detection/{camera}")
                result: CourtKPResult = executor.output(key)
                if result.diagnostics is None:
                    raise ValueError(
                        f"{source.clip_id}/{camera}: court detector returned no geometry"
                    )
                frame = result.diagnostics["cameras"][0]["frames"][0]
                rows.append(
                    {
                        "candidate_id": f"{source.clip_id}/{camera}/0",
                        "clip_id": source.clip_id,
                        "frame_index": 0,
                        "matrix": frame.get("homography_court_metres_to_image_pixels"),
                        "model_accepted": frame["status"] == "ok",
                        "region_xyxy": [0, 0, *source.size],
                        "source_sha256": source.video(camera).sha256,
                    }
                )
            write_json_atomic(
                path,
                {
                    "schema": "court_seed_manifest_v1",
                    "dataset_id": match.match_id,
                    "video_id": match.match_id,
                    "camera_id": camera,
                    "size_wh": list(clips[0].media.source.size),
                    "provenance": {
                        "implementation": code,
                        "coordinate_convention": "full_frame_pixels",
                    },
                    "candidates": rows,
                },
            )
    return StageResult(tuple(paths))


def build_court(
    match: MatchLayout,
    clips: Sequence[PreparedDatasetClip],
    runtime: PipelineRuntimeConfig,
    workspace: Path,
    code: str,
) -> StageResult:
    request = workspace / "court-request.json"
    resolver = runtime.resolver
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
    sources = tuple(clip.media.source for clip in clips)
    frames = {
        source.clip_id: list(sample_indices(source.num_frames, [4], 5))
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
    executor = execute(
        clips,
        runtime,
        code=code,
        court=court,
        store_path=lambda clip: clip.inputs.scene_dir,
        targets=lambda source: (
            "court_calibration",
            *(
                f"{name}/{camera}"
                for camera in source.camera_ids
                for name in (
                    "person_pose_features",
                    "person_appearance_features",
                    "ball_points",
                )
            ),
        ),
    )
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
            clip.inputs.record.clip_id: PinnedSideInputs.from_store(
                clip.inputs.scene_dir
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
    side.output()
    return StageResult(
        tuple(match.court_side_store.rglob("*.json")), {"side": side.digest}
    )


def read_court_side(match: MatchLayout, pins: dict[str, str]) -> VideoCourtSideArtifact:
    return VideoCourtSideArtifact.load(match.court_side_store, pins["side"])


def scene_config_snapshot(runtime: PipelineRuntimeConfig) -> str:
    # The publication helper converts the roots and their owned paths into
    # portable references before saving the expanded configuration.
    return json.dumps(
        {
            **json_value(runtime.processing_settings),
            "paths": json_value(runtime.resolver.roots),
        }
    )
