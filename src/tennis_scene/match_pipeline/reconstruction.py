"""Compose established scene, tracking and publication stages for a match."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.multiview_pose.inputs import PinnedCourtSide, read_saved_inputs
from src.tennis_scene.multiview_pose.reconstruct import DEFAULT_CONFIG, reconstruct
from src.tennis_scene.multiview_pose.storage import publish_candidates
from src.tennis_scene.multiview_scene.configuration import MultiviewSceneConfig
from src.tennis_scene.multiview_scene.inputs import read_inputs
from src.tennis_scene.multiview_scene.publication import change_publication
from src.tennis_scene.multiview_scene.recipe import (
    adapter_settings,
    make_clip_execution,
    prepare_store,
)
from src.tennis_scene.multiview_tracking.schema import NODE as TRACKS_NODE
from src.tennis_scene.multiview_tracking.schema import TrackingConfig
from src.tennis_scene.multiview_tracking.storage import read_tracks, track_store
from src.tennis_scene.pipeline.components.events.event_detection import (
    EVENT_DETECTION,
    EventDetectionConfig,
)
from src.tennis_scene.pipeline.imports.external_ball_geometry import PinnedBallCourt
from src.tennis_scene.pipeline.imports.external_ball_update import update_clip
from src.tennis_scene.pipeline.imports.scene_events import replay_scene_events
from src.tennis_scene.pipeline.orchestration.clip_inputs import PreparedDatasetClip
from src.tennis_scene.pipeline.orchestration.dataset_publication import (
    publish_annotation,
)
from src.tennis_scene.pipeline.runtime.batching import BatchConfig
from src.tennis_scene.pipeline.runtime.execution_plan import ExecutionPlan
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.player_identity.linking import ClipDescriptors, link_players
from src.tennis_scene.player_identity.linking_config import PlayerIdentityLinkingConfig
from src.tennis_scene.player_identity.remap_tracking import SelectedTrackRows
from src.tennis_scene.player_identity.saved_descriptors import (
    tracked_observation_descriptors,
)
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic

from .geometry import artifact_files, execute, geometry_config, scene_config_snapshot
from .progress import StageResult

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
    from src.tennis_scene.pipeline.video_court.store import VideoCourtArtifact
    from src.tennis_scene.pipeline.video_court_side.artifact import (
        VideoCourtSideArtifact,
    )

_BALL_FIELDS = (
    "ball_uv",
    "ball_vis",
    "ball_3d",
    "ball_3d_valid",
    "ball_rejection_code",
)


def candidates_and_tracks(
    match: MatchLayout,
    clip: PreparedDatasetClip,
    side: VideoCourtSideArtifact,
    players_per_side: int,
) -> StageResult:
    root = clip.inputs.scene_dir
    pin = PinnedCourtSide.load(
        match.court_side_store, side.digest, match.court_store, match.court_drift_store
    )
    inputs = read_saved_inputs(root, pin)
    candidates = reconstruct(inputs.observations, DEFAULT_CONFIG)
    pose = publish_candidates(
        root, root, inputs, candidates, DEFAULT_CONFIG, in_match=True
    )
    tracks = track_store(
        root,
        root,
        TrackingConfig(players_per_side=players_per_side),
        expected_artifact_id=pose.artifact_id,
        observations=root,
        in_match=True,
    )
    return StageResult((*artifact_files(root, pose), *artifact_files(root, tracks)))


def build_upstream_scenes(
    match: MatchLayout,
    clips: Sequence[PreparedDatasetClip],
    runtime: PipelineRuntimeConfig,
    court: VideoCourtArtifact,
    side: VideoCourtSideArtifact,
    code: str,
) -> StageResult:
    cfg = replace(
        runtime,
        video_court_side=geometry_config(match, match.court_side_store, side.digest),
    )
    executor = execute(
        clips,
        cfg,
        court=court,
        side=side,
        code=code,
        store_path=lambda clip: clip.inputs.scene_dir,
        targets=lambda _: ("scene_assembly",),
        scene=True,
    )
    files = [
        path
        for (clip_id, _), ref in executor.plan.references.items()
        for path in artifact_files(executor.plan.clips[clip_id].store.root, ref)
    ]
    pipeline_yaml = scene_config_snapshot(cfg)
    for clip in clips:
        key = clip.inputs.record.clip_id
        base = executor.output((key, "scene_assembly"))
        export = executor.plan.exports[key]
        publish_annotation(
            clip.inputs,
            base,
            pipeline_config_yaml=pipeline_yaml,
            publication_identity={
                "code": code,
                "shared_court": court.digest,
                "court_side": side.digest,
            },
            expected_scene=export,
        )
        files.extend((export, export.with_suffix(".metadata.json")))
    return StageResult(tuple(files))


def triangulate(
    match: MatchLayout,
    clip: PreparedDatasetClip,
    side: VideoCourtSideArtifact,
    code: str,
) -> StageResult:
    bounds, root = clip.inputs, clip.inputs.scene_dir
    geometry = PinnedBallCourt.load(
        match.court_side_store, side.digest, match.court_store, match.court_drift_store
    )
    output = update_clip(
        match.root,
        bounds.record,
        match.ball_positions_json(bounds.record.clip_name),
        geometry,
        code,
    )
    if not output["valid_3d"]:
        raise ValueError(
            f"{bounds.record.clip_id}: annotated ball has no valid triangulated frames"
        )
    store = StoreReader(root / "scene.json")
    nodes = ("external_ball_positions", "ball_triangulation", "scene_assembly")
    files = tuple(
        path
        for node in nodes
        for path in (root / store.references[node]["path"]).parent.iterdir()
        if path.is_file()
    )
    return StageResult(
        files, {key: output[key] for key in ("valid_3d", "frames", "geometry")}
    )


def build_tracked_scenes(
    clips: Sequence[PreparedDatasetClip],
    runtime: MultiviewSceneConfig,
    workspace: Path,
    code: str,
    players_per_side: int,
) -> StageResult:
    executions = []
    expected = {}
    settings = adapter_settings(runtime, code)
    for clip in clips:
        source_store = StoreReader(clip.inputs.scene_dir / "scene.json")
        source, frozen = read_inputs(
            clip.inputs,
            source_store,
            source_store,
            clip.inputs.scene_dir,
            players_per_side=players_per_side,
            threshold=runtime.human_vis_threshold,
            crops=runtime.crops,
        )
        prepared = prepare_store(
            MatchLayout(workspace / clip.inputs.record.match_id).clip_scene_dir(
                clip.inputs.record.clip_name
            ),
            source,
            frozen,
            source_store.index_path,
            settings,
        )
        expected[source.clip_id] = (prepared, clip)
        executions.append(
            make_clip_execution(prepared, runtime, code, prepare_only=False)
        )

    plan = ExecutionPlan(executions)
    executor = PlanExecutor(plan, batching=BatchConfig())

    def validate(key: str) -> None:
        prepared, clip = expected[key]
        clip.inputs.snapshot.assert_unchanged()
        if dual_sha256(prepared.legacy_index) != prepared.pins["legacy_index_sha256"]:
            raise ValueError(f"{key}: upstream scene changed during reconstruction")
        from src.tennis_scene.multiview_scene.report import scene_fields

        result = executor.output(plan.scene_key(key))
        ball = scene_fields(StoreReader(prepared.legacy_index), _BALL_FIELDS)
        if result.metadata["status"] != "ok" or any(
            not np.array_equal(getattr(result, name), value)
            for name, value in ball.items()
        ):
            raise ValueError(
                f"{key}: incomplete multiview scene or changed ball arrays"
            )

    executor.run(before_export=validate)
    return StageResult(
        tuple(
            path
            for spec in executions
            for path in spec.store.root.rglob("*")
            if path.is_file() and not path.name.endswith(".lock")
        )
    )


def adopt_tracked_scenes(
    match: MatchLayout,
    clips: Sequence[PreparedDatasetClip],
    workspace: Path,
) -> StageResult:
    change_publication(
        match.root, workspace, [clip.inputs.record for clip in clips], restore=False
    )
    return StageResult(
        tuple(
            path
            for clip in clips
            for path in (clip.inputs.scene_dir / "updates" / "multiview_scene").glob(
                "*.json"
            )
        )
    )


def publish_events(
    match: MatchLayout,
    clips: Sequence[PreparedDatasetClip],
    *,
    code: str,
    commit: str,
) -> StageResult:
    court_sides = {}
    files: list[Path] = []
    for clip in clips:
        root, key = clip.inputs.scene_dir, clip.inputs.record.clip_id
        _, archive, index = replay_scene_events(
            root,
            EventDetectionConfig("annotation", match_directory=match.root),
            code_commit=commit,
            code_identity=code,
        )
        store = StoreReader(root / "scene.json")
        pins = store.descriptor("multiview_scene_inputs")["identity"]["pins"]
        court_sides[key] = {
            "decision": store.descriptor("multiview_pose")["provenance"]["court_side"],
            "alignment": pins["alignment"],
        }
        event = index["artifacts"][EVENT_DETECTION]
        files.extend(
            path for path in (root / event["path"]).parent.iterdir() if path.is_file()
        )
        files.extend((archive, archive.with_suffix(".metadata.json")))
    summary = match.shared_scene_dir / "court_side.json"
    write_json_atomic(
        summary,
        {
            "schema": "tennis_scene.match_court_side",
            "schema_version": 1,
            "clips": court_sides,
        },
    )
    return StageResult((summary, *files))


def link_identities(
    match: MatchLayout,
    clips: Sequence[PreparedDatasetClip],
    runtime: PipelineRuntimeConfig,
    code: str,
) -> StageResult:
    from src.tennis_scene.pipeline.orchestration.identity_publication import (
        publish_tracked_video,
        recover_video_publication,
    )

    roots = {clip.inputs.record.clip_id: clip.inputs.scene_dir for clip in clips}
    recover_video_publication(match.player_identity_store, roots)
    pins = {}
    descriptors: list[ClipDescriptors] = []
    evidence = {}
    config = PlayerIdentityLinkingConfig.preset("match_default")
    for clip in clips:
        key, root = clip.inputs.record.clip_id, clip.inputs.scene_dir
        store = StoreReader(root / "scene.json")
        track = store.references[TRACKS_NODE]
        tracks = read_tracks(root, expected_artifact_id=track["artifact_id"])
        original = store.descriptor("multiview_scene_inputs")["identity"]["pins"]
        if original["tracking"] != track:
            raise ValueError(
                f"{key}: identity linking would consume different tracks from the scene"
            )
        manifest = json.loads(clip.inputs.manifest_path.read_text())
        appearance, receipt = tracked_observation_descriptors(
            clip.media.source,
            SelectedTrackRows.from_tracks(tracks),
            store,
            original["observations"],
            start_sec=manifest["global_start_sec"],
            tracking_sha256=track["sha256"],
            visibility_threshold=runtime.human_vis_threshold,
        )
        descriptors.append(appearance)
        evidence[key] = receipt
        pins[key] = track["sha256"]

    linking = link_players(descriptors, config, identity_scope=match.match_id)
    files = publish_tracked_video(
        match.player_identity_store,
        clips,
        linking,
        config,
        tracking=pins,
        evidence=evidence,
        code=code,
        pipeline_yaml=scene_config_snapshot(runtime),
    )
    return StageResult(files, {"anchor_clip_id": linking.anchor_clip_id})
