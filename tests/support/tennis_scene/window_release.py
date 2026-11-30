"""Publish a small detector-window release without model inference."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np

from src.tennis_scene.clip_studio.export import (
    CameraExportPlan,
    ClipExportPlan,
    build_clip_manifest,
)
from src.tennis_scene.generate_dataset.manifest import (
    load_dataset_manifest,
    register_exported_clip,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.orchestration.clip_inputs import (
    InputSnapshot,
    PreparedDatasetClip,
    SourceInputs,
    resolve_dataset_clip,
)
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.player_identity.descriptors import ClipAppearance
from src.tennis_scene.player_identity.export import write_pipeline_identity_outputs
from src.tennis_scene.player_identity.linking import ClipDescriptors, link_players
from src.tennis_scene.player_identity.linking_config import (
    CLIP_CACHED,
    PlayerIdentityLinkingConfig,
)
from src.tennis_scene.player_identity.sidecars import IDENTITY_FEATURES_NODE
from src.tennis_scene.schema import SceneResult, validate_scene_result_arrays
from src.tennis_scene.unsegmented.release import (
    _stage_clip,
    _write_release_manifest,
    publish_tracked_identity_features,
)
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.io import json_value, load_json
from src.utils.video import VideoInfo
from tests.support.tennis_scene.analytics_ingest import digest, write_json
from tests.support.tennis_scene.auto_scene import FPS, FRAMES, ace_arrays

CLIP_ID = "video_000/window_0010000"
DATASET_ID = "meiji_4cam"
CAMERAS = ("cam0", "cam1")
START = 10.0


def detector_window_media(tmp_path: Path) -> PreparedDatasetClip:
    dataset = tmp_path / "media-dataset"
    clip_dir = dataset / "videos/video_000/clips/window_0010000"
    clip_dir.mkdir(parents=True)
    (clip_dir / "media").mkdir()
    info = VideoInfo(FPS, 30, 20, 1000)
    plans = []
    videos = []
    for camera in CAMERAS:
        path = clip_dir / "media" / f"{camera}.mp4"
        path.write_bytes(camera.encode())
        first = round(START * FPS)
        plans.append(
            CameraExportPlan(
                camera, path, 0.0, info, tuple(range(first, first + FRAMES))
            )
        )
        videos.append(SourceVideo(camera, path, digest(path), FRAMES, FPS, 30, 20))
    plan = ClipExportPlan(
        DATASET_ID,
        "video_000",
        "window_0010000",
        START,
        START + FRAMES / FPS,
        FPS,
        30,
        20,
        FRAMES,
        tuple(plans),
    )
    manifest_path = clip_dir / "clip.json"
    write_json(manifest_path, build_clip_manifest(plan))
    register_exported_clip(dataset, manifest_path)
    recorded = resolve_dataset_clip(
        dataset, load_dataset_manifest(dataset).clips[CLIP_ID]
    )
    return PreparedDatasetClip(
        recorded,
        SourceInputs(
            ClipSource(CLIP_ID, tuple(videos)), InputSnapshot(recorded.snapshot.files)
        ),
    )


def _scene() -> SceneResult:
    arrays = ace_arrays()
    player, ball = arrays["player_valid"], arrays["ball_3d_valid"]
    return SceneResult(
        num_frames=FRAMES,
        fps=FPS,
        width=30,
        height=20,
        court_kp=np.zeros((2, FRAMES, 14, 2), np.float32),
        court_vis=np.zeros((2, FRAMES, 14), np.float32),
        player_yaw=np.zeros((2, FRAMES), np.float32),
        human_kp_2d=np.zeros((2, 2, FRAMES, 17, 2), np.float32),
        human_kp_vis=np.zeros((2, 2, FRAMES, 17), np.float32),
        ball_uv=np.zeros((2, FRAMES, 2), np.float32),
        ball_vis=np.broadcast_to(ball, (2, FRAMES)),
        player_observed=player,
        player_heading_valid=player,
        player_smpl_valid=np.zeros_like(player),
        player_rejection_code=np.zeros((2, FRAMES), np.uint8),
        player_kp_3d_rejection_code=np.zeros((2, FRAMES, 17), np.uint8),
        ball_rejection_code=(~ball).astype(np.uint8),
        metadata={
            "dataset_clip_id": CLIP_ID,
            "scene_schema_version": 2,
            "court_reference": {"camera_id": "cam0"},
        },
        **arrays,
    )


def detector_window_release(
    tmp_path: Path,
    *,
    scene_version: int = 2,
    omit_feature_origin: bool = False,
) -> tuple[Path, str, dict[str, str], Path, str, Path]:
    clip = detector_window_media(tmp_path)
    store = ClipStore(tmp_path / "store", json_value(clip.media.source))
    scene = _scene()
    validate_scene_result_arrays(scene)
    if scene_version != 2:
        scene = replace(
            scene, metadata={**scene.metadata, "scene_schema_version": scene_version}
        )
    scene_ref = store.publish(
        "scene_assembly",
        scene,
        ArtifactCodec(SceneResult),
        schema="scene_result",
        version=2,
        dependencies={},
        identity={"assembly": "fixture"},
        provenance={"origin": "component"},
    )
    assert scene.player_track_ids is not None
    appearance = ClipAppearance(
        scene.player_track_ids,
        CAMERAS,
        CLIP_CACHED,
        "3" * 64,
        np.repeat(np.eye(2, dtype=np.float64).reshape(2, 1, 1, 2), 2, axis=1),
        np.ones((2, 2, 1), bool),
        np.ones(2, np.float64),
    )
    publish_tracked_identity_features(store, scene_ref, appearance, {})
    root = tmp_path / "release"
    sums: dict[str, str] = {}
    row, (clip_pin, feature_reference) = _stage_clip(
        root, clip, StoreReader(store.root / "scene.json"), sums
    )
    if omit_feature_origin:
        feature = cast(dict[str, Any], feature_reference)
        index = root / row["scene"]["path"]
        descriptor = index.parent / feature["path"]
        body = load_json(descriptor)
        del body["provenance"]
        write_json(descriptor, body)
        feature["sha256"] = sums[descriptor.relative_to(root).as_posix()] = digest(
            descriptor
        )
        doc = load_json(index)
        doc["artifacts"][IDENTITY_FEATURES_NODE] = feature
        write_json(index, doc)
        row["scene"]["sha256"] = sums[row["scene"]["path"]] = digest(index)

    config = PlayerIdentityLinkingConfig.preset("match_default")
    links = link_players(
        [ClipDescriptors(CLIP_ID, START, appearance)],
        config,
        identity_scope=f"{DATASET_ID}/video_000",
    )
    directory = root / "identity"
    link_pins = write_pipeline_identity_outputs(
        directory, links, config, inputs={CLIP_ID: (clip_pin, feature_reference)}
    )
    pin = _write_release_manifest(
        root, f"{DATASET_ID}/auto-windows-v1", [row], {}, sums
    )
    settings = tmp_path / "settings.json"
    write_json(
        settings,
        {
            "rules": {"type": "soft_tennis", "match_games": 9},
            "match_format": "singles",
            "team_a_court_side": 1,
            "first_server": "A",
            "initial_score": {"games": [0, 0], "points": [0, 0]},
        },
    )
    return (
        root,
        pin,
        {CLIP_ID: scene_ref.sha256},
        directory,
        link_pins.links_sha256,
        settings,
    )
