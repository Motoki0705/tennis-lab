"""Build a fixture in the saved detector-window release format."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from src.tennis_scene.generate_dataset.manifest import (
    AUTO_WINDOW_RELEASE_SCHEMA,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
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
from src.utils.io import json_value, load_json
from tests.support.tennis_scene.analytics_ingest import (
    _ref,
    digest,
    write_json,
    write_sums,
)
from tests.support.tennis_scene.auto_scene import FPS, FRAMES, ace_arrays

DATASET_ID = "meiji_4cam"
VIDEO_ID = "video_000"
CLIP_NAME = "window_0010000"
CLIP_ID = f"{VIDEO_ID}/{CLIP_NAME}"
CAMERAS = ("cam0", "cam1")
START = 10.0


def _write_clip_media(root: Path) -> tuple[ClipSource, Path]:
    clip_dir = root / "videos" / VIDEO_ID / "clips" / CLIP_NAME
    (clip_dir / "media").mkdir(parents=True)
    camera_metadata = []
    videos = []
    first = round(START * FPS)
    for camera in CAMERAS:
        path = clip_dir / "media" / f"{camera}.mp4"
        path.write_bytes(camera.encode())
        camera_metadata.append({
            "camera_id": camera, "video": f"media/{camera}.mp4", "source_path": str(path),
            "offset_sec": 0.0, "source_fps": FPS, "source_frame_start": first,
            "source_frame_end": first + FRAMES - 1, "letterbox": None,
        })
        videos.append(SourceVideo(camera, path, digest(path), FRAMES, FPS, 30, 20))
    clip_json = clip_dir / "clip.json"
    write_json(clip_json, {
        "version": 2, "dataset_id": DATASET_ID, "video_id": VIDEO_ID, "clip_id": CLIP_ID,
        "clip_name": CLIP_NAME, "fps": FPS, "width": 30, "height": 20, "num_frames": FRAMES,
        "global_start_sec": START, "global_end_sec": START + FRAMES / FPS,
        "camera_ids": list(CAMERAS), "video_paths": [x["video"] for x in camera_metadata],
        "cameras": camera_metadata, "sync_source": "fixture",
        "exported_at": "2026-01-01T00:00:00Z",
    })
    return ClipSource(CLIP_ID, tuple(videos)), clip_json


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
    root = tmp_path / "release"
    source, clip_json = _write_clip_media(root)
    store = ClipStore(clip_json.parent / "scene", json_value(source))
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
    feature_ref = store.publish(
        IDENTITY_FEATURES_NODE,
        appearance,
        ArtifactCodec(ClipAppearance),
        schema="clip_player_identity_features",
        version=1,
        dependencies={"scene": scene_ref},
        identity={"appearance": "fixture"},
        provenance={} if omit_feature_origin else {"origin": "component"},
    )

    config = PlayerIdentityLinkingConfig.preset("match_default")
    links = link_players(
        [ClipDescriptors(CLIP_ID, START, appearance)],
        config,
        identity_scope=f"{DATASET_ID}/{VIDEO_ID}",
    )
    clip_ref = _ref(clip_json, root)
    directory = root / "identity"
    link_pins = write_pipeline_identity_outputs(
        directory,
        links,
        config,
        inputs={CLIP_ID: (clip_ref["sha256"], json_value(feature_ref))},
    )
    clip_row = {
        "clip_id": CLIP_ID,
        "fps": FPS,
        "frames": FRAMES,
        "clip_json": clip_ref,
        "scene": {
            **_ref(store.index_path, root),
            "source_sha256": store.source_key,
            "revision": load_json(store.index_path)["revision"],
        },
        "cameras": [
            {
                **_ref(video.path, root),
                "camera_id": video.camera_id,
                "fps": video.fps,
                "num_frames": video.num_frames,
            }
            for video in source.videos
        ],
    }
    manifest = root / "manifest.json"
    write_json(
        manifest,
        {
            "schema": AUTO_WINDOW_RELEASE_SCHEMA,
            "benchmark_id": f"{DATASET_ID}/auto-windows-v1",
            "scene_schema_version": 2,
            "clips": [clip_row],
            "totals": {"clips": 1},
            "provenance": {},
        },
    )
    write_sums(root)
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
        digest(manifest),
        {CLIP_ID: scene_ref.sha256},
        directory,
        link_pins.links_sha256,
        settings,
    )
