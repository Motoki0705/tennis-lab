"""Build an on-disk match with automatic observations for analytics and Web tests."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import generate_match_manifest
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import export_scene
from src.tennis_scene.player_identity.descriptors import ClipAppearance
from src.tennis_scene.player_identity.export import write_pipeline_identity_outputs
from src.tennis_scene.player_identity.linking import ClipDescriptors, link_players
from src.tennis_scene.player_identity.linking_config import (
    CLIP_CACHED,
    PlayerIdentityLinkingConfig,
)
from src.tennis_scene.player_identity.sidecars import IDENTITY_FEATURES_NODE
from src.tennis_scene.schema import SceneResult
from src.utils.io import json_value
from tests.support.tennis_scene.analytics_ingest import digest, write_json
from tests.support.tennis_scene.auto_scene import FPS, FRAMES, LANDING, ace_arrays
from tests.support.tennis_scene.video_dataset import add_clip


def scene_for_observations(clip_id: str) -> SceneResult:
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
            "dataset_clip_id": clip_id,
            "scene_schema_version": 2,
            "court_reference": {"camera_id": "cam0"},
        },
        **arrays,
    )


def _observation_clip(
    layout: MatchLayout, name: str, *, start: float, held: bool,
) -> tuple[str, Path, dict[str, Any], ClipDescriptors, tuple[str, object]]:
    clip_id = layout.clip_id(name)
    add_clip(layout.root, clip_id, frames=FRAMES, fps=FPS, cameras=2, width=30, height=20)
    clip_path = layout.clip_json(name)
    clip = json.loads(clip_path.read_bytes())
    # Preserve the observed timeline, including overlaps across clips.
    clip.update(global_start_sec=start, global_end_sec=start + FRAMES / FPS)
    for row in clip["cameras"]:
        row["source_frame_start"] = round(start * FPS)
        row["source_frame_end"] = row["source_frame_start"] + FRAMES - 1
    write_json(clip_path, clip)
    videos = tuple(
        SourceVideo(camera, media, digest(media), FRAMES, FPS, 30, 20)
        for camera in clip["camera_ids"]
        for media in (layout.clip_video(name, camera),)
    )
    store = ClipStore(layout.clip_scene_dir(name), json_value(ClipSource(clip_id, videos)))
    scene = scene_for_observations(clip_id)
    if held:
        assert scene.ball_3d_valid is not None and scene.ball_3d is not None
        valid = scene.ball_3d_valid.copy()
        valid[LANDING - 4 :] = False
        assert scene.ball_rejection_code is not None
        rejection = scene.ball_rejection_code.copy()
        rejection[~valid] = 1
        positions = scene.ball_3d.copy()
        positions[~valid] = 0
        scene = replace(
            scene, ball_3d=positions, ball_3d_valid=valid, ball_rejection_code=rejection,
            ball_vis=np.broadcast_to(valid, (len(videos), FRAMES)),
        )
    assembly = store.publish(
        "scene_assembly", scene, ArtifactCodec(SceneResult), schema="scene_result",
        version=2, dependencies={}, identity={"assembly": "fixture"}, provenance={"origin": "component"},
    )
    assert scene.player_track_ids is not None
    appearance = ClipAppearance(
        scene.player_track_ids, tuple(video.camera_id for video in videos), CLIP_CACHED, "3" * 64,
        np.repeat(np.eye(2, dtype=np.float64).reshape(2, 1, 1, 2), len(videos), axis=1),
        np.ones((2, len(videos), 1), bool), np.ones(2, np.float64),
    )
    features = store.publish(
        IDENTITY_FEATURES_NODE, appearance, ArtifactCodec(ClipAppearance),
        schema="clip_player_identity_features", version=1,
        dependencies={"scene": assembly}, identity={"appearance": "fixture"},
        provenance={"origin": "component"},
    )
    archive = export_scene(store, scene, assembly, node="scene_assembly")
    config = store.root / "configs/effective.yaml"
    write_json(config, {})
    marker = {
        "clip_id": clip_id, "clip_manifest_sha256": digest(clip_path),
        "media_sha256": {video.camera_id: video.sha256 for video in videos},
        "scene_index": "scene.json", "scene_result": str(archive.relative_to(store.root)),
        "pipeline_config": str(config.relative_to(store.root)),
    }
    return assembly.sha256, store.root, marker, ClipDescriptors(clip_id, start, appearance), (digest(clip_path), json_value(features))


def auto_observations(
    tmp_path: Path, *, overlapping: bool = False,
    include_held: bool = False, held_opening: bool = False,
) -> tuple[Path, str, dict[str, str], Path, str, Path]:
    layout = MatchLayout(tmp_path / "match_001")
    clips = [_observation_clip(layout, "clip_000", start=10.0, held=held_opening)]
    if overlapping or include_held:
        clips.append(_observation_clip(
            layout, "clip_001", start=10.0 if overlapping else 20.0, held=include_held,
        ))
    write_json(layout.evaluation_splits_json, {
        "schema_version": 1, "match_id": layout.match_id,
        "splits": {"train": [store.parent.name for _, store, _, _, _ in clips], "val": [], "test": []},
    })
    config = PlayerIdentityLinkingConfig.preset("match_default")
    links = link_players(
        [descriptors for _, _, _, descriptors, _ in clips], config, identity_scope=layout.match_id,
    )
    staged = tmp_path / "link-staging"
    pins = write_pipeline_identity_outputs(
        staged, links, config, inputs={marker["clip_id"]: binding for _, _, marker, _, binding in clips},
    )
    directory = layout.player_identity_store / pins.links_sha256
    directory.parent.mkdir(parents=True)
    staged.rename(directory)
    for _, store, marker, _, _ in clips:
        write_json(store / "annotation.json", {**marker, "player_identity_links_sha256": pins.links_sha256})
    generate_match_manifest(layout.root)
    pin = digest(layout.manifest_json)
    assert pins.open(directory).links["base_manifest_sha256"] != pin
    assert not list(layout.root.rglob("event_detection.json"))
    settings = tmp_path / "settings.json"
    write_json(settings, {
        "rules": {"type": "soft_tennis", "match_games": 9},
        "match_format": "singles", "team_a_court_side": 1, "first_server": "A",
        "initial_score": {"games": [0, 0], "points": [0, 0]},
    })
    return layout.root, pin, {marker["clip_id"]: sha for sha, _, marker, _, _ in clips}, directory, pins.links_sha256, settings
