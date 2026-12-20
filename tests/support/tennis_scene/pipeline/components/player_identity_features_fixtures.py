from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tasks.person_tracking.sequence import TrackEvidence
from src.tennis_scene.pipeline.components.people.identity import PlayerIdentitiesOutput
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonAppearanceFeaturesOutput,
    PersonPoseFeaturesOutput,
)
from src.tennis_scene.pipeline.components.people.person_tracking import (
    PersonTrackingOutput,
)
from src.tennis_scene.pipeline.components.people.player_identity_features import (
    IdentityCameraInput,
    IdentityFeaturesInput,
)
from src.tennis_scene.pipeline.components.people.player_selection import (
    PlayerSelectionOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.schema import SceneResult
from src.utils.geometry.keypoints import normalize_keypoints


@pytest.fixture
def input_clip(tmp_path: Path) -> IdentityFeaturesInput:
    frames = 6
    video = SourceVideo("cam7", tmp_path / "fixture.avi", "a" * 64, frames, 30.0, 96, 128)
    source = ClipSource("video/clip_002", (video,))
    offsets: NDArray[np.int64] = np.arange(0, 2 * (frames + 1), 2, dtype=np.int64)
    rows: NDArray[np.int64] = np.arange(10, 10 + 3 * frames * 2, 3, dtype=np.int64)
    boxes = np.tile(np.array([[0, 10, 35, 100], [17, 12, 47, 112]], np.float32), (frames, 1))
    pose: NDArray[np.float32] = np.zeros((frames, 2, 17, 3), np.float32)
    pose[:, :, :, 0] = np.linspace(15, 25, 17)[None, None, :] + np.array([0., 6.])[None, :, None]
    pose[:, :, :, 1] = np.linspace(29, 91, 17)
    pose[:, :, :, 2] = 0.8
    vectors: NDArray[np.float32] = np.zeros((frames, 2, 1280), np.float32)
    vectors[:, 0, 0] = vectors[:, 1, 1] = 1
    vectors[[1, 4]] = 0
    vectors[[1, 4], :, 2] = 1   # Excluded by the four uniformly spaced samples.
    valid: NDArray[np.bool_] = np.ones(frames * 2, bool)
    detection = PersonDetectionOutput(video.camera_id, offsets, boxes, np.ones(frames * 2, np.float32), rows)
    poses = PersonPoseFeaturesOutput(video.camera_id, offsets, rows, pose.reshape(-1, 17, 3), "b" * 64, "c" * 64)
    features = PersonAppearanceFeaturesOutput(video.camera_id, offsets, rows, vectors.reshape(-1, 1280),
        valid, "clipreid_vitb16_market1501", "d" * 64, "e" * 64, np.zeros((frames, 32), np.uint8))
    track_ids = np.array([9, 17], np.int64)
    observed: NDArray[np.bool_] = np.ones((2, frames), bool)
    evidence = TrackEvidence(rows.reshape(-1, 2).T, pose.transpose(1, 0, 2, 3), vectors.transpose(1, 0, 2),
                             valid.reshape(-1, 2).T, features.encoder, features.encoder_identity)
    tracks = PersonTrackingOutput(video.camera_id, track_ids, boxes.reshape(-1, 2, 4).transpose(1, 0, 2),
                                  observed, ((9,), (17,)), (), evidence)
    selection = PlayerSelectionOutput(video.camera_id, track_ids, observed, tracks,
                                      np.broadcast_to(np.arange(2, dtype=np.int64)[:, None], (2, frames)), {})
    associations = PlayerIdentitiesOutput(source.camera_ids, track_ids[None],
        np.broadcast_to(np.array([204, 301], np.int64)[None, :, None], (1, 2, frames)), {})
    p_axis = pose.transpose(1, 0, 2, 3)[::-1, None]
    scene = SceneResult(frames, video.fps, video.width, video.height,
        np.zeros((1, frames, 14, 2), np.float32), np.zeros((1, frames, 14), np.float32),
        np.zeros((2, frames, 3), np.float32), np.zeros((2, frames), np.float32),
        player_track_ids=np.array([301, 204], np.int32),
        human_kp_2d=normalize_keypoints(p_axis[..., :2], video.width, video.height), human_kp_vis=p_axis[..., 2],
        metadata={"dataset_clip_id": source.clip_id, "camera_ids": list(source.camera_ids)})
    return IdentityFeaturesInput(source, scene, associations, (IdentityCameraInput(video, detection, poses, selection, features),))
