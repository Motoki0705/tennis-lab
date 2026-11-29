"""Exact per-detection cache alignment and prompted crop construction."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from src.tasks.person_tracking.features import FeatureConfig
from src.tasks.person_tracking.sequence import TrackEvidence
from src.tennis_scene.pipeline.components.people import kpr_identity_features as kpr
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
    CachedClipIdentityFeatures,
    IdentityCameraInput,
    IdentityFeaturesInput,
)
from src.tennis_scene.pipeline.components.people.player_selection import (
    PlayerSelectionOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.runtime.inference_runtime import InferenceRuntime
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.player_identity.descriptors import ClipAppearance
from src.tennis_scene.schema import SceneResult
from src.utils.geometry.keypoints import normalize_keypoints
from src.utils.io import json_value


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


def test_clip_features_use_the_observed_source_row_and_quality(input_clip: IdentityFeaturesInput) -> None:
    result = CachedClipIdentityFeatures(input_clip.source.camera_ids, 4).process(input_clip)
    np.testing.assert_array_equal(result.track_ids, [301, 204])
    np.testing.assert_array_equal(result.embeddings[:, 0, 0, :3], [[0, 1, 0], [1, 0, 0]])
    iou = (18 * 88) / (35 * 90 + 30 * 100 - 18 * 88)
    base = np.exp(-3 * iou)
    np.testing.assert_allclose(result.quality, [100 / 120 * base, 90 / 120 * 0.35 * base], rtol=1e-6)


def test_clip_quality_is_equal_for_the_same_visible_joints_at_different_confidence(input_clip: IdentityFeaturesInput) -> None:
    (camera,) = input_clip.cameras
    tracks = camera.selection.tracks
    assert tracks.evidence is not None and input_clip.scene.human_kp_vis is not None
    poses = camera.poses.keypoints.copy()
    poses[..., 2] = 0.5
    evidence_poses = tracks.evidence.require_poses().copy()
    evidence_poses[..., 2] = 0.5
    softened_tracks = replace(tracks, evidence=replace(tracks.evidence, poses=evidence_poses))
    softened = replace(input_clip, cameras=(replace(
        camera, poses=replace(camera.poses, keypoints=poses),
        selection=replace(camera.selection, tracks=softened_tracks),
    ),), scene=replace(input_clip.scene, human_kp_vis=np.full_like(input_clip.scene.human_kp_vis, 0.5)))
    component = CachedClipIdentityFeatures(input_clip.source.camera_ids, 4)
    np.testing.assert_array_equal(component.process(softened).quality, component.process(input_clip).quality)


@pytest.mark.parametrize("tampered,reason", [
    ("encoder", "track encoder identity"),
    ("box", "boxes disagree"),
    ("row", "out of frame"),
    ("features", "appearance values disagree"),
])
def test_cached_adapter_refuses_unproven_correspondence(input_clip: IdentityFeaturesInput, tampered: str, reason: str) -> None:
    camera = input_clip.cameras[0]
    app, tracks = camera.appearance, camera.selection.tracks
    assert app is not None and tracks.evidence is not None
    if tampered == "encoder":
        camera = replace(camera, appearance=replace(app, encoder_identity="0" * 64))
    elif tampered == "box":
        camera = replace(camera, detections=replace(camera.detections, boxes_xyxy=camera.detections.boxes_xyxy + 1))
    elif tampered == "row":
        wrong = tracks.evidence.detection_rows.copy()
        wrong[0, 0] = wrong[1, 1]
        track = replace(tracks, evidence=replace(tracks.evidence, detection_rows=wrong))
        camera = replace(camera, selection=replace(camera.selection, tracks=track))
    else:
        camera = replace(camera, appearance=replace(app, embeddings=app.embeddings[:, ::-1]))
    with pytest.raises(ValueError, match=reason):
        CachedClipIdentityFeatures(input_clip.source.camera_ids, 4).process(replace(input_clip, cameras=(camera,)))


def test_prompted_kpr_decodes_rgb_and_persists_native_parts(input_clip: IdentityFeaturesInput, tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    (video,) = input_clip.source.videos
    writer = cv2.VideoWriter(str(video.path), cv2.VideoWriter.fourcc(*"MJPG"), video.fps, (video.width, video.height))
    assert writer.isOpened()
    try:
        image = np.broadcast_to(np.array([15, 70, 190], np.uint8), (video.height, video.width, 3)).copy()
        for _ in range(video.num_frames):
            writer.write(image)
    finally:
        writer.release()

    # Three fully visible detections fall inside the target crops and precede the selected tracks.
    # Their rows must never displace either selected player from the negatives.
    (camera,) = input_clip.cameras
    frames = video.num_frames
    detections = camera.detections
    boxes = detections.boxes_xyxy.reshape(frames, 2, 4)
    poses = camera.poses.keypoints.reshape(frames, 2, 17, 3)
    extra_poses = np.repeat(poses[:, :1], 3, axis=1)
    extra_poses[..., 2] = 1.0
    offsets: NDArray[np.int64] = np.arange(0, 5 * (frames + 1), 5, dtype=np.int64)
    rows: NDArray[np.int64] = np.arange(5 * frames, dtype=np.int64)
    tracks = camera.selection.tracks
    assert tracks.evidence is not None
    selected = replace(tracks, evidence=replace(tracks.evidence, detection_rows=rows.reshape(frames, 5)[:, 3:].T))
    input_clip = replace(input_clip, cameras=(replace(
        camera,
        detections=replace(detections, frame_offsets=offsets, source_rows=rows,
                           boxes_xyxy=np.concatenate((np.repeat(boxes[:, :1], 3, axis=1), boxes), axis=1).reshape(-1, 4),
                           confidence=np.ones(5 * frames, np.float32)),
        poses=replace(camera.poses, frame_offsets=offsets, source_rows=rows,
                      keypoints=np.concatenate((extra_poses, poses), axis=1).reshape(-1, 17, 3)),
        selection=replace(camera.selection, tracks=selected),
        appearance=None,
    ),))

    batches = []

    class FakeKpr:
        input_size = (384, 128)

        def __init__(self, checkpoint: Path, device: str) -> None:
            assert checkpoint.read_text() == "fixture" and device == "cpu"

        def extract(self, crops: torch.Tensor, positive: np.ndarray, negative: np.ndarray):
            assert crops.shape == (8, 3, 384, 128)
            assert float(crops[0, 0].mean()) > float(crops[0, 2].mean())
            np.testing.assert_allclose(positive[..., 2], 0.8)
            np.testing.assert_allclose(negative[:, 0, :, 2], 0.8)
            assert (negative[:, 1:] == 0).all()
            assert (np.abs(negative[:, 0, 8, 0] - positive[:, 8, 0]) > 0.1).all()
            batches.append(len(crops))
            out = torch.zeros(len(crops), 6, 512)
            out[:, 2, 5] = 1
            return out, out.any(dim=-1), torch.empty(0)

    monkeypatch.setattr(kpr, "KprEncoder", FakeKpr)
    checkpoint = tmp_path / "kpr.pth"
    with pytest.raises(FileNotFoundError, match="kpr_2d_prompted"):
        kpr.KprIdentityFeatures((video.camera_id,), 4, checkpoint=checkpoint, device="cpu", feature_config=FeatureConfig())
    checkpoint.write_text("fixture")
    module = kpr.KprIdentityFeatures((video.camera_id,), 4, checkpoint=checkpoint, device="cpu", feature_config=FeatureConfig())
    key = (input_clip.source.clip_id, module.io.name)
    with InferenceRuntime({key: module.model_specs()}, cleanup=lambda _: None) as runtime, runtime.node(key) as models:
        result = module.process_with_models(input_clip, models)
    assert batches == [8]
    store = ClipStore(tmp_path / "store", json_value(input_clip.source))
    codec = ArtifactCodec(ClipAppearance)
    ref = store.publish(module.io.name, result, codec, schema=module.io.output_schema, version=module.io.version,
                        identity={"encoder": result.encoder}, dependencies={}, provenance={"origin": "component"})
    saved = store.load(ref, codec)
    assert saved.encoder == "kpr_2d_prompted"
    np.testing.assert_array_equal(saved.visible[:, 0], np.tile([False, False, True, False, False, False], (2, 1)))
    np.testing.assert_array_equal(saved.embeddings[:, 0, 2, 5], [1.0, 1.0])
