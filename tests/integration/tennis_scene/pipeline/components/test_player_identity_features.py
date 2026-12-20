from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from src.tasks.person_tracking.features import FeatureConfig
from src.tennis_scene.pipeline.components.people import kpr_identity_features as kpr
from src.tennis_scene.pipeline.components.people.player_identity_features import (
    IdentityFeaturesInput,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import InferenceRuntime
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.player_identity.descriptors import ClipAppearance
from src.utils.io import json_value
from tests.support.tennis_scene.pipeline.components.player_identity_features_fixtures import (
    input_clip as input_clip,
)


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
