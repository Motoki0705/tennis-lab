"""Source-row alignment and bounded, separate model passes on CPU fakes."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from src.tennis_scene.pipeline.components.people import person_features as module
from tests.support.tennis_scene.pipeline.components.person_features_fixtures import (
    Encoder,
    inputs,
    reader,
)
from tests.unit.tennis_scene.pipeline.config_factories import (
    fake_encoder_spec,
    make_people_config,
    materialize_model_weights,
)


def test_pose_and_appearance_keep_rows_empty_frames_and_tail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    request = inputs(tmp_path)
    seen: list[int] = []
    class Pose:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            assert kwargs['precision'] == 'fp32'
            assert kwargs['flip_test'] == make_people_config(tmp_path).runtime.vitpose.flip_test
        def load(self) -> None: pass
        def unload(self) -> None: pass
        def predict(self, request: Any) -> Any:
            seen.extend(f for f, _ in request.frames_bgr)
            values = torch.zeros((len(request.bbx_xys), 17, 3))
            values[..., :2] = request.bbx_xys[:, None, :2]
            values[..., 2] = 1.4  # raw peak, never clipped to a probability
            return SimpleNamespace(keypoints=values)
    monkeypatch.setattr(module, 'ViTPosePose2D', Pose)
    monkeypatch.setattr(module, 'OpenCVVideoFrameReader', reader)
    pose = materialize_model_weights(module.PersonPoseFeaturesModule(make_people_config(tmp_path)))
    poses = pose.process(request)
    assert seen == list(range(5))
    np.testing.assert_array_equal(poses.keypoints[:, 0], np.array([[10, 19, 1.4], [43, 16, 1.4], [15, 25, 1.4], [46, 27, 1.4]], np.float32))
    Encoder.calls = []
    appearance = materialize_model_weights(module.PersonAppearanceFeaturesModule(fake_encoder_spec(Encoder), batch_size=3, capture_frame_sha256=True))
    features = appearance.process(module.PersonAppearanceFeaturesInput(request.video, request.detections))
    assert Encoder.calls == [3, 1]  # crosses frames, including an incomplete final batch
    for artifact in (poses, features):
        np.testing.assert_array_equal(artifact.frame_offsets, [0, 2, 2, 3, 4, 4])
        np.testing.assert_array_equal(artifact.source_rows, [3, 8, 11, 19])
    expected = np.array([[50, 24], [50, 53], [90, 26], [110, 55]], np.float32)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(features.embeddings[:, :2], expected, atol=1e-7)
    assert features.appearance_valid.all()
    images = list(reader())
    assert [digest.tobytes() for digest in features.frame_sha256] == [
        sha256(images[frame].frame.tobytes()).digest() if frame in (0, 2, 3) else bytes(32) for frame in range(5)]


@pytest.mark.parametrize('stage', ['pose', 'appearance'])
def test_no_detections_preserves_timeline_without_loading_models(tmp_path: Path, stage: str) -> None:
    request = inputs(tmp_path)
    empty = replace(request.detections, frame_offsets=np.zeros(6, np.int64), boxes_xyxy=np.empty((0, 4), np.float32),
                    confidence=np.empty(0, np.float32), source_rows=np.empty(0, np.int64))
    # Provenance needs declared asset hashes even when no model/video is loaded.
    result: module.PersonPoseFeaturesOutput | module.PersonAppearanceFeaturesOutput
    if stage == 'pose':
        pose = materialize_model_weights(module.PersonPoseFeaturesModule(make_people_config(tmp_path)))
        result = pose.process(replace(request, detections=empty))
    else:
        appearance = materialize_model_weights(module.PersonAppearanceFeaturesModule(fake_encoder_spec(lambda: pytest.fail('must not load'))))
        result = appearance.process(module.PersonAppearanceFeaturesInput(request.video, empty))
    assert len(result.source_rows) == 0 and result.frame_offsets.tolist() == [0] * 6


@pytest.mark.parametrize('bad_reader', ['short', 'reordered', 'size'])
def test_feature_pass_rejects_decode_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_reader: str) -> None:
    packets = list(reader())
    if bad_reader == 'short':
        packets.pop()
    elif bad_reader == 'reordered':
        packets[1], packets[2] = packets[2], packets[1]
    else:
        packets[2].frame = packets[2].frame[:20]
    monkeypatch.setattr(module, 'OpenCVVideoFrameReader', lambda *a, **kw: packets)
    component = materialize_model_weights(module.PersonAppearanceFeaturesModule(fake_encoder_spec(Encoder), batch_size=3))
    with pytest.raises(ValueError, match='timeline|order|size'):
        request = inputs(tmp_path)
        component.process(module.PersonAppearanceFeaturesInput(request.video, request.detections))


def test_appearance_invalid_crops_stay_masked_and_unprompted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    request = inputs(tmp_path)
    boxes = request.detections.boxes_xyxy.copy()
    boxes[1] = [80, 4, 100, 20]  # entirely outside the decoded image
    detections = replace(request.detections, boxes_xyxy=boxes)
    monkeypatch.setattr(module, 'OpenCVVideoFrameReader', reader)
    Encoder.calls = []
    component = materialize_model_weights(module.PersonAppearanceFeaturesModule(fake_encoder_spec(Encoder), batch_size=2))
    result = component.process(module.PersonAppearanceFeaturesInput(request.video, detections))
    assert Encoder.calls == [2, 1]
    assert result.appearance_valid.tolist() == [True, False, True, True]
    assert not result.embeddings[1].any()
