from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from src.tasks.person_tracking.sequence import TrackingConfig
from src.tennis_scene.pipeline.components.people import person_features, pose_estimation
from src.tennis_scene.pipeline.components.people import person_tracking as module
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.contracts import SourceVideo
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from tests.unit.tennis_scene.pipeline.config_factories import (
    fake_encoder_spec,
    make_people_config,
    materialize_model_weights,
)


@pytest.mark.parametrize('precision', ['fp32', 'bf16', 'fp16'])
def test_pipeline_consumes_detection_features_once_and_reuses_pose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, precision: str) -> None:
    calls: list[int] = []
    class Pose:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            assert kwargs['precision'] == precision
        def predict(self, request: Any) -> Any:
            calls.append(1)
            list(request.frames_bgr)
            values = torch.zeros((len(request.bbx_xys), 17, 3))
            values[..., 0], values[..., 1], values[..., 2] = 30., 60., 1.4
            return SimpleNamespace(keypoints=values)
        def load(self) -> None:
            pass
        def unload(self) -> None:
            pass
    class Encoder:
        name = 'clipreid_vitb16_market1501'
        input_size = (32, 16)
        def embed(self, crops: torch.Tensor) -> torch.Tensor:
            result = torch.zeros((len(crops), 1280))
            result[:, 0] = 1
            return result
    class Link:
        def __init__(self, path: Path) -> None:
            pass
        def links(self, boxes: np.ndarray, observed: np.ndarray) -> tuple[dict[int, int], list[Any]]:
            return {i: i for i in range(len(boxes))}, []
    monkeypatch.setattr(person_features, 'ViTPosePose2D', Pose)
    monkeypatch.setattr(module, 'AFLink', Link)
    monkeypatch.setattr(person_features, 'OpenCVVideoFrameReader', lambda *a, **k:
        [SimpleNamespace(index=i, frame=np.zeros((180, 180, 3), np.uint8)) for i in range(5)])
    video = SourceVideo('cam0', tmp_path / 'unused.mp4', 'hash', 5, 30., 180, 180)
    detections = PersonDetectionOutput('cam0', np.arange(6, dtype=np.int64),
        np.tile(np.array([[10, 20, 50, 120]], np.float32), (5, 1)), np.full(5, .9, np.float32),
        np.array([0, 2, 4, 6, 8], np.int64))
    people = make_people_config(tmp_path)
    people = replace(people, runtime=replace(people.runtime, device='cuda' if precision == 'fp16' else 'cpu',
        vitpose=replace(people.runtime.vitpose, precision=precision)))
    feature_node = person_features.PersonPoseFeaturesModule(people)
    assert feature_node.model_specs()['pose'].dtype == {'fp32': 'float32', 'bf16': 'bfloat16', 'fp16': 'float16'}[precision]
    poses = materialize_model_weights(person_features.PersonPoseFeaturesModule(people)).process(person_features.PersonFeaturesInput(video, detections))
    appearance = materialize_model_weights(person_features.PersonAppearanceFeaturesModule(fake_encoder_spec(Encoder))).process(
        person_features.PersonAppearanceFeaturesInput(video, detections))
    tracker = module.PersonTrackingModule(TrackingConfig(), aflink_checkpoint=tmp_path / 'af.pth',
        expected_pose=feature_node.model_specs()['pose'], expected_encoder=fake_encoder_spec(Encoder))
    result = tracker.process(module.PersonTrackingInput(video, detections, poses, appearance))
    assert len(calls) == 1 and result.evidence is not None
    assert result.evidence.encoder_identity == document_digest(fake_encoder_spec(Encoder).key)
    assert result.evidence.detection_rows.tolist() == [[-1, -1, 4, 6, 8]]
    def forbidden(*a: Any, **k: Any) -> Any:
        raise AssertionError('Pose must not be recomputed')
    monkeypatch.setattr(pose_estimation, 'ViTPosePose2D', forbidden)
    pose = pose_estimation.PoseEstimationModule(people, require_evidence=True)
    observed = pose.process(pose_estimation.PoseEstimationInput(video, result))
    assert observed.confidence[0, 2, 0, 0] == np.float32(1.4)
    with pytest.raises(ValueError, match='lost per-detection'):
        pose.process(pose_estimation.PoseEstimationInput(video, replace(result, evidence=None)))
