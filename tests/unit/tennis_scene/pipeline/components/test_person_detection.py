"""Full-frame detections do not depend on calibration or a court polygon."""
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from src.submodules.models import PersonDetectionResult
from src.tennis_scene.pipeline.components.people import person_detection as module
from src.tennis_scene.pipeline.contracts import SourceVideo
from tests.unit.tennis_scene.pipeline.config_factories import (
    make_people_config,
    materialize_model_weights,
)


def test_full_frame_keeps_off_court_people_without_calibration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    boxes = np.array([[1, 1, 20, 40], [600, 400, 630, 470]], np.float32)
    calls: list[dict[str, Any]] = []
    people = make_people_config(tmp_path)
    people = replace(people, runtime=replace(people.runtime, device="cuda",
        dino_detector=replace(people.runtime.dino_detector, precision="fp16")))

    class Detector:
        def __init__(self, checkpoint: Path, repository: Path, **kwargs: Any) -> None:
            assert checkpoint == people.dino_checkpoint
            assert repository == people.dino_repository
            calls.append(kwargs)
        def predict_frames(self, requests: Any, *, batch_size: int) -> Iterator[PersonDetectionResult]:
            for _ in requests:
                yield PersonDetectionResult(boxes, np.array([.31, .95], np.float32))
        def load(self) -> None:
            pass
        def unload(self) -> None:
            pass

    monkeypatch.setattr(module, 'DinoPersonDetector', Detector)
    monkeypatch.setattr(module, 'OpenCVVideoFrameReader', lambda *a, **k: [SimpleNamespace(index=0, frame=np.zeros((480, 640, 3), np.uint8))])
    video = SourceVideo('cam2', tmp_path / 'x.mp4', 'hash', 1, 30., 640, 480)
    component = materialize_model_weights(module.PersonDetectionModule(people))
    assert component.model_specs()['detector'].dtype == 'float16'
    result = component.process(module.PersonDetectionInput(video))
    assert result.frame_offsets.tolist() == [0, 2]
    np.testing.assert_array_equal(result.boxes_xyxy, boxes)
    assert calls == [{'device': people.runtime.device, 'confidence': people.runtime.dino_detector.confidence,
                      'short_side': people.runtime.dino_detector.short_side, 'max_long_side': people.runtime.dino_detector.max_long_side,
                      'precision': 'fp16'}]
    assert not module.PersonDetectionModule.io.inputs


def test_camera_dino_splits_resize_shapes_within_fixed_frame_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = [(23, (6, 12)), (65, (12, 6)), (112, (12, 6)), (188, (12, 6))]
    forwarded: list[tuple[tuple[int, ...], list[int]]] = []
    people = make_people_config(tmp_path)
    detector = replace(people.runtime.dino_detector, batch_size=2, short_side=8, max_long_side=16)
    people = replace(people, runtime=replace(people.runtime, dino_detector=detector))

    class Network(torch.nn.Module):
        def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
            red = ((images[:, 0, 0, 0] * .229 + .485) * 255).round().int().tolist()
            forwarded.append((tuple(images.shape), red))
            return {"pred_logits": images.new_tensor([[[-5., 5.]]]).expand(len(images), 1, 2),
                    "pred_boxes": images.new_tensor([[[.5, .5, .25, .25]]]).expand(len(images), 1, 4)}

    def load_cpu(model: module.DinoPersonDetector) -> None:
        model._model = Network()

    def reader(*args: Any, **kwargs: Any) -> Iterator[SimpleNamespace]:
        for index, (code, shape) in enumerate(frames):
            yield SimpleNamespace(index=index, frame=np.full((*shape, 3), code, dtype=np.uint8))

    monkeypatch.setattr(module.DinoPersonDetector, "_load_impl", load_cpu)
    monkeypatch.setattr(module, "OpenCVVideoFrameReader", reader)
    video = SourceVideo("cam0", tmp_path / "x.mp4", "hash", 4, 30., 12, 6)
    component = materialize_model_weights(module.PersonDetectionModule(people))

    output = component.process(module.PersonDetectionInput(video))

    assert forwarded == [((1, 3, 8, 16), [23]), ((1, 3, 16, 8), [65]), ((2, 3, 16, 8), [112, 188])]
    assert output.frame_offsets.tolist() == [0, 1, 2, 3, 4]
    np.testing.assert_array_equal(output.boxes_xyxy[:, 2:], [[7.5, 3.75], [3.75, 7.5], [3.75, 7.5], [3.75, 7.5]])


def test_optional_merge_records_original_clip_rows_and_roundtrips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
    boxes = np.array([[0, 0, 10, 10], [0, 0, 8, 10]], np.float32)
    class Detector:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass
        def predict_frames(self, requests: Any, *, batch_size: int) -> Iterator[PersonDetectionResult]:
            for _ in requests:
                yield PersonDetectionResult(boxes, np.array([.7, .9], np.float32))
        def load(self) -> None:
            pass
        def unload(self) -> None:
            pass
    monkeypatch.setattr(module, 'DinoPersonDetector', Detector)
    monkeypatch.setattr(module, 'OpenCVVideoFrameReader', lambda *a, **k:
        [SimpleNamespace(index=i, frame=np.zeros((480, 640, 3), np.uint8)) for i in range(2)])
    video = SourceVideo('cam0', tmp_path / 'x.mp4', 'hash', 2, 30., 640, 480)
    inputs = module.PersonDetectionInput(video)
    result = materialize_model_weights(module.PersonDetectionModule(make_people_config(tmp_path), merge_duplicates=True)).process(inputs)
    assert result.source_rows is not None and result.source_rows.tolist() == [1, 3]
    assert result.frame_offsets.tolist() == [0, 1, 2]
    assert [(m.kept_row, m.dropped_row, m.iou) for m in result.duplicate_merges] == [(1, 0, .8), (3, 2, .8)]
    codec = ArtifactCodec(type(result))
    payload, arrays = codec.dump(result, tmp_path)
    loaded = codec.load(payload, tmp_path, arrays)
    assert loaded.duplicate_merges == result.duplicate_merges
    original = materialize_model_weights(module.PersonDetectionModule(make_people_config(tmp_path))).process(inputs)
    assert original.source_rows is not None and original.source_rows.tolist() == [0, 1, 2, 3]
    assert not original.duplicate_merges


def test_disabled_detection_does_not_load_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError('disabled detector')
    monkeypatch.setattr(module, 'DinoPersonDetector', forbidden)
    video = SourceVideo('cam2', tmp_path / 'x.mp4', 'hash', 5, 30., 640, 480)
    result = module.PersonDetectionModule(make_people_config(tmp_path), enabled=False).process(module.PersonDetectionInput(video))
    assert result.frame_offsets.tolist() == [0] * 6
