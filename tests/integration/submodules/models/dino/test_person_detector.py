import json
from pathlib import Path

import numpy as np

from src.submodules.models import DinoPersonDetector, PersonDetectionRequest
from src.utils.inference_recording import InferenceRecorder
from tests.support.tiny_dino import _TinyDino
from tests.support.tiny_dino import tiny_detector as tiny_detector


def test_recording_reports_actual_compatible_and_partial_batches(
    tiny_detector: tuple[DinoPersonDetector, _TinyDino, list[bool]], tmp_path: Path,
) -> None:
    detector, model, loads = tiny_detector
    detector.checkpoint.write_bytes(b"fake CPU weights")
    requests = [PersonDetectionRequest(np.full((6, 12, 3), i * 40, dtype=np.uint8)) for i in range(3)]
    expected = detector.predict_batch(requests, batch_size=2)
    detector.unload()
    model.inputs.clear()
    with InferenceRecorder(tmp_path / "dino.json"):
        actual = detector.predict_batch(requests, batch_size=2)
        detector.unload()
    record = json.loads((tmp_path / "dino.json").read_text())
    batches = [e["attributes"]["batch_shape"] for e in record["events"] if e["stage"] == "inference"]
    assert batches == [[2, 3, 8, 16], [1, 3, 8, 16]]
    assert loads == [True, True]
    for plain, recorded in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(recorded.boxes_xyxy, plain.boxes_xyxy)
        np.testing.assert_array_equal(recorded.scores, plain.scores)
