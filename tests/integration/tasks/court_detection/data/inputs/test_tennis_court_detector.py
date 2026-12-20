from __future__ import annotations

from pathlib import Path

from src.utils.schema.court import GROUND_COURT_KP_NAMES
from tests.support.tasks.court_detection.data.inputs.tennis_court_detector_fixtures import (
    _input,
    _record,
    _write_source,
)


def test_real_annotation_metadata_preserves_canonical_kp14_contract(
    tmp_path: Path,
) -> None:
    root = tmp_path / "court"
    _write_source(root, _record())

    input_layer = _input(root)
    record = input_layer.records("train")[0]
    sample = input_layer.load(record)

    assert input_layer.spec.keypoint_channel_names == GROUND_COURT_KP_NAMES
    assert record.payload["annotation_metric"] == 0.25
    assert sample.keypoint_channels is not None
    assert sample.keypoint_channels.channel_names == GROUND_COURT_KP_NAMES
    assert sample.metadata.provenance["annotation_metric"] == 0.25
