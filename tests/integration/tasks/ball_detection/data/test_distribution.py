"""External datasets relocate by whole recordings with their rows outside clips.

Building the dataset encodes and decodes the tiny release videos.
"""

from pathlib import Path

import pytest

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.distribution import prepare_distribution
from tests.support.tasks.ball_detection.external_sources import build_external


def test_external_datasets_travel_by_whole_recordings(tmp_path: Path) -> None:
    dataset = build_external(tmp_path / "data", "ball_yolo")
    assert dataset.source is not None
    whole = tmp_path / "distribution" / "whole"
    assert prepare_distribution(dataset, whole) == dataset.digest
    assert (whole / "source.json").read_bytes() == (dataset.root / "source.json").read_bytes()
    # The rally's parts keep their rows outside clips, also of part 3 without clips.
    rally = [meta.clip_id for meta in dataset.clips if meta.recording_id == "rally"]
    output = tmp_path / "distribution" / "rally"
    subset = BallDataset(output, "ball_yolo", expected_digest=prepare_distribution(dataset, output, clip_ids=rally))
    subset.verify()
    assert [meta.clip_id for meta in subset.clips] == rally
    assert subset.source == dataset.source
    # The serve has no rows outside clips: none of the rally's travel with it.
    serve = [meta.clip_id for meta in dataset.clips if meta.recording_id == "serve"]
    output = tmp_path / "distribution" / "serve"
    subset = BallDataset(output, "ball_yolo", expected_digest=prepare_distribution(dataset, output, clip_ids=serve))
    subset.verify()
    assert subset.source == dataset.source.model_copy(update={"outside_clips": ()})
    with pytest.raises(ValueError, match=r"whole recordings; select every clip of \['rally'\]"):
        prepare_distribution(dataset, tmp_path / "distribution" / "part", clip_ids=rally[:1])
