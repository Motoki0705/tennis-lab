"""Packed Court input remains usable after the source images are removed."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.court_detection.configuration import TennisCourtDetectorSourceConfig
from src.tasks.court_detection.data.inputs.tennis_court_detector import (
    TennisCourtDetectorInput,
)


def test_packed_input_never_falls_back_to_loose_images(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "data_train.json").write_text("[]")
    config = TennisCourtDetectorSourceConfig(
        "tennis_court_detector",
        tmp_path,
        {"train": "train", "val": "val", "test": None},
        (),
    )
    with pytest.raises(FileNotFoundError, match="dataset.json"):
        TennisCourtDetectorInput(config)
