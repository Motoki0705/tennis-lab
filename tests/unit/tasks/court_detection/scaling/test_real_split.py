"""Video leakage, source immutability and registry drift rejection."""

from __future__ import annotations

import pytest

from src.tasks.court_detection.scaling.real_split import (
    video_id,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("sample", ["no_frame", "_123", "video_-1", "video_１２"])
def test_video_id_rejects_ambiguous_sample_ids(sample: str) -> None:
    with pytest.raises(ValueError, match="video ID"):
        video_id(sample)
