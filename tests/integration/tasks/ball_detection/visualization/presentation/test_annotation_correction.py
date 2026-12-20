from __future__ import annotations

import pytest

from src.utils.checksum import dual_sha256 as sha256_file
from tests.support.tasks.ball_detection.correction import (
    Inputs,
    _comparison,
)
from tests.support.tasks.ball_detection.correction import inputs as inputs


def test_reader_and_width_scaled_radius(inputs: Inputs) -> None:
    clip = _comparison(inputs)
    assert list(clip.corrections) == [
        "agree",
        "rerank",
        "moved",
        "added",
        "removed",
        "both_none",
        "unreviewed",
        "both_none",
    ]
    assert clip.radius_px == pytest.approx(8 * 160 / 1920)
    info = clip.input_manifest()
    assert info["checkpoint_sha256"] == "b" * 64
    assert info["annotation"]["sha256"] == sha256_file(inputs.annotation_path)
    assert info["candidate_cache"]["sha256"] == sha256_file(inputs.cache_path)
