"""Reject a truncated or ambiguous inference request before accessing any scene."""

import pytest

from src.tasks.ball_detection.visualization.inference.service import (
    DetectionRequestError,
    DetectionService,
)


def test_last_frame_is_valid_but_inference_does_not_pad_short_clips() -> None:
    DetectionService._check_range(2, 1, frames=3, label="inference")
    with pytest.raises(DetectionRequestError, match="exceeds"):
        DetectionService._check_range(2, 2, frames=3, label="inference")


@pytest.mark.parametrize("threshold", [float("nan"), -0.01, 1.01])
def test_threshold_must_be_a_probability(threshold: float) -> None:
    with pytest.raises(DetectionRequestError, match="threshold"):
        DetectionService._check_threshold(threshold)
