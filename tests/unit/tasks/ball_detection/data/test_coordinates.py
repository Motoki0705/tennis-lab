"""The image boundary itself is not a valid in-image point."""

import pytest

from src.tasks.ball_detection.data.coordinates import heatmap_center


def test_heatmap_projection_rejects_outside_and_nonfinite_coordinates() -> None:
    for x, y in ((64.0, 12.0), (20.0, 48.0), (-0.1, 0.0), (0.0, float("nan"))):
        with pytest.raises(ValueError, match="outside image extent"):
            heatmap_center(x, y, 64, 48)
