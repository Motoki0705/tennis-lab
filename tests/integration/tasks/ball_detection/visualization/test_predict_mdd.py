from __future__ import annotations

from tests.support.tasks.ball_detection.visualization.predict_mdd_fixtures import (
    _build,
)


def test_mdd_model_yields_one_display_frame_per_input_frame() -> None:
    frames = _build("bcthw", num_frames=5, h=6, w=8)
    assert len(frames) == 5
    assert frames[0].shape == (6, 8, 3)
