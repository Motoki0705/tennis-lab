"""Pixel conversion and the comparison written next to a traced generation."""

import numpy as np
import pytest

from src.tasks.mono_scene_fm.scripts.trace_example import differences, source_pixels


def test_source_pixels_invert_the_half_pixel_resize_of_1920x1080_to_768x448() -> None:
    points: np.ndarray = np.array(
        [[383.5, 223.5, 0.9, 1], [39.5, 55.5, 0.2, 1], [0, 0, 0, 0]], np.float32
    )
    # 384 / 0.4 - 0.5, 224 * 1080 / 448 - 0.5, and the same for 40 and 56.
    np.testing.assert_allclose(
        source_pixels(points), [[959.5, 539.5], [99.5, 134.5], [0, 0]], atol=1e-9
    )


def test_differences_report_size_and_bits_without_hiding_a_mismatch() -> None:
    ours = dict(
        ball_3d=np.array([[1.0, -2.0]], np.float32), scale=np.zeros(1, np.float32)
    )
    saved = dict(
        ball_3d=np.array([[1.0, -2.25]], np.float32), scale=np.array([-0.0], np.float32)
    )
    assert differences(ours, saved) == dict(
        ball_3d=dict(max_abs=0.25, identical=False),
        scale=dict(max_abs=0.0, identical=False),
    )
    assert differences(ours, ours)["ball_3d"] == dict(max_abs=0.0, identical=True)
    with pytest.raises(ValueError, match="fields"):
        differences(ours, dict(ball_3d=ours["ball_3d"]))
    with pytest.raises(ValueError, match="shape"):
        differences(ours, dict(ours, scale=np.zeros(2, np.float32)))
