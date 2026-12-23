"""Source pixels, heatmap cells and frame pairs, checked against hand-computed values."""

import numpy as np
import pytest
import torch

from src.tasks.ball_detection.vjepa.grid import (
    from_pairs,
    inside_image,
    source_to_uv,
    to_pairs,
)
from src.tasks.ball_detection.vjepa.inference import decode_peaks
from src.utils.data.heatmaps import generate_gaussian_heatmaps
from tests.support.tasks.ball_detection.vjepa import source_frames

HEATMAP = (112, 192)


def test_cells_are_ten_columns_wide_and_centred_on_source_pixels():
    # Column 7 covers source columns 70..79, row 3 covers 3 * 1080 / 112 onwards.
    centre = np.array([[74.5, 3.5 * 1080 / 112 - 0.5]])
    np.testing.assert_allclose(source_to_uv(centre, HEATMAP), [[7 / 191, 3 / 111]])
    logits = torch.full((1, *HEATMAP), -9.0)
    logits[0, 3, 7] = 2.0
    xy, score = decode_peaks(logits)
    np.testing.assert_allclose(xy, centre, atol=1e-3)
    assert score[0] == pytest.approx(1 / (1 + np.exp(-2.0)))


@pytest.mark.parametrize("point", [(1234.6, 321.9), (40.2, 1033.3), (959.5, 539.5)])
def test_the_training_target_decodes_to_the_annotated_point(point):
    uv = torch.from_numpy(source_to_uv(np.array([point]), HEATMAP)).float()
    target = generate_gaussian_heatmaps(HEATMAP, uv, 0.012)
    xy, _ = decode_peaks(torch.logit(target, eps=1e-7))
    np.testing.assert_allclose(xy, [point], atol=0.05)


def test_border_pixels_are_kept_and_points_outside_are_not():
    xy = np.array([[-0.5, 0.0], [1919.4, 1079.4], [1919.5, 5.0], [1204.87, -4.61], [np.nan, np.nan]])
    assert inside_image(xy).tolist() == [True, True, False, False, False]
    np.testing.assert_array_equal(source_to_uv(xy[:2], HEATMAP), [[0, 0], [1, 1]])


def test_pairs_follow_the_30_hz_order_after_it_leaves_the_even_frames():
    frame = source_frames(301)
    # 59.94 fps: 8.37 s is source frame 501, so the pair is not (500, 502).
    pairs = to_pairs(frame, -1)
    assert pairs[124:127].tolist() == [[496, 498], [500, 501], [503, 505]]
    assert pairs[-1].tolist() == [599, -1]
    np.testing.assert_array_equal(from_pairs(pairs, 301), frame)
    with pytest.raises(ValueError, match="cannot hold"):
        from_pairs(pairs, 303)
