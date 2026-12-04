"""Small independent cases for the CPU shadow attribution."""

import numpy as np
from inspect_blockers import camera_coverage, native_ao_cells, screen


def test_shadow_crossing_uses_cumulative_opacity_in_depth_order() -> None:
    view = screen(
        np.zeros((3, 2)), np.array([3.0, 1.0, 2.0]),
        np.zeros((3, 2, 3)), np.array([0.9, 0.3, 0.3]), np.array([30, 10, 20]),
    )
    assert view.first_half(np.zeros(2), 2.5) == 20
    assert view.first_half(np.zeros(2), 1.5) is None


def test_masked_and_visible_centres_are_separate_from_frustum_membership() -> None:
    xyz = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [4.0, 0.0, 2.0]])
    camera = {
        "R_w2c": np.eye(3),
        "t_w2c": np.zeros(3),
        "K": np.array([[8, 0, 2], [0, 8, 2], [0, 0, 1]]),
        "width": 5,
        "height": 5,
    }
    result = camera_coverage(xyz, np.zeros((3, 3, 3)), np.array([0.8, 0.9, 0.2]), np.arange(3), camera)
    assert result["centres_in_frustum"] == 2
    assert result["centres_with_half_transmittance"] == 1

    # The foreground centre projects outside the image, but its footprint covers the sampled centre.
    xyz = np.array([[0.5, 0.0, 1.0], [0.0, 0.0, 2.0]])
    axes = np.array([np.diag([0.75, 0.13, 0.13]), np.zeros((3, 3))])
    result = camera_coverage(xyz, axes, np.array([0.9, 0.8]), np.array([1]), camera)
    assert result["centres_in_frustum"] == 1
    assert result["centres_with_half_transmittance"] == 0


def test_native_ao_cell_count_deduplicates_neighbours_and_clips_upper_edge() -> None:
    points = np.array([[-3, -3, -3], [-3, -3, -3], [3, 3, 3], [3.01, 0, 0]])
    assert native_ao_cells(points) == 9
