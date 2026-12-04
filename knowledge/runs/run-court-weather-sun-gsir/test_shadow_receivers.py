"""Ground-footprint and frozen subset regressions for the S1 timing run."""

import numpy as np
from make_request import benchmark_render_views
from shadow_receivers import camera_ground, rectangle, weather_box_m


def test_ground_frustum_uses_outer_pixel_edges_and_exact_intrinsics() -> None:
    camera = {
        "R_w2c": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        "t_w2c": [0, 0, 4],
        "K": [[2, 0, 0.5], [0, 4, 1.5], [0, 0, 1]],
        "width": 3,
        "height": 4,
    }
    domain = rectangle(np.array([-3.0, -3.0]), np.array([3.0, 3.0]))
    ground = camera_ground(camera, np.eye(4), domain)
    assert sorted(map(tuple, ground)) == [(-2, -2), (-2, 2), (3, -2), (3, 2)]


def test_horizon_clips_to_finite_ground_and_discards_behind_camera() -> None:
    camera = {
        "R_w2c": [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        "t_w2c": [0, 1, 0],
        "K": [[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]],
        "width": 2,
        "height": 2,
    }
    domain = rectangle(np.array([-3.0, -2.0]), np.array([3.0, 4.0]))
    ground = camera_ground(camera, np.eye(4), domain)
    np.testing.assert_allclose(sorted(map(tuple, ground)), [(-2, 4), (-1, 2), (1, 2), (2, 4)])


def test_weather_box_uses_court_floor_and_tallest_camera() -> None:
    corners = np.array([[-20.0, 1.0, -0.15], [4.0, 10.0, 0.2]])
    centers = np.array([[2.0, -12.0, -1.0], [7.0, 2.0, 3.5]])
    np.testing.assert_allclose(weather_box_m(corners, centers), [[-23, -15, -0.15], [10, 13, 9.5]])


def test_timing_views_keep_every_sun_and_each_original_assignment() -> None:
    angle_pairs = [f"a{a:03d}-e{e:02d}" for a in (0, 90, 180, 270) for e in (15, 45, 75)]
    assignments = [
        {"base_sample_id": f"view-{i}-{j}", "light_id": f"{angle}-i{75 + 25 * j:03d}"}
        for j in range(3)
        for i, angle in enumerate(angle_pairs)
        if not (j > 0 and i == 11)
    ]
    assert benchmark_render_views(assignments) == assignments[:23]
