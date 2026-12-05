"""Exercise the court footprint and the sign of rejected surface depths."""

import numpy as np
from diagnose_floor_coverage import (
    AREA_NAMES,
    DEPTH_NAMES,
    depth_state,
    floor_projection,
    region_depth_summary,
    signed_depth_error,
)


def test_floor_footprint_uses_the_distance_to_the_play_rectangle() -> None:
    camera = {
        "width": 4,
        "height": 4,
        "K": np.eye(3),
        "R_w2c": np.diag([1, -1, -1]),
        "t_w2c": [0, 0, 2],
    }
    receiver = {
        "nht_from_reference_court": np.eye(4),
        "playable_half_extent_m": [0.5, 0.5],
        "ground_clip_m": [[-4.5, -4.5], [4.5, 4.5]],
    }

    z_floor, scale, areas = floor_projection(camera, receiver, 0.0)

    np.testing.assert_array_equal(z_floor, 2)
    np.testing.assert_array_equal(scale, 1)
    assert [AREA_NAMES[code] for code in areas[0]] == [
        "play",
        "apron",
        "outer",
        "outside_projection",
    ]
    assert (
        AREA_NAMES[areas[1, 1]] == "outer"
    )  # Corner distance is sqrt(1.5^2 + 1.5^2) m.


def test_signed_magnitude_uses_camera_order_and_floor_normal_scale() -> None:
    surface = np.array([1.5, 2.1, 3.0, 0.0, 3.0, 3.0])
    support = np.array([True, True, True, True, False, True])
    area = np.array([1, 1, 1, 1, 1, 0])
    error = signed_depth_error(surface, support, np.full(6, 2), np.full(6, 0.5), area)

    np.testing.assert_allclose(error, [-0.25, 0.05, 0.5, np.nan, np.nan, np.nan])
    assert [DEPTH_NAMES[code] for code in depth_state(error, 0.188)] == [
        "near",
        "within_tolerance",
        "far",
        "unmeasured",
        "unmeasured",
        "unmeasured",
    ]
    summary = region_depth_summary(error, 0.188)
    assert summary["near"] == {
        "pixels": 1,
        "beyond_tolerance": 1,
        "abs_m_p5_p50_p95": [0.25] * 3,
    }
    assert summary["far"]["pixels"] == 2 and summary["far"]["beyond_tolerance"] == 1
    assert summary["unmeasured"] == 3
