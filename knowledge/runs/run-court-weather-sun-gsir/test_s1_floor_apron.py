import numpy as np
import pytest
from production_floor_apron import FIELDS, merge_samples, require_qa
from s1_floor_apron import EDITED, floor_geometry, net_and_posts, receiver_rows


def test_nominal_net_and_post_only_occlude_the_camera_to_floor_segment():
    center = np.array([0.0, -3.0, 2.0])
    targets = np.array(
        [
            [0.0, 1.0, 0.0],  # under the cable
            [0.0, 4.0, 0.0],  # over the cable
            [0.0, -1.0, 0.0],  # floor lies before the net
            [6.425, 0.0, 0.0],  # outside the net, within the 4 cm post
            [6.550, 0.0, 0.0],  # the ray misses the post
        ]
    )
    net, posts = net_and_posts(
        center,
        targets - center,
        np.ones(len(targets)),
        {"post_height_m": 1.07, "post_x_m": 6.399},
    )
    np.testing.assert_array_equal(net, [True, False, False, False, False])
    np.testing.assert_array_equal(posts, [False, False, False, True, False])


def test_apron_uses_metres_to_the_play_rectangle_with_native_pixel_centres():
    camera = {
        "R_w2c": np.diag([1, -1, -1]),
        "t_w2c": [0.0, 0.0, 1.0],
        "K": [[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]],
        "height": 5,
        "width": 5,
    }
    receiver = {
        "nht_from_reference_court": np.eye(4),
        "ground_clip_m": [[-10, -10], [10, 10]],
        "playable_half_extent_m": [1.0, 2.0],
        "net": {"post_height_m": 1.07, "post_x_m": 2.0},
    }
    xy, areas, tags = floor_geometry(camera, receiver)
    np.testing.assert_array_equal(xy[2, 1], [1, -2])
    assert areas[2, 1] == 1 and tags[2, 1] == EDITED
    assert areas[2, 3] == 2 and tags[2, 3] == EDITED
    assert areas[3, 3] == 3 and tags[3, 3] != EDITED


def test_a2_irradiance_rows_are_reused_only_for_the_exact_same_floor_points():
    xy = np.array([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]])
    receiver = {"nht_from_reference_court": np.eye(4)}
    prior = {
        "regions": np.array([[EDITED, 0, EDITED, 0]]),
        "points_nht": np.array([[1.0, 2.0, 0.0], [5.0, 6.0, 0.0]], dtype=np.float32),
    }
    selected = np.array([[False, True, True, True]])
    rows = receiver_rows(xy, selected, receiver, prior)
    np.testing.assert_array_equal(rows["indices"], [1, 2, 3])
    np.testing.assert_array_equal(rows["a2_row"], [-1, 1, -1])
    np.testing.assert_array_equal(rows["points_nht"], [[3, 4, 0], [7, 8, 0]])
    new = {key: np.array([3, 7]) for key in FIELDS}
    old = {key: np.array([1, 5]) for key in FIELDS}
    np.testing.assert_array_equal(
        merge_samples(rows["a2_row"], new, old)["capture"], [3, 5, 7]
    )
    prior["points_nht"][1, 0] = 9
    with pytest.raises(ValueError, match="same floor points"):
        receiver_rows(xy, selected, receiver, prior)


def test_generation_requires_a3_approval(tmp_path):
    with pytest.raises(ValueError, match="passing A3 32-view"):
        require_qa(tmp_path, "a" * 64, {}, {})
