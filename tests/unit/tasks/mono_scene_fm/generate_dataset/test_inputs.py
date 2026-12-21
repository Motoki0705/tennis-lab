"""The last tick may be closer to a nonexistent frame than to the last frame."""

import numpy as np
import pytest

from src.tasks.mono_scene_fm.generate_dataset.inputs import (
    calibration,
    court_rotation,
    nearest_frames,
    resize_pixels,
    resize_rgb,
    timetable,
)
from src.utils.geometry.triangulation import PinholeCamera


def test_integer_ticks_preserve_start_tie_and_exclusive_tail() -> None:
    # An odd 1001-tick spacing has no integer midpoint. Exercise the tie rule separately.
    np.testing.assert_array_equal(
        nearest_frames(np.array([7, 15]), np.array([10, 11, 12])), [0, 0, 1]
    )
    table = timetable(np.array([91, 1092, 2093, 3094]))
    np.testing.assert_array_equal(table["frame"], [0, 2, 3])
    np.testing.assert_array_equal(table["pts"], [91, 2093, 3094])
    np.testing.assert_allclose(table["seconds"], [0, 1 / 30, 2 / 30])
    np.testing.assert_allclose(table["patch_center_s"], [1 / 60, 2 / 30])
    # Exactly 1001 30 Hz periods. There is no k=1001.
    exact = timetable(1001 * np.arange(2000))
    assert len(exact["k"]) == 1001 and exact["frame"][-1] == 1998
    with pytest.raises(ValueError, match="step"):
        timetable(np.array([0, 1001, 3003]))


def test_area_resize_and_camera_share_integer_pixel_centers() -> None:
    image: np.ndarray = np.zeros((1080, 1920, 3), np.uint8)
    image[:, 2, 0] = 250
    # Each of the first two output pixels overlaps 0.5 of the input stripe.
    np.testing.assert_array_equal(resize_rgb(image)[0, :3, 0], [50, 50, 0])
    np.testing.assert_allclose(
        resize_pixels(np.array([[959.5, 539.5]])), [[383.5, 223.5]]
    )
    with pytest.raises(ValueError, match="RGB"):
        resize_rgb(image[:, ::2])


def test_half_turn_is_its_own_inverse_and_preserves_projection() -> None:
    intrinsic = np.array([[1000.0, 0.0, 959.5], [0.0, 675.0, 539.5], [0.0, 0.0, 1.0]])
    # The optical axis looks toward negative Y. C=(2,15,4).
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    translation = np.array([-2.0, -4.0, 15.0])
    original = PinholeCamera("cam3", intrinsic, rotation, translation)
    saved = calibration(original)
    canonical = PinholeCamera("cam3", saved["K"], saved["R"], saved["t"])
    np.testing.assert_allclose(canonical.center, [-2, -15, 4])
    assert saved["camera_side"] == 1 and saved["half_turn"]
    xyz = np.array([[4.0, 5.0, 3.0]])
    q = court_rotation(bool(saved["half_turn"]))
    np.testing.assert_allclose((xyz @ q.T) @ q.T, xyz)
    np.testing.assert_allclose(canonical.project(xyz @ q.T)[0], [[463.5, 195.5]])
    np.testing.assert_allclose(
        resize_pixels(original.project(xyz)[0]), [[463.5, 195.5]]
    )
    with pytest.raises(ValueError, match="camera side"):
        calibration(PinholeCamera("cam1", intrinsic, rotation, translation))
