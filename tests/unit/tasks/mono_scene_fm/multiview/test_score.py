"""Secondary signs of a wrong depth that a projection cannot show."""

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.multiview.score import feet, on_floor
from src.tasks.mono_scene_fm.skeleton.store import Skeleton

# Level camera at (0, -20, 2.1) towards +Y: right +X, down -Z.
CAMERA = np.array(
    [
        [400.0, 0, 384, 1, 0, 0, 0],
        [0, 400, 224, 0, 0, -1, 2.1],
        [0, 0, 1, 0, 1, 0, 20],
    ]
)


def test_pixels_meet_the_ankle_height_in_front_of_the_camera_only() -> None:
    # 8 m ahead, 1 m right and 2 m below the centre. The second pixel looks up.
    found = on_floor(np.array([[434.0, 324], [434, 200]]), CAMERA)
    assert found[0] == pytest.approx([1, -12])
    assert np.isnan(found[1]).all()


def test_a_body_sunk_along_the_ray_is_found_by_height_and_place() -> None:
    joints = torch.zeros(5, 4, 17, 4)
    joints[:, 1, 15:] = torch.tensor([434.0, 324, 0.9, 1])
    joints[3, 1, 16, 3] = 0  # one ankle not seen: no floor reference
    pose = Skeleton(joints, torch.from_numpy(CAMERA).float())
    ankles = np.zeros((5, 2, 3))
    # Same pixel, 8.8 m ahead: 1.1 m right, 2.2 m below the centre.
    ankles[:3] = [1.1, -11.2, -0.1]
    ankles[3] = [[9, 9, 0.3], [9, 9, 0.5]]
    ankles[4] = 77  # the teacher is not valid here
    valid = np.array([True, True, True, True, False])
    found = feet(ankles, valid, pose, slot=1)
    assert found["ankle_height_m"] == pytest.approx(-0.1)
    assert found["below_floor"] == 0.75
    assert found["floor_gap_m"] == pytest.approx(np.hypot(0.1, 0.8), abs=1e-5)
    empty = feet(ankles, np.zeros(5, bool), pose, slot=1)
    assert set(empty.values()) == {None}
