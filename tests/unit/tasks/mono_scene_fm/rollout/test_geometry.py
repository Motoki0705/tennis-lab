"""The nine numbers of a point, worked out by hand."""

import math

import pytest
import torch

from src.tasks.mono_scene_fm.rollout.geometry import history, on_image, values
from src.tasks.mono_scene_fm.selfcorrect.geometry import Camera, Points
from tests.support.tasks.mono_scene_fm.selfcorrect import camera_of, example


def points(uv, depth, valid) -> Points:
    """Of one scene at one time."""
    found = torch.tensor(uv)[None, None], torch.tensor(depth)[None, None]
    return Points(*found, torch.tensor(valid)[None, None])


def test_the_numbers_of_a_point():
    """One that moved, one without a place to start from, and one that is not there."""
    now = points(
        [[100.3, 50.7], [383.5, 223.5], [0.0, 0.0]], [20.0, 10, 0], [True, True, False]
    )
    start = points(
        [[36.3, 66.7], [0.0, 0.0], [5.0, 5.0]], [20.0, 0, 9], [True, False, True]
    )
    spread = torch.tensor([[0.5, -1.0], [2.0, 3.0], [4.0, 4.0]])[None, None]
    found = values(now, start, spread)[0, 0]
    # No coarse cells: 100.3 stays 100.3.
    place = 2 * 100.8 / 768 - 1, 2 * 51.2 / 448 - 1
    expected = [
        [*place, math.log(2), 2.0, -0.5, 1, 1, 0.5, -1.0],
        [0, 0, 0, 0, 0, 1, 0, 2.0, 3.0],
        [0] * 9,
    ]
    torch.testing.assert_close(found, torch.tensor(expected), atol=1e-5, rtol=1e-5)
    told = history([3], now, start, spread)
    assert told.rows == (3,) and torch.equal(told.values[0, 0], found)
    assert told.points is now


def test_a_projection_with_its_depth_has_a_gradient():
    """A camera 3 m up at Y = -20 that looks along +Y, with 600 pixels."""
    xyz = torch.tensor([[1.0, -8, 2], [0, -30, 3], [900, 0, 3]], requires_grad=True)
    found, valid = on_image(camera_of(example()), xyz)
    assert valid.tolist() == [True, False, False]  # behind it, and far to the side
    assert found[0].tolist() == pytest.approx([383.5 + 50, 223.5 + 50, 12], abs=1e-3)
    assert found[:, 2].tolist() == pytest.approx([12, -10, 20], abs=1e-4)
    found[:, 2].sum().backward()
    torch.testing.assert_close(xyz.grad, torch.tensor([[0.0, 1, 0]] * 3))


def test_the_depth_is_along_the_axis_of_the_camera():
    """Not the height over the court, and not the way to the point."""
    turn = torch.tensor([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]])
    camera = Camera(torch.eye(3), turn, torch.tensor([0.0, 0, 4]))
    found, _ = on_image(camera, torch.tensor([3.0, 5, 7]))
    assert found[2] == 7  # 3 m along X, from 4 m behind the net
