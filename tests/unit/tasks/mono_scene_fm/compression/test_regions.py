"""Which cells of which grid a place on the court belongs to."""

from __future__ import annotations

import numpy as np

from src.tasks.mono_scene_fm.compression.regions import Mask, regions, spread
from src.tasks.mono_scene_fm.evaluation.body import Motion
from src.tasks.mono_scene_fm.selfcorrect.contacts import BOUNCE, SHOT, Contact, Known
from src.tasks.mono_scene_fm.training.data import Example

# Every pixel is 1 cm at 6 m: a point at (x, y, 6) is at pixel (383.5 + 100 x, ...).
K = np.array([[600.0, 0, 383.5], [0, 600, 223.5], [0, 0, 1]])
FRAMES = 15


def cell(x: float, y: float) -> tuple[int, int]:
    return int((224 + 100 * y) // 16), int((384 + 100 * x) // 16)


def sample(ball_z: float = 6.0) -> tuple[Example, Motion, Known]:
    """Two players who stand still, 1 m high and with their wrists beside the head, and a
    ball that flies to the right and ends in the box of the second one."""
    f = np.arange(FRAMES)
    ball = np.stack((-3 + 0.35 * f, np.full(FRAMES, -0.5), np.full(FRAMES, 6.0)), 1)
    ball[-1] = np.array([2.0, 0, 6]) * ball_z / 6
    pelvis = np.zeros((FRAMES, 4, 3))
    pelvis[:] = [[-2.0, 0, 6], [0, 0, -1], [2, 0, 6], [0, 0, -1]]
    relative = np.zeros((FRAMES, 4, 22, 3))
    relative[..., 15, 1], relative[..., 10, 1] = -0.5, 0.5  # y points down
    relative[..., 20, :2], relative[..., 21, :2] = (-0.2, -0.4), (0.2, -0.4)
    nothing = np.zeros((FRAMES, 4, 0, 3))
    motion = Motion(ball, pelvis, np.zeros((FRAMES, 4, 3, 3)), relative, nothing)
    table = dict(K=K, R=np.eye(3), t=np.zeros(3), frame=f)
    slots = (True, False, True, False)
    teacher = dict(
        ball_weight=(f != 4).astype(float),
        player_weight=np.tile(np.array(slots, float), (FRAMES, 1)),
        cam0_frame=f * 60 / 30 * (1000 / 1001),
    )
    example = Example({"camera": "cam0"}, table, teacher, None, player_slots=slots)  # type: ignore[arg-type]
    contacts = (
        Contact("a", SHOT, 0.0, (0,), (True, True)),
        Contact("b", BOUNCE, 10 / 30, (), (True, True)),
    )
    empty = np.zeros((0, 2))
    return example, motion, Known(contacts, (empty,) * 3, empty, empty)


def test_cells_of_the_ball_and_the_hands() -> None:
    found = regions(*sample())
    assert {k: v.shape for k, v in found.items()} == dict.fromkeys(found, (8, 28, 48))
    assert found["all"].all()
    row, first = cell(-3, -0.5)
    _, second = cell(-2.65, -0.5)
    expected: Mask = np.zeros((28, 48), bool)
    for column in (first, second):  # both frames of the grid
        expected[row - 1 : row + 2, column - 1 : column + 2] = True
    assert np.array_equal(found["ball"][0], expected)
    # Frame 4 has no ball, and frame 5 has one.
    _, only = cell(-3 + 0.35 * 5, -0.5)
    assert np.flatnonzero(found["ball"][2].any(0)).tolist() == [
        only - 1,
        only,
        only + 1,
    ]
    hands: Mask = np.zeros((28, 48), bool)
    for x in (-2.2, -1.8, 1.8, 2.2):
        row, column = cell(x, -0.4)
        hands[row - 1 : row + 2, column - 1 : column + 2] = True
    assert np.array_equal(found["hands"][3], hands)


def test_contacts_take_two_frames_on_each_side() -> None:
    found = regions(*sample())
    assert np.flatnonzero(found["shot"].any((1, 2))).tolist() == [0, 1]
    assert np.flatnonzero(found["bounce"].any((1, 2))).tolist() == [4, 5, 6]
    # Grid 1 has the frames 2 and 3, and only frame 2 is near the shot.
    _, column = cell(-3 + 0.35 * 2, -0.5)
    assert np.flatnonzero(found["shot"][1].any(0)).max() == column + 1


def test_a_ball_is_hidden_behind_a_player_and_not_before_one() -> None:
    for depth, hidden in ((9.0, True), (4.0, False)):
        found = regions(*sample(depth))
        assert found["hidden"][7].any() == hidden
        assert not found["hidden"][:7].any()


def test_background_is_far_from_all_and_needs_to_know_all() -> None:
    found = regions(*sample())["background"]
    assert found.any((1, 2)).tolist() == [True, True, False] + [True] * 5
    row, column = cell(-2, 0)
    left = cell(-2.2, 0)[1]  # of the box of the first player
    assert not found[0, row, left - 2] and found[0, row, left - 3]
    assert not found[0, row, column]


def test_spread_stays_inside() -> None:
    mask: Mask = np.zeros((1, 28, 48), bool)
    mask[0, 0, 47] = True
    assert np.argwhere(spread(mask, 1)[0]).tolist() == [
        [0, 46],
        [0, 47],
        [1, 46],
        [1, 47],
    ]
