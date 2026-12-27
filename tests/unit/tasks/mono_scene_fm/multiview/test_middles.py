"""Positions that need no left and right, and the view that lies off the others."""

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview.handedness import OTHER
from src.tasks.mono_scene_fm.multiview.middles import CentreRule, Middles, middles

from .test_handedness import TIMES, cameras, observed, player

EXACT_M = 0.002  # the middle on a picture is not exactly the picture of the middle


def run(points: np.ndarray, **settings: CentreRule) -> Middles:
    return middles(
        cameras(), points[..., :2], points[..., 2], min_score=0.25, **settings
    )


def test_exchanged_names_and_a_missing_view_leave_the_position() -> None:
    truth = player(0.1)
    points = observed(truth)
    points[0] = points[0][:, OTHER]
    points[2, 3:7, [11], 2] = 0.2  # one unsure hip
    points[:2, 5, 6, 2] = 0.2
    found = run(points)
    assert np.flatnonzero(~found.valid).tolist() == [5]
    assert found.used.sum(0)[:8].tolist() == [3, 3, 3, 2, 2, 0, 2, 3]
    kept = found.valid
    assert np.abs(found.hip[kept] - truth[[11, 12]].mean(0)).max() < EXACT_M
    assert np.abs(found.shoulder[kept] - truth[[5, 6]].mean(0)).max() < EXACT_M
    assert not found.hip[5].any() and not found.astray.any()


@pytest.mark.parametrize("wrong", [0, 1, 2])
def test_the_view_of_someone_else_is_left_out(wrong: int) -> None:
    truth = player(0.1)
    points = observed(truth)
    points[wrong, 10:14] = observed(truth + [1, -8, 0])[wrong, 10:14]
    found = run(points)
    assert found.valid.all()
    assert np.argwhere(found.astray).tolist() == [[wrong, t] for t in range(10, 14)]
    assert not (found.used & found.astray).any()
    assert np.abs(found.hip - truth[[11, 12]].mean(0)).max() < EXACT_M
    # The same distance is fine for a rule that allows it.
    assert not run(points, rule=CentreRule(off=9)).astray.any()


def test_views_that_all_disagree_give_no_position() -> None:
    truth = player(0.1)
    points = observed(truth)
    # Up and down: no pair of cameras can meet.
    for v, height in enumerate((0.0, 0.9, -0.9)):
        points[v, 4] = observed(truth + [0, 0, height])[v, 4]
    # Someone beside the player, as far away: two pairs meet, at different places.
    points[0, 7] = observed(truth + [1.5, 0, 0])[0, 7]
    found = run(points)
    assert np.flatnonzero(~found.valid).tolist() == [4, 7]
    assert found.astray[:, [4, 7]].all() and not found.used[:, [4, 7]].any()


def test_two_views_must_agree_more_closely_than_three() -> None:
    truth = player(0.1)
    points = observed(truth)
    points[2, :, 5, 2] = 0
    # 0.2 torso heights between the two: too much for a pair, and nobody to blame.
    points[1, 8:, :, 1] += 0.4 * np.ptp(points[1, 0, [5, 11], 1])
    found = run(points)
    assert np.array_equal(found.valid, np.arange(TIMES) < 8)
    assert not found.astray.any()
    assert run(points, rule=CentreRule(fit=0.3)).valid.all()


def test_the_scale_of_the_scores_is_an_argument() -> None:
    points = observed(player(0.1))
    points[..., 2] = 5.0  # another pose model
    assert run(points).valid.all()
    found = middles(cameras(), points[..., :2], points[..., 2], min_score=6.0)
    assert not found.valid.any()
