"""Independent pixel, derivative, attention and update-order contracts for E026."""

import random
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from src.tasks.mono_scene_fm.configuration.experiments import experiments
from src.tasks.mono_scene_fm.evaluation.metrics import score
from src.tasks.mono_scene_fm.models.state import noise
from src.tasks.mono_scene_fm.models.transformer import Velocity
from src.tasks.mono_scene_fm.skeleton.store import Skeleton
from src.tasks.mono_scene_fm.training.runner import mixed_index, order_at
from src.tasks.mono_scene_fm.training.web_2d import (
    ANKLE_FLOOR_M,
    WebExample,
    detection_loss,
    draw_at,
    floor_loss,
)

SLOTS = (True, False, False, True)


def observations() -> WebExample:
    k = torch.tensor([[64.0, 0, 20], [0, 128, 10], [0, 0, 1]])
    camera = torch.column_stack((k, torch.eye(3), torch.tensor([0.0, 0, 2])))
    joints = torch.zeros(2, 4, 17, 4)
    joints[0, 0, 5] = torch.tensor([20, 10, 0.25, 1])
    joints[1, 3, 16] = torch.tensor([20, 10, 0.75, 1])
    joints[:, 1, 5:] = torch.tensor([500, 200, 1, 1])  # absent slot
    joints[1, 0, 6] = torch.tensor([500, 200, 1, 0])  # invalid detection
    ball = torch.tensor([[20.0, 10, 0.25, 1], [200, 300, 0, 1]])
    return WebExample("web", "train", (), Skeleton(joints, camera), ball, SLOTS)


def test_measured_uv_confidence_gradient_and_no_3d_terms() -> None:
    item = observations()
    limbs = torch.zeros(2, 4, 12, 3, requires_grad=True)
    ball = torch.zeros(2, 3, requires_grad=True)

    def loss():
        return detection_loss(limbs, ball, item.pose, item.ball_2d, SLOTS)

    exact = loss()["total"]
    assert exact.item() == 0
    assert all(
        g.count_nonzero() == 0 for g in torch.autograd.grad(exact, (limbs, ball))
    )
    with torch.no_grad():
        limbs[0, 0, 0, 0] = 1  # 32 px right
        ball[0, 1] = -1  # 64 px up
    terms = loss()
    assert set(terms) == {
        "detected_ball",
        "detected_limbs",
        "ball_points",
        "limbs_points",
        "ball_excluded",
        "limbs_excluded",
        "total",
    }
    assert terms["limbs_points"] == 2 and terms["ball_points"] == 1
    assert terms["detected_limbs"] == 1 / 16
    assert terms["detected_ball"] == 0.75  # weight sum below one
    assert terms["total"] == 13 / 32
    dl, db = torch.autograd.grad(terms["total"], (limbs, ball))
    assert torch.equal(dl[0, 0, 0], torch.tensor([1 / 16, 0, -1 / 32]))
    assert torch.equal(db[0], torch.tensor([0, -0.5, -0.25]))
    assert dl.count_nonzero() == db.count_nonzero() == 2


def test_floor_is_zero_above_and_pulls_only_sunk_points_up() -> None:
    limbs = torch.zeros(2, 4, 12, 3)  # knees and wrists may be low
    limbs[:, :, 10:, 2] = ANKLE_FLOOR_M
    limbs[:, 1:3, 10:, 2] = -5  # absent slots
    ball = torch.tensor([[0.0, 0, 0.033], [0, 0, 2]])
    limbs.requires_grad_()
    ball.requires_grad_()
    safe = floor_loss(limbs, ball, SLOTS)
    assert torch.equal(safe, torch.zeros(2))
    assert all(not g.any() for g in torch.autograd.grad(safe.sum(), (limbs, ball)))
    with torch.no_grad():
        limbs[1, 3, 11, 2] -= 0.4
        ball[1, 2] = -0.967
    below = floor_loss(limbs, ball, SLOTS)
    # One of 2 times x 2 players x 2 ankles, and one of 2 times.
    torch.testing.assert_close(below, torch.tensor([0.4 / 8, 1.0 / 2]))
    dl, db = torch.autograd.grad(below.sum(), (limbs, ball))
    assert dl[1, 3, 11, 2] == -1 / 8 and dl.count_nonzero() == 1
    assert db[1, 2] == -1 / 2 and db.count_nonzero() == 1
    assert torch.equal(floor_loss(limbs, ball, (False,) * 4)[0], torch.tensor(0.0))


def test_sliding_along_the_viewing_ray_is_seen_by_the_floor_only() -> None:
    """The failure of E026: a sunk player with an unchanged projection."""
    r = torch.tensor([[1.0, 0, 0], [0, -0.6, -0.8], [0, 0.8, -0.6]])  # looks down
    centre = torch.tensor([0.0, -20, 10])
    k = torch.tensor([[600.0, 0, 384], [0, 600, 224], [0, 0, 1]])
    limbs = torch.tensor([0.0, -8, 0.1]).expand(1, 4, 12, 3)
    ball = torch.tensor([[0.5, -7.0, 0.1]])

    def measured(xyz):
        hom = (xyz - centre) @ r.T @ k.T
        return torch.cat(
            (hom[..., :2] / hom[..., 2:], torch.ones_like(hom[..., :2])), -1
        )

    joints = torch.zeros(1, 4, 17, 4)
    joints[:, :, 5:] = measured(limbs)
    pose = Skeleton(joints, torch.column_stack((k, r, -r @ centre)))
    ball_2d = measured(ball)
    for depth, sunk in ((1.0, False), (1.05, True)):
        moved, moved_ball = (centre + depth * (p - centre) for p in (limbs, ball))
        terms = detection_loss(moved, moved_ball, pose, ball_2d, (True,) * 4)
        assert terms["total"] < 1e-8
        assert bool((floor_loss(moved, moved_ball, (True,) * 4) > 0.3).all()) == sunk


def test_reject_3d_scoring_bad_camera_and_invalid_confidence() -> None:
    item = observations()
    with pytest.raises(TypeError, match="3D metrics"):
        score(item, Mock(), Mock())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="calibration"):
        replace(item, pose=Skeleton(item.pose.joints, torch.zeros(3, 7)))
    with pytest.raises(ValueError, match="confidence"):
        replace(item, ball_2d=item.ball_2d * 5)


def test_empty_group_and_unusable_example() -> None:
    item = observations()
    limbs = torch.zeros(2, 4, 12, 3)
    ball = torch.tensor([[1.0, 2, -2], [0, 0, 1]], requires_grad=True)
    terms = detection_loss(limbs, ball, item.pose, item.ball_2d, SLOTS)
    assert terms["ball_excluded"] == 1 and "detected_ball" not in terms
    item.pose.joints.zero_()
    with pytest.raises(ValueError, match="No usable"):
        detection_loss(limbs, ball, item.pose, item.ball_2d, SLOTS)


@torch.no_grad()
def test_mask_blocks_dynamic_and_static_keys_and_four_slots_are_exact() -> None:
    cfg = experiments()["e003c"].model_copy(
        update=dict(width=16, layers=2, heads=2, features=())
    )
    model = Velocity(cfg).eval()
    grid = torch.randn(2, 14, 24, 2048)
    state = noise(3, torch.Generator())
    time = torch.tensor(0.5)
    full = model.condition(grid, 3)
    four = model.condition(grid, 3, player_slots=(True,) * 4)
    assert four.key_mask is None
    original = model(state, time, full)
    for a, b in zip(original, model(state, time, four), strict=True):
        assert torch.equal(a, b)
    masked = model.condition(grid, 3, player_slots=SLOTS)
    before = model(state, time, masked)
    state.players[:, 1:3] += 123
    state.static[1:3] -= 432
    after = model(state, time, masked)
    assert torch.equal(before.ball, after.ball)
    assert torch.equal(before.players[:, [0, 3]], after.players[:, [0, 3]])
    assert torch.equal(before.static[[0, 3]], after.static[[0, 3]])
    assert not torch.equal(original.ball, model(state, time, full).ball)


def test_mixing_is_restartable_and_preserves_supervised_order() -> None:
    python_rng = random.getstate()
    torch_rng = torch.get_rng_state()
    order = [mixed_index(i, 5, 3, 42) for i in range(40)]
    assert order[7:] == [mixed_index(i, 5, 3, 42) for i in range(7, 40)]
    assert all(sum(j >= 5 for j in order[i : i + 4]) == 1 for i in range(0, 40, 4))
    assert [j for j in order if j < 5] == [order_at(i, 5, 42) for i in range(30)]
    assert sorted([j for j in order if j >= 5][:3]) == [5, 6, 7]
    assert any(draw_at(42, i) != draw_at(43, i) for i in range(40))
    assert python_rng == random.getstate() and torch.equal(
        torch_rng, torch.get_rng_state()
    )
