"""The likelihood of an estimate: numbers by hand, its minimum, and where gradients go."""

import math
from typing import Any

import pytest
import torch
from torch import Tensor

from src.tasks.mono_scene_fm.rollout.uncertainty import Nll, bounded, nll

# Of #5081, 3.4: errors in patches of 16 pixels and in metres, variances of 1/64 to 64.
MOST = math.log(64)
LIMITS = (-MOST, MOST)


def loss(predicted: Tensor, teacher: Tensor, raw: Tensor, valid: Any) -> Nll:
    on = torch.as_tensor(valid, dtype=torch.bool).expand(raw.shape)
    return nll(predicted, teacher, raw, on, pixels=16.0, metres=1.0, limits=LIMITS)


def raw_of(s: float) -> float:
    """What the network has to say for the log variance ``s``."""
    return 2 * math.atanh(s / MOST)


def test_numbers_by_hand_with_points_that_are_valid_for_one_part_only() -> None:
    teacher = torch.tensor([[100.0, 50, 20], [0, 0, 7], [700, 400, 30]])
    # Off by (16, 32) px and 3 m, by 2 m, and by (-8, 0) px. The rest is not valid.
    predicted = teacher + torch.tensor([[16.0, 32, 3], [9e9, -9e9, -2], [-8, 0, 9e9]])
    variance = torch.tensor([[2.0, 4.0], [5.0, 1.0], [0.25, 5.0]])
    raw = torch.tensor([[raw_of(math.log(v)) for v in row] for row in variance])
    found = loss(predicted, teacher, raw, [[True, True], [False, True], [True, False]])
    image = ((1 + 4) / 2 + 2 * math.log(2)) / 2, (0.25 / 0.25 + 2 * math.log(0.25)) / 2
    depth = (9 / 4 + math.log(4)) / 2, (4 / 1 + math.log(1)) / 2
    assert found.image.item() == pytest.approx(sum(image) / 2, rel=1e-5)
    assert found.depth.item() == pytest.approx(sum(depth) / 2, rel=1e-5)
    assert found.total.item() == pytest.approx(sum(image + depth) / 2, rel=1e-5)
    assert [int(n) for n in found.counts] == [2, 2]


def test_the_best_variance_is_the_mean_square_per_axis() -> None:
    rng = torch.Generator().manual_seed(0)
    spread = torch.tensor([6.0, 6.0, 0.4])
    error = torch.randn(4000, 3, generator=rng) * spread
    expected = (error[:, :2] / 16).square().mean(), error[:, 2].square().mean()
    grid = torch.linspace(-4, 1, 2001)
    for part, name in enumerate(("image", "depth")):
        values = []
        for s in grid.tolist():
            raw = torch.full((4000, 2), raw_of(s))
            values.append(getattr(loss(error, error * 0, raw, True), name))
        best = grid[int(torch.stack(values).argmin())].exp()
        assert best.item() == pytest.approx(expected[part].item(), rel=0.01)


def test_the_gradient_reaches_the_estimate_and_the_variance_of_valid_points() -> None:
    predicted = torch.tensor([[1.0, 2, 3], [4, 5, 6]], requires_grad=True)
    raw = torch.zeros(2, 2, requires_grad=True)
    loss(
        predicted, torch.zeros(2, 3), raw, [[True, False], [False, True]]
    ).total.backward()
    moved, unsure = predicted.grad, raw.grad
    assert moved is not None and unsure is not None
    # exp(-0) e / unit, and the unit again for a gradient per pixel.
    torch.testing.assert_close(moved, torch.tensor([[1 / 256, 2 / 256, 0], [0, 0, 6]]))
    # (2 - |e|^2) / 2 on the image and (1 - e^2) / 2 in depth, times the slope of s at 0.
    expected = torch.tensor([[1 - 5 / 512, 0], [0, (1 - 36) / 2]]) * MOST / 2
    torch.testing.assert_close(unsure, expected)


def test_no_valid_point_is_zero_and_says_so() -> None:
    predicted = torch.full((2, 3), torch.nan, requires_grad=True)
    raw = torch.full((2, 2), torch.inf, requires_grad=True)
    found = loss(predicted, torch.zeros(2, 3), raw, [[False, False], [False, False]])
    found.total.backward()
    assert found.total == 0 and [int(n) for n in found.counts] == [0, 0]
    assert predicted.grad is not None and not predicted.grad.any()
    assert raw.grad is not None and not raw.grad.any()
    # With a valid depth alone, the projection still counts as none.
    found = loss(torch.ones(2, 3), torch.zeros(2, 3), torch.zeros(2, 2), [False, True])
    assert found.image == 0 and found.depth == 0.5
    assert [int(n) for n in found.counts] == [0, 2]


@pytest.mark.parametrize("said", [-1e4, 0.0, 1e4])
def test_wide_misses_stay_finite(said: float) -> None:
    predicted = torch.tensor([[3e4, -3e4, 1e3]], requires_grad=True)
    raw = torch.full((1, 2), said, requires_grad=True)
    found = loss(predicted, torch.zeros(1, 3), raw, True)
    found.total.backward()
    for value in (found.total, predicted.grad, raw.grad):
        assert value is not None and value.isfinite().all()


def test_the_log_variance_has_the_limits_and_the_slope_of_the_issue() -> None:
    raw = torch.tensor([-1e4, 0.0, 1e4], requires_grad=True)
    torch.testing.assert_close(
        bounded(raw, LIMITS).exp(), torch.tensor([1 / 64, 1.0, 64.0])
    )
    near = torch.zeros(1, requires_grad=True)
    bounded(near, LIMITS).sum().backward()
    assert near.grad is not None and near.grad.item() == pytest.approx(2.0794, abs=1e-4)
    # log(64) tanh(a / 2), between the limits and in order.
    a = torch.linspace(-12, 12, 241)
    s = bounded(a, LIMITS)
    torch.testing.assert_close(s, 4.158883 * torch.tanh(a / 2))
    assert (s.diff() > 0).all()


@pytest.mark.parametrize(("said", "pull"), [(-1e4, 64.0), (0.0, 1.0), (1e4, 1 / 64)])
def test_an_error_pulls_by_the_inverse_variance_and_is_not_cut_off(
    said: float, pull: float
) -> None:
    # 100 patches and 30 m off: far more than the largest deviation of 8 patches and 8 m.
    predicted = torch.tensor([[1600.0, 0, 30]], requires_grad=True)
    loss(predicted, torch.zeros(1, 3), torch.full((1, 2), said), True).total.backward()
    expected = torch.tensor([[100 * pull / 16, 0, 30 * pull]])
    torch.testing.assert_close(predicted.grad, expected)


def test_half_precision_is_computed_in_full() -> None:
    teacher = torch.tensor([[500.25, 300.5, 21.3]])
    raw = torch.tensor([[-4.0, -2.0]])
    full = loss(teacher + 0.5, teacher, raw, True).total
    with torch.autocast("cpu", torch.bfloat16):
        mixed = loss(teacher + 0.5, teacher, raw, True).total
    assert mixed.dtype == torch.float32 and mixed == full


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(valid=torch.ones(4, 2)), "booleans"),
        (dict(valid=torch.ones(4, dtype=torch.bool)), "booleans"),
        (dict(log_var=torch.zeros(4, 3)), "log variances"),
        (dict(teacher=torch.zeros(1, 3)), "points"),
        (dict(metres=0.0), "units"),
        (dict(limits=(4.0, -4.0)), "limits"),
    ],
)
def test_other_shapes_and_settings_stop(change: dict[str, Any], message: str) -> None:
    given: dict[str, Any] = dict(
        predicted=torch.zeros(4, 3),
        teacher=torch.zeros(4, 3),
        log_var=torch.zeros(4, 2),
        valid=torch.ones(4, 2, dtype=torch.bool),
        pixels=16.0,
        metres=1.0,
        limits=LIMITS,
    )
    with pytest.raises(ValueError, match=message):
        nll(**given | change)
