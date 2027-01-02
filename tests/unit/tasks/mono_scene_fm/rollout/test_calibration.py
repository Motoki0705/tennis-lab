"""Whether a log variance says how far the estimate is off, from numbers made by hand."""

import math

import pytest
import torch

from src.tasks.mono_scene_fm.rollout.calibration import Calibration, Errors, described
from src.tasks.mono_scene_fm.rollout.terms import View
from tests.support.tasks.mono_scene_fm.rollout import draw, lively, one_update, tables
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CPU,
    Sticks,
    example,
    statistics_of,
)

LIMITS = (-math.log(64), math.log(64))


def errors(square, variance, step=None):
    own = torch.tensor(square, dtype=torch.float32)
    steps = torch.ones_like(own) if step is None else torch.tensor(step)
    return Errors(own, torch.tensor(variance).log(), steps.float())


def test_a_variance_that_is_right_for_every_point():
    """Squared errors of 1 and 4, and both are known."""
    found = described(errors([1.0, 4.0] * 5, [1.0, 4.0] * 5), LIMITS)
    assert found["points"] == 10
    for name in ("error", "predicted"):
        assert found[name] == pytest.approx(math.sqrt(2.5))
    assert found["variance_ratio"] == pytest.approx(1)
    assert found["scaled_error"] == pytest.approx(1)
    # (1 + log v) / 2 in the mean over the points, against one variance of 2.5 for all.
    assert found["nll"] == pytest.approx((1 + math.log(4) / 2) / 2)
    assert found["nll_of_one_variance_by_step"] == pytest.approx(
        (1 + math.log(2.5)) / 2
    )
    assert found["gain"] == pytest.approx((math.log(2.5) - math.log(4) / 2) / 2)
    first, last = found["fifths"][0], found["fifths"][-1]
    assert first == pytest.approx(dict(predicted=1, error=1))
    assert last == pytest.approx(dict(predicted=2, error=2))


def test_too_sure_of_itself():
    found = described(errors([4.0] * 10, [1.0] * 10), LIMITS)
    assert found["variance_ratio"] == pytest.approx(1 / 4)
    assert found["scaled_error"] == pytest.approx(4)
    assert found["gain"] < 0


def test_a_variance_that_only_follows_the_step_gains_nothing():
    """The errors are smaller later on the path. This alone says nothing of a point."""
    square, variance = [9.0, 9.0, 1.0, 1.0], [9.0, 9.0, 1.0, 1.0]
    found = described(errors(square, variance, [2, 2, 15, 15]), LIMITS)
    assert found["gain"] == pytest.approx(0, abs=1e-6)
    without = described(errors(square, variance), LIMITS)
    assert without["gain"] == pytest.approx((math.log(5) - math.log(9) / 2) / 2)


def test_an_error_outside_of_the_limits_is_not_held_against_it():
    """No variance above 64 is possible, so the one to compare with has the limit, too."""
    found = described(errors([1e4] * 5, [64.0] * 5), LIMITS)
    assert found["gain"] == pytest.approx(0, abs=1e-6)
    assert described(errors([], []), LIMITS) == dict(points=0)


def test_the_errors_are_those_of_the_likelihood():
    """Of both parts together: the same points, and the same mean as in the loss."""
    network, view = lively(), example(7)
    cfg = network.cfg
    update = one_update(network, [draw("basic", 9), draw("rollout", 12)])
    known = Calibration(cfg.log_variance)
    seen = View.of(cfg, Sticks(), tables(), view, statistics_of(view), CPU)
    for x in update.scored:
        known.add(seen, x)
    found = {(r["part"], r["kind"], r["begun"]): r for r in known.report()}
    assert {begun for *_, begun in found} == {"all", "basic", "rollout_1", "rollout_2"}
    for part in ("ball", "joints"):
        for kind, axes in (("image", 2), ("depth", 1)):
            row, terms = found[part, kind, "basic"], update.scored[0].terms
            assert row["points"] == terms[f"nll_{kind}_{part}_points"]
            loss = float(terms[f"nll_{kind}_{part}"].detach())
            assert axes * row["nll"] == pytest.approx(loss, rel=1e-4, abs=1e-5)
            steps = ("basic", "rollout_1", "rollout_2")
            points = sum(found[part, kind, x]["points"] for x in steps)
            assert found[part, kind, "all"]["points"] == points
            alone = {r["step"]: r for r in found[part, kind, "all"]["steps"]}
            assert alone.keys() == {9, 13, 14}
            assert alone[9]["nll"] == found[part, kind, "basic"]["nll"]
            assert alone[9]["fifths"] == found[part, kind, "basic"]["fifths"]
