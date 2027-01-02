"""Which draws an update has, and which of their steps have a loss."""

import math
from collections import Counter
from itertools import chain

import pytest

from src.tasks.mono_scene_fm.rollout.config import load
from src.tasks.mono_scene_fm.rollout.schedule import (
    counted,
    draws,
    flow_time,
    of_update,
    role,
    rolled,
    scored,
    watched,
)
from tests.support.tasks.mono_scene_fm.rollout import draw

CFG = load()
MANY = 5_000  # updates of four draws: a share of 0.45 has an error of 0.0035


def drawn(cfg=CFG, number=50_000, visual=CFG.visual):
    share = rolled(cfg, number)
    every = (draws(cfg, f"test:{i}", share, visual) for i in range(MANY))
    return list(chain.from_iterable(every))


@pytest.mark.parametrize(
    "number, rollout",
    [(1, 0), (20_000, 0), (25_000, 0.225), (30_000, 0.45), (35_000, 0.675)]
    + [(40_000, 0.9), (50_000, 0.9)],
)
def test_the_shares_of_the_kinds(number, rollout):
    """The table of the issue, §3.4."""
    found = counted(drawn(number=number))
    total = 4 * MANY
    assert found["first"] / total == pytest.approx(0.1, abs=0.01)
    assert found["rollout"] / total == pytest.approx(rollout, abs=0.015)
    assert found["basic"] / total == pytest.approx(0.9 - rollout, abs=0.015)
    assert found["first"] + found["basic"] + found["rollout"] == total


def test_the_shares_of_the_tuning():
    """Of all draws: 10, 0, 60 and 30 percent."""
    found = counted(drawn())
    total = 4 * MANY
    assert found["visual"] / total == pytest.approx(0.3, abs=0.015)
    without = found["rollout"] - found["visual"]
    assert without / total == pytest.approx(0.6, abs=0.015)
    assert found["basic"] == found["basic_with_history"] == 0


@pytest.mark.parametrize("first", [0.1, 0.3, 0.7])
def test_no_single_step_is_left_when_the_rise_has_ended(first, monkeypatch):
    """From update 40,000 on, and not by the rounding of a sum either: here the largest
    number that there is decides about the kind."""
    cfg = CFG.model_copy(update=dict(first=first))
    assert rolled(cfg, 39_999) < 1 == rolled(cfg, 40_000) == rolled(cfg, 50_000)
    last = math.nextafter(1.0, 0.0)
    monkeypatch.setattr("random.Random.random", lambda self: last)
    found = draws(cfg, "test", rolled(cfg, 40_000), 0.0)
    assert {(d.kind, d.step) for d in found} == {("rollout", 15)}
    assert {d.kind for d in draws(cfg, "test", 0.0, 0.0)} == {"basic"}


def test_a_drawing_only_after_the_last_update_without_one():
    always = CFG.model_copy(update=dict(visual=0.999))

    def any_drawing(numbers):
        return any(d.redrawn for n in numbers for d in of_update(always, n - 1))

    assert not any_drawing(range(39_900, 40_001))
    assert any_drawing(range(40_001, 40_010))


def test_the_steps_of_every_kind():
    found = drawn(number=30_000)
    steps = {
        kind: {d.step for d in found if d.kind == kind}
        for kind in ("first", "basic", "rollout")
    }
    assert steps["first"] == {1}
    assert steps["basic"] == set(range(2, 17))
    assert steps["rollout"] == set(range(1, 16))
    numbers = counted(found)
    assert numbers["basic_with_history"] / numbers["basic"] == pytest.approx(
        0.5, abs=0.025
    )
    # Every one of the fifteen steps before a drawing is learned from, and alike.
    places = Counter(d.step for d in found if d.visual)
    assert places.keys() == set(range(1, 16))
    assert max(places.values()) < 1.3 * min(places.values())
    assert not any(d.history for d in found if d.kind != "basic")


def test_what_a_prediction_has_begun_with():
    assert role(draw("first", 1), 1) == "first"
    assert role(draw("basic", 4), 4) == "basic"
    assert role(draw("basic", 4, history=True), 4) == "basic_with_history"
    assert role(draw("rollout", 4), 5) == "rollout_1"
    assert role(draw("rollout", 4, visual=True), 6) == "rollout_2_drawn"


def test_which_steps_have_a_loss():
    assert scored(draw("first", 1), CFG) == (1,)
    assert scored(draw("basic", 16), CFG) == (16,)
    assert scored(draw("rollout", 1), CFG) == (2, 3)
    assert scored(draw("rollout", 14), CFG) == (15, 16)
    assert scored(draw("rollout", 15), CFG) == (16,)
    assert [flow_time(t, CFG) for t in (1, 9, 16)] == [0, 0.5, 0.9375]


@pytest.mark.parametrize(
    "changes, moved",
    [
        (dict(visual=0.25), {"visual"}),
        (dict(basic_history=0.1), {"history"}),
        (dict(stochastic_depth=0.5), {"kept"}),
    ],
)
def test_another_setting_moves_nothing_else(changes, moved):
    """Each choice has random numbers of its own."""
    other = CFG.model_copy(update=changes)

    def of(cfg):
        return [d for i in range(300) for d in draws(cfg, f"test:{i}", 0.5, cfg.visual)]

    pairs = list(zip(of(CFG), of(other), strict=True))
    found = {
        name
        for a, b in pairs
        for name in a._fields
        if getattr(a, name) != getattr(b, name)
    }
    assert found == moved


def test_the_validation_keeps_all_kinds():
    """Of all draws: 10, 45 and 45 percent, whatever the training has by then."""
    cfg = CFG.model_copy(update=dict(rollout=0.2))
    found = [x for i in range(MANY) for x in watched(CFG, f"clip_{i}")]
    assert found[:400] == [x for i in range(100) for x in watched(cfg, f"clip_{i}")]
    shares = {kind: n / len(found) for kind, n in counted(found).items()}
    assert shares["first"] == pytest.approx(0.1, abs=0.01)
    assert shares["basic"] == pytest.approx(0.45, abs=0.015)
    assert shares["rollout"] == pytest.approx(0.45, abs=0.015)


def test_a_view_of_the_validation_always_has_the_same_draws_and_no_drawing():
    found = [watched(CFG, f"clip_{i}") for i in range(200)]
    assert found[3] == watched(CFG, "clip_3") != found[4]
    assert not any(d.redrawn for x in found for d in x)
    assert any(d.kind == "rollout" for x in found for d in x)
