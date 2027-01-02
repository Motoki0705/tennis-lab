"""Which draws an update has, and which of their steps have a loss."""

from itertools import chain

import pytest

from src.tasks.mono_scene_fm.rollout.config import load
from src.tasks.mono_scene_fm.rollout.schedule import (
    counted,
    draws,
    flow_time,
    of_update,
    rolled,
    scored,
    watched,
)
from tests.support.tasks.mono_scene_fm.rollout import draw

CFG = load()
MANY = 5_000  # updates of four draws: a share of 0.45 has an error of 0.0035


def drawn(cfg=CFG, number=50_000, visual=0.25):
    share = rolled(cfg, number)
    every = (draws(cfg, f"test:{i}", share, visual) for i in range(MANY))
    return list(chain.from_iterable(every))


@pytest.mark.parametrize(
    "number, rollout",
    [(1, 0), (20_000, 0), (25_000, 0.1125), (30_000, 0.225), (40_000, 0.45)]
    + [(50_000, 0.45)],
)
def test_the_shares_of_the_kinds(number, rollout):
    """The table of the issue, §3.4."""
    found = counted(drawn(number=number))
    total = 4 * MANY
    assert found["first"] / total == pytest.approx(0.1, abs=0.01)
    assert found["rollout"] / total == pytest.approx(rollout, abs=0.015)
    assert found["basic"] / total == pytest.approx(0.9 - rollout, abs=0.015)
    assert found["first"] + found["basic"] + found["rollout"] == total


def test_a_drawing_only_after_the_last_update_without_one():
    always = CFG.model_copy(update=dict(visual=0.999))

    def any_drawing(numbers):
        return any(d.redrawn for n in numbers for d in of_update(always, n - 1))

    assert not any_drawing(range(39_900, 40_001))
    assert any_drawing(range(40_001, 40_010))


def test_the_steps_of_every_kind():
    found = drawn()
    steps = {
        kind: {d.step for d in found if d.kind == kind}
        for kind in ("first", "basic", "rollout")
    }
    assert steps["first"] == {1}
    assert steps["basic"] == set(range(2, 17))
    assert steps["rollout"] == set(range(1, 16))
    numbers = counted(found)
    assert numbers["visual"] / numbers["rollout"] == pytest.approx(0.25, abs=0.02)
    assert numbers["basic_with_history"] / numbers["basic"] == pytest.approx(
        0.5, abs=0.025
    )
    # Every one of the fifteen steps before a drawing is learned from.
    assert {d.step for d in found if d.visual} == set(range(1, 16))
    assert not any(d.history for d in found if d.kind != "basic")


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
        (dict(visual=0.75), {"visual"}),
        (dict(basic_history=0.1), {"history"}),
        (dict(rollout_steps=(1, 5)), {"step"}),
        (dict(stochastic_depth=0.5), {"kept"}),
        (dict(rollout_history="before"), {"history"}),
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


def test_a_head_with_a_history_has_a_step_before_it():
    found = drawn(CFG.model_copy(update=dict(rollout_history="before")))
    heads = [d for d in found if d.kind == "rollout"]
    assert all(d.history == (d.step > 1) for d in heads)


def test_a_view_of_the_validation_always_has_the_same_draws_and_no_drawing():
    found = [watched(CFG, f"clip_{i}") for i in range(200)]
    assert found[3] == watched(CFG, "clip_3") != found[4]
    assert not any(d.redrawn for x in found for d in x)
    assert any(d.kind == "rollout" for x in found for d in x)
