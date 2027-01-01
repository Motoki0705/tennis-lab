"""The updates of the three short trainings, and the lines that decide about them."""

from itertools import islice

import numpy as np
import pytest

from src.tasks.mono_scene_fm.compression import short, short_tables
from src.tasks.mono_scene_fm.compression.fixed_tables import CLIPS
from src.tasks.mono_scene_fm.compression.short import SEGMENTS, planned
from src.tasks.mono_scene_fm.selfcorrect.config import load
from src.tasks.mono_scene_fm.selfcorrect.order import steps
from src.tasks.mono_scene_fm.selfcorrect.schedule import draws_a_picture, of_update

VIEWS = 640
BASIC, VISUAL = SEGMENTS
CFG = load()
COUNT = CFG.draws


def places(order):
    return [(s.view, s.mirrored) for s in order]


def test_the_first_segment_goes_round_the_first_views_of_the_run_without_drawings():
    order = planned(CFG, VIEWS, BASIC)
    run = [*islice(steps(CFG, VIEWS), BASIC.updates)]
    size = BASIC.examples
    assert [s.done for s in order] == [*range(2000)] and size == 240
    assert places(order[:size]) == places(run[:size])
    # Every later round has each of them once, and in another order.
    first = set(places(order[:size]))
    rounds = [places(order[i : i + size]) for i in range(0, 2000 - size, size)]
    assert len(first) == size and all({*r} == first for r in rounds)
    assert len({tuple(r) for r in rounds}) == len(rounds)
    assert not any(s.redrawn for s in order)
    for done in (0, 1, 1999):
        mine, usual = order[done].draws[:COUNT], of_update(CFG, done)
        assert [(d.s, d.first, d.second) for d in mine] == [
            (d.s, d.first, d.second) for d in usual
        ]
        assert [d.kind == "alone" for d in mine] == [d.kind == "alone" for d in usual]


def test_the_last_segment_is_the_run_itself_and_reads_frames_for_either_seed():
    order = planned(CFG, VIEWS, VISUAL)
    run = [*islice(steps(CFG, VIEWS, 40_000), VISUAL.updates)]
    assert len(order) == 500 and places(order) == places(run)
    assert [s.done for s in order] == [*range(40_000, 40_500)]
    assert [s.draws[:COUNT] for s in order] == [s.draws for s in run]
    others = [s.draws[COUNT:] for s in order]
    assert all(
        d.s != e.s or d.s == 0
        for s, other in zip(run, others, strict=True)
        for d, e in zip(s.draws, other, strict=True)
    )
    # What the time of the job was planned with.
    drawn = (
        [draws_a_picture(s.draws) for s in run],
        [draws_a_picture(x) for x in others],
        [s.redrawn for s in order],
    )
    assert [sum(x) for x in drawn] == [232, 233, 363]


def cells(**found):
    """Mean and both ends of an interval, by the error."""
    return {
        key: dict(mean=mean, ci95=[low, high], rallies=CLIPS)
        for key, (mean, low, high) in found.items()
    }


SEED = cells(
    ball_m=(-0.01, -0.03, 0.01), pelvis_m=(0, -0.01, 0.01), mpjpe_mm=(1, 0, 3.0)
)


@pytest.mark.parametrize(
    ("ball", "passed", "unseen"),
    [
        ((0.01, 0.0, 0.02), True, False),  # below the line
        ((0.029, 0.01, 0.05), True, True),  # as far as the other seed
        ((0.031, 0.01, 0.05), False, False),
        ((-0.05, -0.09, 0.03), True, True),  # better on average
    ],
)
def test_a_scheme_stays_within_the_other_seed_or_below_the_line(ball, passed, unseen):
    scheme = cells(ball_m=ball, pelvis_m=(0.005, -0.01, 0.019), mpjpe_mm=(0.5, 0, 1.0))
    found = short_tables.decided(SEED, scheme)
    # Either of the two may be the worse one, so the range has no direction.
    assert found["ball_m"]["range"] == 0.03 and found["pelvis_m"]["range"] == 0.01
    assert (found["ball_m"]["passed"], found["ball_m"]["unseen"]) == (passed, unseen)
    assert found["pelvis_m"]["passed"] and not found["pelvis_m"]["unseen"]


def test_a_range_below_the_line_hides_nothing():
    near = dict(mean=0.009, ci95=[-0.01, 0.021], rallies=CLIPS)
    found = short_tables.decided(SEED, SEED | dict(pelvis_m=near))
    assert found["pelvis_m"]["passed"] and not found["pelvis_m"]["unseen"]
    with pytest.raises(ValueError, match="all clips"):
        short_tables.decided(SEED, SEED | dict(pelvis_m=near | dict(rallies=10)))


def trained(norms, scheme="Q2"):
    its = object.__new__(short_tables.Trained)
    its.scheme = scheme
    its.rows = {
        label: [dict(grad_norm_before_clip=x) for x in values]
        for label, values in zip((short.BASE, short.SEED, scheme), norms, strict=True)
    }
    return its


def test_a_surge_is_twice_the_larger_of_the_two_on_the_stored_features():
    usual, other = np.linspace(1, 2, 200), np.linspace(1, 3, 200)
    assert not trained([usual, other, 2 * other]).gradients()["surge"]
    once = other.copy()
    once[0] = 6.1
    found = trained([usual, other, once]).gradients()
    assert found["surge"] and found["limits"]["max"] == 6
    assert found["norms"]["Q2"]["p99"] < found["limits"]["p99"]
