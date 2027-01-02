"""The rule of E038.md, at its limits."""

import numpy as np
import pytest

from src.tasks.mono_scene_fm.evaluation.metrics import PRIMARY
from src.tasks.mono_scene_fm.rollout.choice import STEADY, choose, listed
from src.tasks.mono_scene_fm.rollout.conditions import EARLIER, NONE, every, singles

CLIPS = [f"clip_{i}" for i in range(11)]
ALL = every(16)
NOISE = np.linspace(-1, 1, len(CLIPS))


def ends(gains, worst=None, steady=None, noise=0.0):
    """Each set gets its gain in points. ``worst`` takes it from the ball and gives
    it to the pelvis, and ``steady`` are ratios to none."""
    found = {}
    for s in (NONE, *singles(16), EARLIER, ALL):
        gain = gains.get(s, 0.0) + (noise * NOISE if s else 0 * NOISE)
        shift = (worst or {}).get(s, 0.0)
        more = dict(zip(PRIMARY, (-shift, shift, 0.0), strict=True))
        ratio = (steady or {}).get(s, {})
        found[s] = {
            clip: {
                m: 0.1 * (1 + i) * float(np.exp(-(gain[i] + more[m]) / 100))
                for m in PRIMARY
            }
            | {m: 2.0 * ratio.get(m, 1.0) for m in STEADY}
            for i, clip in enumerate(CLIPS)
        }
    return found


def test_the_largest_gain_of_one_drawing_wins():
    found = choose(ends({(9,): 6.0, (4,): 5.0, EARLIER: 7.9, ALL: 7.9}), 16)
    assert (found.drawn, found.single, found.second) == ((9,), (9,), EARLIER)
    assert found.gains[9,].mean == pytest.approx(6)
    assert not found.dropped


def test_of_equal_ones_the_one_whose_worst_error_is_best():
    gains = {(3,): 6.0, (9,): 5.6, (12,): 5.4}
    found = choose(ends(gains, worst={(3,): 8.0, (12,): 0.0}), 16)
    assert found.single == (9,)
    assert found.gains[3,].worst == pytest.approx(2)
    assert found.gains[9,].worst == pytest.approx(-5.6)


def test_several_drawings_have_to_be_clearly_better():
    """Then by the same rule against what has been chosen so far."""
    gains = {(9,): 6.0, EARLIER: 8.1}
    found = choose(ends(gains), 16)
    assert (found.drawn, found.single, found.second) == (EARLIER, (9,), (9,))
    assert choose(ends(gains | {ALL: 10.0}), 16).drawn == EARLIER
    assert choose(ends(gains | {ALL: 10.2}), 16).drawn == ALL
    # As large in the mean, but not in all draws of the clips.
    wide = ends(gains)
    for i, clip in enumerate(CLIPS):
        for m in PRIMARY:
            wide[EARLIER][clip][m] *= np.exp(-20 * NOISE[i] / 100)
    assert choose(wide, 16).drawn == (9,)


@pytest.mark.parametrize("metric", STEADY)
def test_what_moves_worse_is_dropped_first(metric):
    """Though it has the largest gain. Exactly 5% are allowed."""
    gains = {(9,): 6.0, (4,): 5.0, (5,): 4.0, EARLIER: 9.0}
    steady = {(9,): {metric: 1.051}, (4,): {metric: 1.0499}, EARLIER: {metric: 1.06}}
    found = choose(ends(gains, steady=steady), 16)
    assert (found.drawn, found.second) == ((4,), (5,))
    assert set(found.dropped) == {(9,), EARLIER}
    assert list(found.dropped[9,]) == [metric]


def test_without_a_gain_nothing_is_chosen():
    worse = {s: -1.0 for s in singles(16)}
    found = choose(ends(worse | {(7,): -0.2, EARLIER: 9.0}), 16)
    assert found.drawn is None and found.single == (7,)
    all_bad = {s: {STEADY[0]: 1.2} for s in singles(16)}
    found = choose(ends({EARLIER: 9.0}, steady=all_bad), 16)
    assert found.drawn is None and found.single is None


def test_a_gain_that_may_be_none_is_called_so():
    sure = choose(ends({(9,): 6.0}, noise=1.0), 16)
    unsure = choose(ends({(9,): 1.0}, noise=20.0), 16)
    assert sure.drawn == unsure.drawn == (9,)
    assert not any("示せなかった" in r for r in sure.reasons)
    assert any("示せなかった" in r for r in unsure.reasons)


def test_only_the_registered_sets_and_whole_clips_are_compared():
    found = ends({(9,): 6.0})
    with pytest.raises(ValueError, match="registered"):
        choose({k: v for k, v in found.items() if k != (3,)}, 16)
    with pytest.raises(ValueError, match="same clips"):
        choose(found | {(3,): dict(list(found[3,].items())[1:])}, 16)
    for wrong in (None, 0.0):
        found[3,][CLIPS[2]]["pelvis_m"] = wrong
        with pytest.raises(ValueError, match="without an error"):
            choose(found, 16)


def test_what_is_written_down():
    row = listed(choose(ends({(9,): 6.0, EARLIER: 8.5}), 16))
    assert row["drawn"] == [4, 8, 12] and row["single"] == row["second"] == [9]
    assert len(row["gains"]) == 17
    assert row["limits"] == dict(alike=0.5, clearly=2.0, worse=1.05)
