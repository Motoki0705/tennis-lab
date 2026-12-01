from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import conditions as design
import numpy as np
from evaluate import PredictedPoint
from evaluate_degradation import hold_reasons, read_plan, retains_decisions
from numpy.typing import NDArray
from replay_inputs import ReferenceClip

from src.tennis_scene.analytics.point_outcome.rules import PointOutcome
from src.tennis_scene.evaluation.ball3d.coverage import BallSamples


def test_registered_grid_includes_every_pair_and_seed_once() -> None:
    plan = read_plan()
    specs = design.conditions(plan)
    assert len(specs) == len({spec.name for spec in specs}) == 116
    assert {spec.seed for spec in specs if spec.family == "gap"} == {3033, 3034, 3035}
    assert {
        (spec.track, spec.value) for spec in specs if spec.family == "recovery"
    } == {
        (track, radius)
        for track in ("baseline", "score-020", "pair-020-temporal")
        for radius in (3, 8, 16, 32)
    }


def test_paired_gap_conditions_use_one_identical_eligible_clip_and_keep_the_event() -> (
    None
):
    valid: NDArray[np.bool_] = np.ones(30, dtype=bool)
    ball = BallSamples(np.ones((30, 3), dtype=np.float32), valid, valid)
    data = design.ClipBalls(2, ball, {}, {"serve": (1, 13), "reply": (13, 29)})
    for place, expected in (("before", [10, 11, 12]), ("after", [14, 15, 16])):
        spec = design.Condition(place, "gap", 3, 3033, placement=place)
        changed, placed = design.apply_condition(data, spec, max_gap=12, outlier_m=10)
        assert placed == 1
        np.testing.assert_array_equal(np.flatnonzero(~changed.observed), expected)
    small = design.Condition("random-small", "gap", 1, 3033, placement="random")
    large = design.Condition("random-large", "gap", 12, 3033, placement="random")
    a, count_a = design.apply_condition(data, small, max_gap=12, outlier_m=10)
    b, count_b = design.apply_condition(data, large, max_gap=12, outlier_m=10)
    assert (count_a, count_b) == (1, 1)
    assert (
        np.flatnonzero(~a.observed).tolist() == np.flatnonzero(~b.observed)[:1].tolist()
    )
    assert np.diff(np.flatnonzero(~b.observed)).tolist() == [1] * 11


def test_retention_checks_each_correct_count_and_inclusive_false_confirmation_limit() -> (
    None
):
    def scores(terminal: int, winner: int, false: int) -> dict[str, dict[str, int]]:
        return {
            "terminal_cause": {"correct": terminal},
            "winner_team": {"correct": winner},
            "terminal_and_winner": {
                "correct": terminal + winner,
                "false_confirmed": false,
            },
        }

    plan = read_plan()
    reference = scores(8, 9, 0)
    assert retains_decisions(scores(4, 5, 1), reference, plan)
    assert not retains_decisions(scores(4, 4, 0), reference, plan)
    assert not retains_decisions(scores(4, 5, 2), reference, plan)
    assert not retains_decisions(scores(0, 0, 0), reference, plan)


def test_outcome_hold_counts_use_matched_point_and_preserve_cause_only_holds() -> None:
    clip = cast(ReferenceClip, SimpleNamespace(point_bounds=(10.0, 11.0), pairs=()))
    unmatched = PredictedPoint(
        (0.0, 1.0), PointOutcome(hold_reason="tracking_gap"), None, ()
    )
    cause_only = PredictedPoint(
        (10.1, 11.0), PointOutcome(cause_hold_reason="ambiguous_out"), "A", ()
    )
    assert hold_reasons(clip, []) == {
        "terminal_cause": {"no_predicted_point": 1},
        "winner_team": {"no_predicted_point": 1},
        "all_predicted_points": {},
    }
    assert hold_reasons(clip, [unmatched])["terminal_cause"] == {"no_point_match": 1}
    assert hold_reasons(clip, [unmatched, cause_only]) == {
        "terminal_cause": {"ambiguous_out": 1},
        "winner_team": {},
        "all_predicted_points": {"tracking_gap": 1},
    }
