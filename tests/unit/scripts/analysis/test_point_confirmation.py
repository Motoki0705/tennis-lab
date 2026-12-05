"""Synthetic checks for the E001 replay and train output boundary."""

from __future__ import annotations

import json

import numpy as np
import pytest
from numpy.typing import NDArray

from scripts.analysis.point_confirmation.baseline import train_view
from scripts.analysis.point_confirmation.local_evidence import (
    POLICIES,
    DiagnosticFlight,
    Gate,
    measured_gap,
    nearby_match,
)
from scripts.analysis.point_confirmation.replay import (
    LOCAL_ITEMS,
    Mask,
    MaskRow,
    Reference,
    enumerate_worlds,
    one_point_options,
    validate_reference,
)
from src.tennis_scene.analytics.geometry import BallTrajectory, GeometryEvent
from src.tennis_scene.analytics.point_outcome.rules import PointOutcome
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    TERMINAL_MODES,
    LocalPoint,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import ReferencePoint
from src.tennis_scene.analytics.point_outcome.sequence.hypotheses import PointOption
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from src.tennis_scene.ball_events.rules import BallEvent
from src.utils.tennis_match import InitialCondition, MatchSetup
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount


def test_flight_gap_requires_measured_endpoints_and_respects_fixed_limits() -> None:
    measured: NDArray[np.bool_] = np.ones(16, dtype=np.bool_)
    measured[2:10] = False
    shot = GeometryEvent("shot", 1, "shot")
    bounce = GeometryEvent("bounce", 11, "bounce")
    track = BallTrajectory(np.zeros((16, 3)), measured, 120)
    gates: list[Gate] = []
    strict = DiagnosticFlight(
        track,
        (shot, bounce),
        SOFT_TENNIS_STANDARD,
        corroborate=False,
        policy=POLICIES["gap_4"],
        gates=gates,
    )
    nominal = DiagnosticFlight(
        track,
        (shot, bounce),
        SOFT_TENNIS_STANDARD,
        corroborate=False,
        policy=POLICIES["design"],
        gates=gates,
    )
    assert strict.link_hold(shot, bounce) == "tracking_gap"
    assert nominal.link_hold(shot, bounce) is None
    assert gates[0].frames == tuple(range(2, 10))
    assert measured_gap(measured, 2, 11) == ()


def test_nearby_contact_is_unique_per_radius_and_outside_original_window() -> None:
    first = BallEvent("bounce", 24, 0.4, 1.0, {}, ())
    further = BallEvent("bounce", 26, 0.45, 1.0, {}, ())
    gap = BallEvent("bounce", 23, 0.38, 1.0, {}, ("spans_ball_gap",))
    inside = BallEvent("bounce", 21, 0.35, 1.0, {}, ())
    assert nearby_match((first, further, gap), "bounce", 20, 22, 3) == first
    assert nearby_match((first, further, gap), "bounce", 20, 22, 5) is None
    assert nearby_match((first, inside), "bounce", 20, 22, 3) is None


def test_world_replay_obeys_terminal_condition_and_distance() -> None:
    before = ScoreCount((4, 3), (3, 0))
    after = ScoreCount((5, 3), (0, 0))
    setup = MatchSetup(
        ScoringRules.soft_tennis(9),
        "doubles",
        (InitialCondition(before, first_server="A", team_a_end=1),),
    )
    ref = Reference(
        ReferencePoint(
            "sample",
            "train",
            before=before,
            after=after,
            winner="A",
            server="B",
            game_ended=True,
            winner_side=1,
            reference_opening_a_end=1,
        ),
        dict.fromkeys(LOCAL_ITEMS),
    )
    evidence = MaskRow(
        PointOption(1, point=LocalPoint(0, 1, PointOutcome()), latent=True),
        (),
        {},
    )
    mask = Mask(((evidence,),), {}, 1)
    validate_reference(setup, (ref,), "match_complete", first_server_is_a=True)
    unconstrained = enumerate_worlds(
        setup, (ref,), mask, "unconstrained", distances=(0, 1)
    )
    terminal = enumerate_worlds(setup, (ref,), mask, "match_complete", distances=(0, 1))
    assert unconstrained.values[0][0]["score_after"] == {after}
    assert unconstrained.values[1][0]["score_after"] == {
        after,
        ScoreCount((4, 3), (3, 1)),
    }
    assert terminal.values[1][0]["score_after"] == {after}
    assert terminal.values[1][0]["winner_team"] == {"A"}


def test_one_point_mask_keeps_rejected_splits_without_scoring_twice() -> None:
    rows = (
        (
            PointOption(1, rejected=2),
            PointOption(1, LocalPoint(0, 5, PointOutcome())),
            PointOption(2, LocalPoint(0, 10, PointOutcome()), rejected=1),
        ),
        (
            PointOption(2, rejected=3),
            PointOption(2, LocalPoint(5, 10, PointOutcome())),
        ),
    )
    options = one_point_options(rows)
    assert len(options) == 3
    spans = [
        (row.option.point.start, row.option.point.end, row.skipped_rejections)
        for row in options
        if row.option.point is not None
    ]
    assert set(spans) == {(0, 5, 3), (0, 10, 0), (5, 10, 2)}


def test_global_minimum_rejection_is_chosen_before_the_distance_limit() -> None:
    before = ScoreCount((4, 3), (3, 0))
    expected_after = ScoreCount((4, 3), (3, 1))
    setup = MatchSetup(
        ScoringRules.soft_tennis(9),
        "doubles",
        (InitialCondition(before, first_server="A", team_a_end=1),),
    )
    cue = MaskRow(
        PointOption(
            1,
            point=LocalPoint(0, 1, PointOutcome(winner_side=1)),
            latent=True,
        ),
        (),
        {},
    )
    reference = Reference(
        ReferencePoint(
            "sample",
            "train",
            before=before,
            after=expected_after,
            winner="B",
            winner_side=-1,
            server="B",
            game_ended=False,
            reference_opening_a_end=1,
        ),
        dict.fromkeys(LOCAL_ITEMS),
    )
    report = enumerate_worlds(
        setup,
        (reference,),
        Mask(((cue,),), {}, 1),
        "unconstrained",
        distances=(0, 1),
    )
    assert report.rejection_by_distance == {0: 1, 1: 0, "exact": 0}
    assert report.values[0][0]["winner_team"] == {"B"}
    assert report.minimum_values[0][0]["winner_team"] == set()
    assert report.values["exact"][0]["winner_team"] == {"A", "B"}
    assert report.minimum_values["exact"][0]["winner_team"] == {"A"}


def test_historic_reference_and_rows_are_reduced_to_train() -> None:
    split_rows = {
        "train": {"marker": "keep", "score_path_included": True},
        "val": {"marker": "drop", "score_path_included": False},
    }
    condition = {
        "splits": {**split_rows, "overall": {"marker": "drop", "score_path_included": False}},
        "opening": {"marker": "drop"},
    }
    report = {
        "modes": dict.fromkeys(
            TERMINAL_MODES,
            {
                "splits": split_rows,
                "conditions": {"B-control": condition},
            },
        ),
        "terminal_cause_reference": {
            "excluded": [{"split": "test", "marker": "drop"}],
            "whole_match_points": 2,
            "sha256": "pin",
        },
    }
    output = train_view(report, require_only_train=False)
    assert "drop" not in json.dumps(output)
    assert "whole_match_points" not in output["terminal_cause_reference"]
    for mode in output["modes"].values():
        assert mode["conditions"]["B-control"]["splits"]["overall"] == {"score_path_included": True}
    with pytest.raises(ValueError, match="train-only"):
        train_view(report, require_only_train=True)
