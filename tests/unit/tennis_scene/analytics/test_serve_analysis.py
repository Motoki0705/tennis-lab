from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from src.tennis_scene.analytics.geometry import BIN_VERSION, DEFINITION_VERSION
from src.tennis_scene.analytics.metrics import (
    MATCH_SEQUENCE_SOURCE,
    METRIC_DEFINITIONS,
    MatchPointId,
)
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from src.tennis_scene.analytics.serve_analysis import observe_serves
from src.tennis_scene.analytics.statistics import Subject, _cell, _serve_analysis_sample
from src.tennis_scene.analytics.statistics_attribution import Attribution, Row, Tables
from src.tennis_scene.analytics.statistics_inputs import (
    CanonicalPoint,
    Contact,
    StatisticsInput,
)
from src.tennis_scene.analytics.statistics_outcome_gt import OUTCOME_GT_ATTEMPT_SOURCE
from src.tennis_scene.analytics.statistics_outcomes import PointFacts, ShotFacts


def _example(
    *, id: int = 1, end: int = -1, contact_x: float = 1.4, landing_x: float = -2.2,
    points: tuple[int, int] = (0, 0), server: str = "A", winner: str = "B",
    score_source: str = "projects_json", result: str = "in", number: int = 2,
    speed: float | None = 30.0, status: str = "certain",
    conflicting_field: str | None = None,
    gt_result_only: bool = False,
) -> tuple[CanonicalPoint, Row]:
    event: Row = {
        "id": 10 + id, "kind": "shot", "subtype": "serve_overhead", "court_side": end,
        "status": status, "statistical_eligible": True,
    }
    attempt: Row = {
        "id": 100 + id, "ball_event_id": event["id"], "serve_number": number,
        "result": result, "source_kind": MATCH_SEQUENCE_SOURCE,
        "evidence_json": (
            {"outcome_gt_conflict": {"fields": [conflicting_field]}}
            if conflicting_field else {}
        ),
    }
    if gt_result_only:
        attempt.update(
            source_kind=OUTCOME_GT_ATTEMPT_SOURCE,
            evidence_json={
                "outcome_gt": {"numbered": False},
                "s3_observation": {"source_kind": MATCH_SEQUENCE_SOURCE, "serve_number": number},
            },
        )
    facts = ShotFacts(
        event, Attribution(), "serve", attempt=attempt,
        excluded="service_let" if result == "let" else None,
    )
    geometry: Row = {
        "id": 200 + id, "ball_event_id": event["id"], "profile_id": 1,
        "definition_version": DEFINITION_VERSION, "bin_version": BIN_VERSION,
        "contact_x_m": contact_x, "outgoing_speed_mps": speed,
        "first_bounce_x_m": landing_x, "first_bounce_y_m": -end * 5.1,
        "landing_source_kind": "observed",
        "quality_json": {
            "contact_window_fully_observed": True, "landing_window_fully_observed": True,
        },
    }
    shot = Contact(
        (facts,), id, None, geometry if result != "let" else None,
        (geometry["id"],) if result != "let" else (),
    )
    row: Row = {
        "id": id, "score_source": score_source,
        "server_team": server, "winner_team": winner,
        "score_before_json": {"games": [0, 0], "points": list(points)},
    }
    view = PointFacts(row, {"id": id}, (facts,), (attempt,), {}, {}, confirmed_outcome=True)
    return CanonicalPoint((view,), MatchPointId(1, f"p{id}"), id, None, (shot,)), geometry


def _input(*examples: tuple[CanonicalPoint, Row]) -> tuple[Tables, StatisticsInput]:
    points = tuple(point for point, _ in examples)
    tables = {
        "match_contexts": [{
            "sport_type": "soft_tennis",
            "rules_json": {"type": "soft_tennis", "version": "jsta-2021.v1", "match_games": 9},
        }],
        "ingest_runs": [{"projects_json_sha256": "b" * 64}],
        "shot_geometry_features": [geometry for _, geometry in examples],
        "court_net_profiles": [{"id": 1, **SOFT_TENNIS_STANDARD.to_record()}],
    }
    return tables, StatisticsInput(
        points, tuple(shot for point in points for shot in point.shots), {}, (), (), (),
    )


@pytest.mark.parametrize(
    ("end", "x", "bounce_x", "points", "side", "course"),
    [
        (-1, 1.4, -2.2, (0, 0), "deuce", "body"),
        (1, -1.4, 3.4, (3, 3), "deuce", "wide"),
        (-1, -1.4, 0.9, (4, 3), "ad", "t"),
        (1, 1.4, -0.9, (0, 1), "ad", "t"),
    ],
)
def test_serve_side_uses_server_perspective_and_score(
    end: int, x: float, bounce_x: float, points: tuple[int, int], side: str, course: str,
) -> None:
    [serve] = observe_serves(*_input(_example(
        end=end, contact_x=x, landing_x=bounce_x, points=points, server="B", winner="A",
    )))
    assert (serve.score_side, serve.contact_side, serve.side.value) == (side, side, side)
    assert serve.course.value == course
    assert serve.number.value == 2
    assert serve.number_basis == MATCH_SEQUENCE_SOURCE
    assert serve.number_restriction == "serve_number_depends_on_own_result"
    assert serve.result.value == "in"
    assert serve.point_outcome.value == "lost"
    assert serve.score.source_sha256 == "b" * 64
    assert serve.speed_kmh.value == 108.0


@pytest.mark.parametrize(
    ("changes", "side_reason", "outcome"),
    [
        ({"contact_x": -1.4}, "score_contact_side_conflict", "lost"),
        ({"contact_x": 0.01}, "serve_contact_near_center_line", "lost"),
        ({"score_source": "match_sequence"}, "human_score_not_confirmed", None),
        ({"status": "probable"}, "serve_contact_uncertain", "lost"),
    ],
)
def test_serve_holds_keep_independent_evidence(
    changes: dict[str, Any], side_reason: str, outcome: str | None,
) -> None:
    [serve] = observe_serves(*_input(_example(**changes)))
    assert serve.side.value is None
    assert serve.side.missing_reason == side_reason
    assert serve.course.missing_reason == side_reason
    assert serve.point_outcome.value == outcome
    if outcome is None:
        assert serve.point_outcome.missing_reason == side_reason


def test_let_retains_attempt_and_independent_ball_observation() -> None:
    [serve] = observe_serves(*_input(_example(result="let")))
    assert serve.result.value == "let"
    assert serve.number.value == 2
    assert serve.event_ids == (11,)
    assert serve.attempt_id == 101
    assert serve.side.value == "deuce"


def test_gt_result_without_a_number_keeps_the_sequence_number_evidence() -> None:
    [serve] = observe_serves(*_input(_example(gt_result_only=True)))
    assert serve.number.value == 2
    assert serve.number_basis == MATCH_SEQUENCE_SOURCE
    assert serve.number_restriction == "serve_number_depends_on_own_result"
    assert serve.result.value == "in"


@pytest.mark.parametrize(
    ("conflict", "number", "result", "metric_hold"),
    [
        ("fault_cause", 1, "fault", None),
        ("serve_number", None, "fault", None),
        ("result", 1, None, "outcome_gt_serve_conflict"),
    ],
)
def test_serve_gt_conflict_holds_only_the_disputed_facts(
    conflict: str, number: int | None, result: str | None, metric_hold: str | None,
) -> None:
    [serve] = observe_serves(*_input(_example(
        number=1, result="fault", conflicting_field=conflict,
    )))
    assert serve.attempt_conflicts == (conflict,)
    assert (serve.side.value, serve.point_outcome.value) == ("deuce", "lost")
    assert (serve.number.value, serve.result.value, serve.hold) == (number, result, metric_hold)


def test_serve_metrics_keep_attempts_and_feature_coverage_separate() -> None:
    serves = tuple(observe_serves(*_input(
        _example(id=1, result="fault", number=1),
        _example(id=2, speed=40.0),
        _example(id=3, result="let"),
        _example(id=4, speed=None),
        _example(id=5, contact_x=-1.4),
        _example(id=6, winner="A"),
        _example(id=7, server="B", winner="A"),
    )))
    subject = Subject("team", "A")
    condition = {"serve_side": "deuce", "point_outcome": "lost"}
    speed = _cell(
        METRIC_DEFINITIONS["serve.mean_speed"], subject,
        (_serve_analysis_sample("serve.mean_speed", subject, serve, condition) for serve in serves),
        {"bins": condition}, reference=True,
    )
    assert speed.record.value == 126
    assert speed.record.estimate_kind == "reference"
    assert speed.record.filters["confirmation_evidence"]["measurement_sum"] == 252
    assert speed.record.source_ids["denominator_serve_attempt_ids"] == [101, 102]
    assert speed.record.source_ids["denominator_support_shot_geometry_ids"] == [201, 202]
    assert speed.unknown_by_reason == {
        "outgoing_speed_unavailable": 1, "score_contact_side_conflict": 1,
    }
    assert speed.record.excluded_by_reason == {
        "service_let": 1, "outside_serve_condition": 1, "other_service_team": 1,
    }
    bins = {**condition, "serve_type": "serve_underhand"}
    underhand = _cell(
        METRIC_DEFINITIONS["serve.type_share"], subject,
        (_serve_analysis_sample("serve.type_share", subject, serve, bins) for serve in serves),
        {"bins": bins}, reference=True,
    ).record
    assert (underhand.value, underhand.numerator, underhand.denominator) == (0, 0, 3)
    with pytest.raises(ValueError, match="Invalid serve analysis conditions"):
        replace(underhand, filters={"bins": condition})
