from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from src.tennis_scene.analytics.geometry import (
    BIN_VERSION,
    DEFINITION_VERSION,
    LEGACY_BIN_VERSION,
)
from src.tennis_scene.analytics.identity.serve_merge import ServeView, merge_serve_views
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import (
    MATCH_SEQUENCE_SOURCE,
    METRIC_DEFINITIONS,
    MatchPointId,
)
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from src.tennis_scene.analytics.serve_analysis import Fact, observe_serves
from src.tennis_scene.analytics.statistics import PracticalPopulation
from src.tennis_scene.analytics.statistics_attribution import Attribution, Row, Tables
from src.tennis_scene.analytics.statistics_cells import Cell, evaluate_cell
from src.tennis_scene.analytics.statistics_inputs import (
    CanonicalPoint,
    Contact,
    StatisticsInput,
    statistics_input,
)
from src.tennis_scene.analytics.statistics_outcome_gt import OUTCOME_GT_ATTEMPT_SOURCE
from src.tennis_scene.analytics.statistics_outcomes import PointFacts, ShotFacts
from src.tennis_scene.analytics.statistics_point_samples import serve_analysis_sample
from src.tennis_scene.analytics.statistics_samples import Subject
from tests.support.tennis_scene.analytics_statistics import (
    FIXTURE_GT_POLICY,
    MatchFixture,
)


def _example(
    *, id: int = 1, end: int = -1, contact_x: float = 1.4, landing_x: float = -2.2,
    points: tuple[int, int] = (0, 0), server: str = "A", winner: str = "B",
    score_source: str = "projects_json", result: str = "in", number: int = 2,
    speed: float | None = 30.0, status: str = "certain",
    conflicting_field: str | None = None,
    gt_result_only: bool = False,
    player: str | None = None,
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
        event, Attribution(player=player), "serve", attempt=attempt,
        excluded="service_let" if result == "let" else None,
    )
    geometry: Row = {
        "id": 200 + id, "ball_event_id": event["id"], "profile_id": 1,
        "definition_version": DEFINITION_VERSION, "bin_version": BIN_VERSION,
        "contact_x_m": contact_x, "outgoing_speed_mps": speed,
        "first_bounce_x_m": landing_x, "first_bounce_y_m": -end * 5.1,
        "landing_source_kind": "observed",
        "landing_result": "in",
        "quality_json": {
            "contact": {"position_source_kind": "observed"},
            "first_bounce_evidence": {"fit": {"error_xyz_m": [0.03, 0.04, 0.05]}},
            "contact_x_side": 0 if abs(contact_x) < 0.033 else (1 if -end * contact_x > 0 else -1),
            "landing_region": "service_box",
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


def _overlapping_serve(
    sides: tuple[int, int], results: tuple[str, str], *, annotate_let: bool = False,
) -> tuple[MatchFixture, Row]:
    fixture = MatchFixture()
    fixture.tables["court_net_profiles"] = [{"id": 1, **SOFT_TENNIS_STANDARD.to_record()}]
    views = []
    for side, result in zip(sides, results, strict=True):
        clip = fixture.clip(start=0.0)
        point = fixture.point(
            clip, key="shared-point", score_source="projects_json",
            score_before_json={"games": [0, 0], "points": [0, 0]},
        )
        event = fixture.event(point, 4, "serve_overhead", -1)
        fixture.geometry(
            event, profile_id=1, contact_x_m=side * 1.5, outgoing_speed_mps=25.0,
            quality_json={"contact": {"position_source_kind": "observed"}, "contact_x_side": side},
        )
        evidence_ids = [event["id"]]
        if annotate_let and result == "let":
            let = fixture.event(point, 7, "service_let", kind="net")
            evidence_ids.append(let["id"])
        attempt = fixture.attempt(point, event, 1, result)
        attempt.update(
            source_kind="derived_annotation_score",
            evidence_json={
                "number_reason": "confirmed_start_and_transitions",
                "evidence_ball_event_ids": evidence_ids,
            },
        )
        views.append(ServeView(
            attempt, clip["global_start_sec"] + event["time_s"],
            clip["global_start_sec"], clip["global_end_sec"], clip["fps"],
        ))
    [merged], holds = merge_serve_views(views)
    assert not holds
    fixture.tables["serve_attempts"] = [merged]
    return fixture, merged


def _mean_speed_cell(cells: list[Cell], outcome: str) -> Cell:
    return next(
        cell for cell in cells
        if cell.record.metric_id == "serve.mean_speed" and cell.record.subject_id == "A"
        and cell.record.filters["bins"] == {"serve_side": "deuce", "point_outcome": outcome}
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
    ("region", "number", "admitted"),
    [("service_box", 1, True), ("opponent_half", 1, False), ("service_box", None, False)],
)
def test_serve_course_and_first_in_rate_use_the_same_eligible_estimated_landing(
    region: str, number: int | None, admitted: bool,
) -> None:
    fixture = MatchFixture()
    fixture.tables["court_net_profiles"] = [{"id": 1, **SOFT_TENNIS_STANDARD.to_record()}]
    point = fixture.point(
        fixture.clip(), score_source="projects_json", winner="B",
        score_before_json={"games": [0, 0], "points": [0, 0]},
    )
    event = fixture.event(point, 4, "serve_overhead", -1)
    fixture.attempt(point, event, 1, "unknown")["serve_number"] = number
    fixture.geometry(
        event, profile_id=1, contact_x_m=1.4, first_bounce_x_m=-2.2, first_bounce_y_m=5.1,
        landing_source_kind="estimated", landing_missing_reason=None, landing_result="in",
        quality_json={
            "contact": {"position_source_kind": "observed"},
            "first_bounce_evidence": {"fit": {"error_xyz_m": [0.03, 0.04, 0.05]}},
            "contact_x_side": 1, "landing_region": region,
        },
    )
    _, cells = fixture.aggregate(practical=True)
    for metric, bins in (
        ("serve.first_in_rate", None),
        ("serve.course_share", {"serve_side": "deuce", "point_outcome": "lost", "serve_course": "body"}),
    ):
        record = next(
            cell.record for cell in cells if cell.record.metric_id == metric
            and cell.record.subject_id == "A" and cell.record.filters.get("bins") == bins
        )
        practical = record.practical_estimate
        assert record.denominator == 0 and record.value is None
        assert practical is not None
        assert (practical.numerator, practical.denominator, practical.value) == (
            int(admitted), int(admitted), 1.0 if admitted else None,
        )
        assert practical.by_source == ({"estimated_landing": 1, "unverified_estimate": 1} if admitted else {})


@pytest.mark.parametrize(
    ("serves", "counted"),
    [
        pytest.param([("sequence", 1, "unknown"), ("sequence", 1, "in")], 1, id="unknown-then-sequence-number"),
        pytest.param([("sequence", 1, "unknown"), ("manual", 1, "in")], 1, id="unknown-then-manual-number"),
        pytest.param([("sequence", 1, "unknown"), ("result-only", 1, "in")], None, id="unknown-then-unusable-number"),
        pytest.param([("manual", 1, "fault"), ("result-only", 1, "in")], 0, id="fault-then-unusable-number"),
        pytest.param([("manual", 1, "fault"), ("manual", 1, "in")], None, id="results-conflict"),
        pytest.param([("manual", 1, "in"), ("manual", 1, "in")], 0, id="results-agree"),
        pytest.param([("manual", 1, "let"), ("manual", 1, "fault"), ("manual", 2, "in")], 1, id="after-a-let"),
        pytest.param([("manual", 1, "unknown"), ("manual", 2, "in")], None, id="only-the-second-is-known"),
    ],
)
def test_first_serves_are_the_attempts_that_the_players_saved_rate_counts(
    serves: list[tuple[str, int, str]], counted: int | None,
) -> None:
    """Each case is one point: where the number comes from, the number and the result of its serves."""
    fixture = MatchFixture(outcome_gt=FIXTURE_GT_POLICY)
    fixture.gt_release()
    clip = fixture.clip()
    fixture.mappings(clip)
    point = fixture.point(clip)
    label = fixture.gt_label(point, "unknown")
    attempts = []
    for index, (source, number, result) in enumerate(serves):
        event = fixture.event(point, 4 + 20 * index, "serve_overhead", -1)
        fixture.attribute_to(event, "A")
        attempt = fixture.attempt(point, event, number, "unknown" if source == "result-only" else result)
        if source != "manual":
            attempt["source_kind"] = MATCH_SEQUENCE_SOURCE
        if source == "result-only":
            # A person saw the result but did not number the serve. The sequence's number stays on it.
            fixture.gt_attempt(label, event, None, result)
        attempts.append(attempt["id"])

    policy = InputPolicy.for_mode("gt", outcome_gt=fixture.outcome_gt)
    practical = fixture.practical(policy)
    # The observed facts alone cannot tell the counted serve.
    assert [serve.number.value for serve in observe_serves(fixture.tables, practical)] == [
        number for _, number, _ in serves
    ]
    first_serves = PracticalPopulation.of_match(fixture.tables, practical, policy).first_serves()
    expected = {} if counted is None else {attempts[counted]: ("A1", serves[counted][2])}
    assert {key: (serve.player, serve.result) for key, serve in first_serves.items()} == expected
    _, cells = fixture.aggregate(practical=True)
    [saved] = [
        cell.record.practical_estimate for cell in cells
        if (cell.record.metric_id, cell.record.subject_id) == ("serve.first_in_rate", "A1")
    ]
    assert saved is not None
    assert (saved.numerator, saved.denominator) == (
        sum(result == "in" for _, result in expected.values()), len(expected),
    )


def test_fitted_serve_landing_holds_both_course_readings_at_a_third_boundary() -> None:
    fixture = MatchFixture()
    fixture.tables["court_net_profiles"] = [{"id": 1, **SOFT_TENNIS_STANDARD.to_record()}]
    point = fixture.point(
        fixture.clip(), score_source="projects_json", winner="B",
        score_before_json={"games": [0, 0], "points": [0, 0]},
    )
    event = fixture.event(point, 4, "serve_overhead", -1)
    fixture.attempt(point, event, 1, "in")
    fixture.geometry(
        event, profile_id=1, contact_x_m=1.4,
        first_bounce_x_m=-SOFT_TENNIS_STANDARD.singles_width_m / 6 + 0.01,
        first_bounce_y_m=5.1, landing_source_kind="observed",
        landing_missing_reason=None, landing_result="in",
        quality_json={
            "contact": {"position_source_kind": "observed"},
            "first_bounce_evidence": {"fit": {"error_xyz_m": [0.03, 0.04, 0.05]}},
            "contact_x_side": 1, "landing_region": "service_box",
        },
    )
    data, _ = fixture.aggregate()
    [serve] = observe_serves(fixture.tables, data)
    practical = fixture.practical(InputPolicy.for_mode("gt"))
    [practical_serve] = observe_serves(fixture.tables, practical)
    assert serve.course == practical_serve.practical_course == Fact(None, "serve_landing_course_boundary_spanned")
    best = statistics_input(fixture.tables, input_policy=InputPolicy.for_mode("gt", best_estimate=True))
    [estimated] = observe_serves(fixture.tables, best)
    assert estimated.course.value == "t"
    [item] = estimated.course.estimates
    assert (item.reason, item.rule, item.value) == ("serve_landing_course_boundary_spanned", "use_center_course", "t")


@pytest.mark.parametrize(("x", "reason"), [(2.5, "serve_landing_outside_diagonal_half"), (None, "net_stopped")])
def test_best_serve_course_projects_wrong_half_and_excludes_net_only_from_landing_metrics(
    x: float | None, reason: str,
) -> None:
    fixture = MatchFixture()
    fixture.tables["court_net_profiles"] = [{"id": 1, **SOFT_TENNIS_STANDARD.to_record()}]
    point = fixture.point(
        fixture.clip(), score_source="projects_json", winner="B",
        score_before_json={"games": [0, 0], "points": [0, 0]},
    )
    event = fixture.event(point, 4, "serve_overhead", -1)
    fixture.attempt(point, event, 1, "fault", fault="net_error" if x is None else "out_wide")
    fixture.geometry(
        event, profile_id=1, contact_x_m=1.4, outgoing_speed_mps=25.0,
        first_bounce_x_m=x, first_bounce_y_m=5.1 if x is not None else None,
        landing_source_kind="observed" if x is not None else None,
        landing_missing_reason=None if x is not None else "net_stopped",
        landing_result="out_wide" if x is not None else "not_applicable",
        quality_json={
            "contact": {"position_source_kind": "observed"}, "contact_x_side": 1,
            "first_bounce_evidence": {"fit": {"error_xyz_m": [0.03, 0.04, 0.05]}},
            "landing_region": "service_box",
        },
    )
    conditions = {"serve_side": "deuce", "point_outcome": "lost"}
    for best in (False, True):
        data = statistics_input(fixture.tables, input_policy=InputPolicy.for_mode("gt", best_estimate=best))
        [serve] = observe_serves(fixture.tables, data)
        course = serve_analysis_sample("serve.course_share", Subject("team", "A"), serve,
                                       {**conditions, "serve_course": "t"})
        speed = serve_analysis_sample("serve.mean_speed", Subject("team", "A"), serve, conditions)
        assert speed.measurement == 90.0 and not speed.estimates
        if not best:
            assert course.reason == reason and not course.excluded and not course.estimates
        else:
            [item] = course.estimates
            assert item.reason == reason and item.row_id == 1
            if x is None:
                assert course.excluded and course.reason == "net_stopped"
                assert (item.rule, item.value) == ("exclude_no_landing", False)
            else:
                assert course.numerator_ids == (1,)
                assert (item.rule, item.value) == ("project_to_diagonal_half", "t")


@pytest.mark.parametrize(
    ("changes", "side_reason", "outcome"),
    [
        ({"contact_x": -1.4}, "score_contact_side_conflict", "lost"),
        ({"contact_x": 0.01}, "serve_contact_window_side_ambiguous", "lost"),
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


def test_serve_side_holds_when_s4_contact_fit_spans_the_center() -> None:
    point, geometry = _example(contact_x=0.06)
    geometry["quality_json"]["contact_x_side"] = 0
    [serve] = observe_serves(*_input((point, geometry)))
    assert serve.score_side == "deuce"
    assert serve.side.value is None
    assert serve.side.missing_reason == "serve_contact_window_side_ambiguous"
    sample = serve_analysis_sample(
        "serve.mean_speed", Subject("team", "A"), serve,
        {"serve_side": "deuce", "point_outcome": "lost"},
    )
    assert sample.numerator_ids is None and sample.reason == serve.side.missing_reason


def test_fitted_serve_of_the_previous_geometry_version_is_read_like_the_current_one() -> None:
    point, geometry = _example()
    [current] = observe_serves(*_input((point, geometry)))
    geometry["definition_version"] = "s4_geometry.v5"
    [previous] = observe_serves(*_input((point, geometry)))
    assert current.side.value is not None and current.course.value is not None
    assert (previous.side, previous.course, previous.speed_kmh) == (current.side, current.course, current.speed_kmh)


def test_older_s4_geometry_keeps_an_explicit_serve_side_hold() -> None:
    point, geometry = _example()
    geometry["definition_version"] = "s4_geometry.v3"
    geometry["bin_version"] = LEGACY_BIN_VERSION
    geometry["quality_json"]["contact_window_fully_observed"] = True
    del geometry["quality_json"]["contact_x_side"]
    [serve] = observe_serves(*_input((point, geometry)))
    assert serve.side.value is None
    assert serve.side.missing_reason == "serve_contact_window_side_not_generated"
    assert serve.speed_kmh.value == 108.0


@pytest.mark.parametrize(
    ("sides", "expected_side"),
    [((1, -1), None), ((-1, 1), None), ((1, 1), "deuce")],
    ids=["deuce-first", "ad-first", "agreement"],
)
def test_overlapping_serve_uses_both_contact_windows(
    sides: tuple[int, int], expected_side: str | None,
) -> None:
    fixture, attempt = _overlapping_serve(sides, ("in", "in"))
    data, cells = fixture.aggregate()
    [serve] = observe_serves(fixture.tables, data)
    assert serve.attempt_id == attempt["id"] and serve.event_ids == (1, 2)
    assert (serve.score_side, serve.contact_side, serve.side.value) == (
        "deuce", expected_side, expected_side,
    )
    assert (serve.point_outcome.value, serve.result.value, serve.speed_kmh.value) == (
        "won", "in", 90.0,
    )
    speed = _mean_speed_cell(cells, "won")
    if expected_side is None:
        reason = "overlapping_serve_contact_side_conflict"
        assert serve.side.missing_reason == serve.course.missing_reason == reason
        assert (speed.record.value, speed.record.denominator) == (None, 0)
        assert speed.unknown_by_reason == {reason: 1}
    else:
        assert (speed.record.value, speed.record.denominator) == (90.0, 1)
        assert not speed.unknown_by_reason


@pytest.mark.parametrize("annotate_let", [False, True], ids=["s3-conflict", "with-annotated-let"])
def test_overlapping_fault_and_let_hold_the_attempt_in_statistics(annotate_let: bool) -> None:
    fixture, attempt = _overlapping_serve((1, 1), ("fault", "let"), annotate_let=annotate_let)
    assert attempt["result"] == "unknown"
    assert attempt["evidence_json"]["overlapping_conflicts"] == ["result"]
    data, cells = fixture.aggregate()
    [serve] = observe_serves(fixture.tables, data)
    assert (serve.side.value, serve.point_outcome.value, serve.speed_kmh.value) == (
        "deuce", "won", 90.0,
    )
    reason = "overlapping_serve_evidence_conflict"
    assert serve.result.value is None
    assert serve.result.missing_reason == serve.outcome.hold_reason == reason
    speed = _mean_speed_cell(cells, "won")
    assert (speed.record.value, speed.record.denominator) == (None, 0)
    assert speed.unknown_by_reason == {reason: 1}
    assert not speed.record.excluded_by_reason


def test_certain_service_let_excludes_an_attempt_with_unknown_stored_result() -> None:
    fixture = MatchFixture()
    fixture.tables["court_net_profiles"] = [{"id": 1, **SOFT_TENNIS_STANDARD.to_record()}]
    point = fixture.point(
        fixture.clip(), winner="B", score_source="projects_json",
        score_before_json={"games": [0, 0], "points": [0, 0]},
    )
    first = fixture.event(point, 4, "serve_overhead", -1)
    let = fixture.event(point, 7, "service_let", kind="net")
    replay = fixture.event(point, 20, "serve_overhead", -1)
    stored = fixture.attempt(point, first, 1, "unknown")
    played = fixture.attempt(point, replay, 1, "in", replay=1)
    for event, speed in ((first, 20.0), (replay, 30.0)):
        fixture.geometry(
            event, profile_id=1, contact_x_m=1.5, outgoing_speed_mps=speed,
            quality_json={"contact": {"position_source_kind": "observed"}, "contact_x_side": 1},
        )
    data, cells = fixture.aggregate()
    [let_serve, _] = observe_serves(fixture.tables, data)
    assert stored["result"] == "unknown" and let_serve.result.value == "let"
    assert let_serve.annotated_let_event_ids == (let["id"],)
    assert let_serve.side.value == "deuce" and let_serve.speed_kmh.value == 72.0
    speed_record = _mean_speed_cell(cells, "lost").record
    assert speed_record.excluded_by_reason == {"service_let": 1}
    assert speed_record.source_ids["denominator_serve_attempt_ids"] == [played["id"]]
    assert speed_record.value == 108.0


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
    assert (serve.number.value, serve.result.value, serve.result.missing_reason) == (
        number, result, metric_hold,
    )


def test_best_estimate_uses_sequence_score_and_only_probable_extra_serves() -> None:
    fixture = MatchFixture()
    fixture.tables["match_sequence_points"] = []

    def add_serve(status: str) -> None:
        point = fixture.point(
            fixture.clip(), score_status="auto", score_source=MATCH_SEQUENCE_SOURCE, winner="B",
            cause="net_error", cause_source=MATCH_SEQUENCE_SOURCE,
        )
        event = fixture.event(point, 8, "serve_overhead", -1, status=status)
        fixture.attempt(point, event, 1, "in")["source_kind"] = MATCH_SEQUENCE_SOURCE
        fixture.add("match_sequence_points", point_id=point["id"], facts={
            name: {"confirmed": value} for name, value in {
                "winner_side": 1, "server_side": -1, "server_player": None, "receiver_player": None,
                "winner_team": "B", "server_team": "A", "terminal_cause": "net_error",
                "score_before": {"games": [0, 0], "points": [0, 0]},
            }.items()
        })
        _, geometry = _example(speed=20.0 if status == "probable" else 30.0)
        fixture.geometry(event, **{**geometry, "id": event["id"], "ball_event_id": event["id"]})

    def generate(best: bool, team: str = "A", outcome: str = "lost", side: str = "deuce") -> Cell:
        policy = InputPolicy.for_mode(
            "annotated_sequence", oracle=False, sequence_identity="match_default", best_estimate=best,
        )
        data = statistics_input(fixture.tables, input_policy=policy)
        subject = Subject("team", team)
        bins = {"serve_side": side, "point_outcome": outcome}
        return evaluate_cell(
            METRIC_DEFINITIONS["serve.mean_speed"], subject,
            (serve_analysis_sample("serve.mean_speed", subject, serve, bins)
             for serve in observe_serves(fixture.tables, data)),
            {"bins": bins, "input_policy": policy.to_record()}, reference=True,
        )

    add_serve("certain")
    assert generate(False, outcome="won").unknown_by_reason == {"human_score_not_confirmed": 1}
    other = generate(True, team="B").record
    assert other.excluded_by_reason == {"other_service_team": 1}
    other_proof = other.filters["confirmation_evidence"]
    assert other_proof["estimated_input_count"] == 1
    assert other_proof["estimated_inputs"][0]["field"] == "facts/server_team/confirmed"
    won = generate(True, outcome="won").record
    assert won.excluded_by_reason == {"outside_serve_condition": 1}
    proof = won.filters["confirmation_evidence"]
    assert proof["estimated_input_count"] == 3
    assert {item["field"] for item in proof["estimated_inputs"]} == {
        "facts/winner_team/confirmed", "facts/server_team/confirmed", "facts/score_before/confirmed",
    }
    add_serve("probable")
    add_serve("uncertain")
    assert generate(False).unknown_by_reason == {"human_score_not_confirmed": 1, "serve_contact_uncertain": 2}
    cell = generate(True)
    assert cell.unknown_by_reason == {"serve_contact_uncertain": 1}
    assert (cell.record.value, cell.record.denominator) == (90, 2)
    evidence = cell.record.filters["confirmation_evidence"]
    assert evidence["winner_source"] == MATCH_SEQUENCE_SOURCE
    assert {item["rule"] for item in evidence["estimated_inputs"]} == {
        "use_match_sequence_score", "count_probable_serve",
    }
    ad = generate(True, side="ad").record
    assert ad.excluded_by_reason == {"outside_serve_condition": 2}
    assert any(item["field"] == "facts/score_before/confirmed"
               for item in ad.filters["confirmation_evidence"]["estimated_inputs"])


def test_serve_metrics_keep_attempts_and_feature_coverage_separate() -> None:
    serves = tuple(observe_serves(*_input(
        _example(id=1, result="fault", number=1, player="p1"),
        _example(id=2, speed=40.0, player="p2"),
        _example(id=3, result="let"),
        _example(id=4, speed=None),
        _example(id=5, contact_x=-1.4),
        _example(id=6, winner="A"),
        _example(id=7, server="B", winner="A"),
        _example(id=8, result="unknown"),
    )))
    subject = Subject("team", "A")
    condition = {"serve_side": "deuce", "point_outcome": "lost"}
    speed = evaluate_cell(
        METRIC_DEFINITIONS["serve.mean_speed"], subject,
        (serve_analysis_sample("serve.mean_speed", subject, serve, condition) for serve in serves),
        {"bins": condition}, reference=True,
    )
    assert speed.record.value == 126
    assert speed.record.estimate_kind == "reference"
    assert speed.record.filters["confirmation_evidence"]["measurement_sum"] == 252
    assert speed.record.source_ids["denominator_serve_attempt_ids"] == [101, 102]
    assert speed.record.source_ids["denominator_support_shot_geometry_ids"] == [201, 202]
    assert speed.unknown_by_reason == {
        "outgoing_speed_unavailable": 1, "score_contact_side_conflict": 1,
        "serve_result_unresolved": 1,
    }
    assert speed.record.excluded_by_reason == {
        "service_let": 1, "outside_serve_condition": 1, "other_service_team": 1,
    }
    p1 = Subject("player", "p1")
    individual = evaluate_cell(
        METRIC_DEFINITIONS["serve.mean_speed"], p1,
        (serve_analysis_sample("serve.mean_speed", p1, serve, condition) for serve in serves),
        {"bins": condition}, reference=True,
    )
    assert individual.record.source_ids["denominator_serve_attempt_ids"] == [101]
    assert individual.record.value == 108.0
    assert individual.record.practical_estimate is not None and individual.record.practical_estimate.value == 108.0
    assert individual.unknown_by_reason["server_player_unknown"] == 2
    bins = {**condition, "serve_type": "serve_underhand"}
    underhand = evaluate_cell(
        METRIC_DEFINITIONS["serve.type_share"], subject,
        (serve_analysis_sample("serve.type_share", subject, serve, bins) for serve in serves),
        {"bins": bins}, reference=True,
    ).record
    assert (underhand.value, underhand.numerator, underhand.denominator) == (0, 0, 3)
    with pytest.raises(ValueError, match="Invalid serve analysis conditions"):
        replace(underhand, filters={"bins": condition})


def test_serve_player_cells_keep_reviewed_server_conflicts_out_of_both_estimates() -> None:
    point, geometry = _example(player="p1")
    conflicted = replace(point, local=(replace(
        point.local[0], server_player_hold="reviewed_server_player_conflict",
    ),))
    [serve] = observe_serves(*_input((conflicted, geometry)))
    assert serve.player == Fact(None, "reviewed_server_player_conflict")
    assert serve.player_id is None
    assert serve.shot is not None and serve.shot.player == "p1"
    metric = "serve.course_share"
    bins = {"serve_side": "deuce", "point_outcome": "lost", "serve_course": "body"}
    subject = Subject("player", "p1")
    cell = evaluate_cell(
        METRIC_DEFINITIONS[metric], subject, [serve_analysis_sample(metric, subject, serve, bins)],
        {"bins": bins}, practical_samples=[serve_analysis_sample(metric, subject, serve, bins, practical=True)],
    )
    assert cell.record.denominator == 0
    assert cell.unknown_by_reason == {"reviewed_server_player_conflict": 1}
    practical = cell.record.practical_estimate
    assert practical is not None and (practical.value, practical.unknown_count) == (None, 1)
    team = serve_analysis_sample(metric, Subject("team", "A"), serve, bins)
    assert team.numerator_ids is not None


def test_serve_cells_exclude_a_known_other_player_before_holding_the_result() -> None:
    [serve] = observe_serves(*_input(_example(player="p2", result="unknown")))
    assert serve.result.value is None and serve.player_id == "p2"
    # This attempt has no usable landing for practical.v1 either.
    serve = replace(serve, practical_course=Fact(None, "practical_serve_landing_unresolved"))
    bins = {"serve_side": "deuce", "point_outcome": "lost", "serve_course": "body"}
    for practical in (False, True):
        other = serve_analysis_sample("serve.course_share", Subject("player", "p1"), serve, bins, practical=practical)
        assert other.excluded and other.reason == "other_player"
        own = serve_analysis_sample("serve.course_share", Subject("player", "p2"), serve, bins, practical=practical)
        fact = serve.practical_course if practical else serve.result
        assert not own.excluded and own.reason == fact.missing_reason


def test_recovered_serve_course_keeps_speed_from_original_contact_view() -> None:
    fixture, _ = _overlapping_serve((1, 1), ("in", "in"))
    _, second = fixture.tables["shot_geometry_features"]
    second.update(landing_missing_reason="point_truncated", outgoing_speed_mps=22.0)
    second["quality_json"].update(
        match_format="doubles", landing_region="service_box", hitter_court_side=-1,
        estimation_support={"tail": [[29, -2, 1.8, 0.5], [30, -2, 2.0, 0.4]], "fps": 30},
    )
    data = statistics_input(fixture.tables, input_policy=InputPolicy.for_mode("gt", best_estimate=True))
    [serve] = observe_serves(fixture.tables, data)
    assert serve.course.value == "body"
    assert serve.speed_kmh.value == 90.0
