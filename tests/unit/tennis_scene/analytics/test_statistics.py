"""Hand-counted point, contact and score cases for the analytics populations."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from src.tennis_scene.analytics.comparison import __main__ as comparison
from src.tennis_scene.analytics.facts.contracts import (
    Candidate,
    Chain,
    Decision,
    FactLedger,
    MissingPrediction,
    Scope,
    SourceKind,
)
from src.tennis_scene.analytics.facts.policy import (
    FactPolicy,
    PolicyDecision,
    group_key,
)
from src.tennis_scene.analytics.facts.reader import project_facts
from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import (
    ANNOTATED_SEQUENCE,
    METRIC_DEFINITIONS,
    MetricRecord,
)
from src.tennis_scene.analytics.point_outcome.auto_score import (
    AUTO_SCORE_VERSION,
    SCORE_EVIDENCE,
)
from src.tennis_scene.analytics.point_outcome.score_candidates import (
    ScoreCandidate,
    ScoreTransition,
)
from src.tennis_scene.analytics.point_outcome.sequence.selection import (
    first_minimum_path,
    most_likely_transitions,
)
from src.tennis_scene.analytics.shot_analysis import CONTACT_ZONE_VERSION
from src.tennis_scene.analytics.shot_outcomes import shot_analysis_outcome
from src.tennis_scene.analytics.statistics import aggregate_cells, aggregate_statistics
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_cells import Cell, evaluate_cell
from src.tennis_scene.analytics.statistics_inputs import (
    shot_analysis_coverage,
    statistics_input,
)
from src.tennis_scene.analytics.statistics_samples import Sample, Subject
from src.tennis_scene.analytics.statistics_sequence import (
    SequenceRatePopulation,
)
from src.tennis_scene.human_annotation.project import MatchSettings, count_to_dict
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import (
    ScoreCount,
    ScorePosition,
    Side,
    advance_point,
    server_at,
)
from tests.support.tennis_scene.analytics_statistics import (
    MatchFixture,
)


def _metric(
    cells: list[Cell],
    metric_id: str,
    subject_id: str,
    *,
    kind: str = "team",
    **filters: Any,
) -> MetricRecord:
    record: MetricRecord = next(
        cell.record
        for cell in cells
        if (cell.record.metric_id, cell.record.subject_type, cell.record.subject_id)
        == (metric_id, kind, subject_id)
        and {
            k: v
            for k, v in cell.record.filters.items()
            if k
            not in (
                "serve_number_evidence",
                "confirmation_evidence",
                "mode",
                "input_policy",
            )
        }
        == {"generation": "fixture", **filters}
    )
    return record


@pytest.mark.parametrize("entry", ["aggregate", "comparison"])
def test_strict_point_rate_consumes_the_ledger_winner(
    monkeypatch: pytest.MonkeyPatch, entry: str,
) -> None:
    fixture = MatchFixture()
    fixture.point(fixture.clip(), winner="A", score_source="projects_json")
    ledger = project_facts(fixture.tables, Scope(1, 1, 1))
    held = FactLedger(ledger.scope, tuple(
        replace(
            row, decision=Decision.HELD, value=None, hold_reason="fixture_hold",
            hold_origin_missing_reason="source_evidence_unavailable",
            prediction_missing_reason=MissingPrediction.NO_CANDIDATE, chain=Chain.ROOT,
        ) if row.kind == "point_winner" else row
        for row in ledger.records
    ))
    if entry == "comparison":
        policy = InputPolicy.for_mode("gt")
        monkeypatch.setattr(comparison, "statistics_ledger", lambda tables, policy: ledger)
        _, before = comparison._scope_statistics(fixture.tables, policy, "fixture")
        monkeypatch.setattr(comparison, "statistics_ledger", lambda tables, policy: held)
        _, after = comparison._scope_statistics(fixture.tables, policy, "fixture")
    else:
        _, before = aggregate_statistics(fixture.tables, generation="fixture", ledger=ledger)
        _, after = aggregate_statistics(fixture.tables, generation="fixture", ledger=held)
    assert _metric(before, "point.win_rate", "A").value == 1.0
    assert _metric(after, "point.win_rate", "A").value is None


@pytest.mark.parametrize(
    ("decision", "source"),
    [(PolicyDecision.REJECT, None), (PolicyDecision.ESTIMATE, "measured_estimate"),
     (PolicyDecision.RELAX, "policy_relax"), (None, "unverified_estimate")],
)
def test_practical_win_rate_uses_winner_policy_and_retains_rejected_points_in_bounds(
    decision: PolicyDecision | None, source: str | None,
) -> None:
    fixture = MatchFixture()
    fixture.point(fixture.clip(), winner="A", score_source="projects_json")
    fixture.point(fixture.clip(), winner="B", score_source="projects_json")
    ledger = project_facts(fixture.tables, Scope(1, 1, 1))
    original = next(row for row in ledger.records if row.kind == "point_winner" and row.value == "B")
    candidate = Candidate("B", replace(original.source, kind=SourceKind.MATCH_SEQUENCE))
    held = replace(original, decision=Decision.HELD, value=None, hold_reason="multiple_candidates",
                   hold_origin_missing_reason="source_evidence_unavailable",
                   candidates=(candidate,), prediction=candidate, chain=Chain.ROOT)
    ledger = replace(ledger, records=tuple(held if row == original else row for row in ledger.records))
    policy = FactPolicy("a" * 64, {}, {"ingest": None}, {group_key(held): decision})
    _, cells = aggregate_statistics(fixture.tables, generation="fixture", ledger=ledger, fact_policy=policy)
    rate = _metric(cells, "point.win_rate", "A")
    assert (rate.value, rate.denominator) == (1.0, 1)
    assert rate.practical_estimate is not None
    result = rate.practical_estimate
    if source is None:
        assert (result.value, result.lower_bound, result.upper_bound, result.unresolved_point_count) == (1.0, 0.5, 1.0, 1)
        assert result.by_source == {}
    else:
        assert (result.value, result.lower_bound, result.upper_bound, result.unresolved_point_count) == (0.5, 0.5, 0.5, 0)
        assert result.by_source == {source: 1}


@pytest.mark.parametrize(
    ("resolved", "value", "lower", "upper"),
    [
        ([Sample(1, (1,)), Sample(2, ())], 0.5, 0.25, 0.75),
        ([], None, 0.0, 1.0),
    ],
)
def test_practical_point_rate_bounds_count_unresolved_points(
    resolved: list[Sample], value: float | None, lower: float, upper: float,
) -> None:
    samples = [
        *resolved,
        Sample(3, reason="winner_unknown"),
        Sample(4, reason="outcome_dependent_confirmation", excluded=True),
        Sample(5, reason="other_point_role", excluded=True),
    ]
    cell = evaluate_cell(
        METRIC_DEFINITIONS["point.win_rate"], Subject("team", "A"),
        samples, {"generation": "fixture"},
    )
    practical = cell.record.practical_estimate
    assert practical is not None
    assert practical.value == value
    assert (practical.lower_bound, practical.upper_bound, practical.unresolved_point_count) == (
        lower, upper, 2,
    )


@pytest.mark.parametrize(
    (
        "name",
        "cause",
        "winner",
        "sequence",
        "attempts",
        "rally",
        "return_result",
        "ace",
    ),
    [
        (
            "ace",
            "unreturned",
            "A",
            ["serve_overhead", "bounce"],
            [(0, 1, "in")],
            (1, 1),
            False,
            True,
        ),
        (
            "return_net",
            "net_error",
            "A",
            ["serve_overhead", "bounce", "groundstroke_backhand", "net_fault"],
            [(0, 1, "in")],
            (2, 1),
            False,
            False,
        ),
        (
            "return_out",
            "out_wide",
            "A",
            [
                "serve_overhead",
                "net_fault",
                "serve_underhand",
                "bounce",
                "groundstroke_backhand",
                "bounce",
            ],
            [(0, 1, "fault"), (2, 2, "in")],
            (2, 1),
            False,
            False,
        ),
        (
            "df",
            "double_fault",
            "B",
            ["serve_overhead", "net_fault", "serve_underhand", "net_fault"],
            [(0, 1, "fault"), (2, 2, "fault")],
            (0, 0),
            None,
            False,
        ),
        (
            "repeated_let",
            "unreturned",
            "A",
            [
                "serve_overhead",
                "service_let",
                "bounce",
                "serve_underhand",
                "service_let",
                "bounce",
                "serve_underhand",
                "bounce",
            ],
            [(0, 1, "let"), (3, 1, "let"), (6, 1, "in")],
            (1, 1),
            False,
            True,
        ),
        (
            "net_in_and_volley",
            "net_error",
            "B",
            [
                "serve_overhead",
                "bounce",
                "groundstroke_backhand",
                "net_in",
                "volley_center",
                "net_fault",
            ],
            [(0, 1, "in")],
            (3, 2),
            True,
            False,
        ),
    ],
)
def test_manual_boundary_outcomes(
    name: str,
    cause: str,
    winner: Side,
    sequence: list[str],
    attempts: list[tuple[int, int, str]],
    rally: tuple[int, int],
    return_result: bool | None,
    ace: bool,
) -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    fixture.mappings(clip)
    point = fixture.point(clip, cause=cause, winner=winner)
    events = []
    for position, subtype in enumerate(sequence):
        kind = {
            "bounce": "bounce",
            "net_in": "net",
            "net_fault": "net",
            "service_let": "net",
        }.get(subtype, "shot")
        side = 1 if subtype == "groundstroke_backhand" else -1
        replay_bounce = name == "repeated_let" and position in (2, 5)
        event = fixture.event(
            point,
            8 + 10 * position,
            subtype,
            side,
            kind=kind,
            point_id=None if replay_bounce else point["id"],
            in_point=not replay_bounce,
        )
        events.append(event)
        if kind == "shot":
            fixture.attribute_to(event, "B" if side == 1 else "A")
            fixture.geometry(event, landing_missing_reason="net_stopped")
    for replay, (pos, number, result) in enumerate(attempts):
        fixture.attempt(
            point,
            events[pos],
            number,
            result,
            replay=replay if name == "repeated_let" else 0,
            fault="net" if result == "fault" else None,
            designated="B2",
        )

    data, cells = fixture.aggregate()
    facts = data.local_points[point["id"]]
    assert facts.ace == ace
    assert facts.return_in_play is return_result
    assert len(facts.rally_contact_ids or ()) == rally[0]
    assert len(facts.rally_completed_ids or ()) == rally[1]
    assert (
        _metric(cells, "rally.contact_count", "1", kind="point").numerator == rally[0]
    )
    assert (
        _metric(cells, "rally.completed_shot_count", "1", kind="point").denominator == 1
    )
    assert (
        _metric(cells, "rally.completed_shot_count", "1", kind="point").numerator
        == rally[1]
    )
    first = _metric(cells, "serve.first_in_rate", "A")
    assert (first.numerator, first.denominator) == (
        int(name not in ("df", "return_out")),
        1,
    )
    receiver = _metric(cells, "return.in_play_rate", "B2", kind="player")
    if name == "net_in_and_volley":
        assert receiver.value is None
        assert receiver.excluded_by_reason["outcome_dependent_confirmation"] == 1
    else:
        assert (receiver.numerator, receiver.denominator) == (
            0,
            int(return_result is not None),
        )
    assert _metric(cells, "return.in_play_rate", "B1", kind="player").denominator == 0
    shots = {shot.id: shot.immediate for shot in facts.shots}
    errors = [shot_id for shot_id, result in shots.items() if result == cause]
    if name in ("return_net", "return_out", "net_in_and_volley"):
        assert errors == [events[-2]["id"]] == [facts.terminal_shot_id]
    if name in ("df", "return_out"):
        second = _metric(cells, "serve.second_point_win_rate", "A")
        assert (second.numerator, second.denominator) == (int(name == "return_out"), 1)
    if name == "df":
        assert facts.terminal_serve_attempt_id == 2
        assert shots == {events[0]["id"]: "fault", events[2]["id"]: "fault"}
        assert (
            _metric(
                cells, "point.terminal_cause_count", "A", terminal_cause="double_fault"
            ).numerator
            == 1
        )
        assert (
            _metric(
                cells, "point.terminal_cause_count", "A", terminal_cause="net_error"
            ).numerator
            == 0
        )
        assert _metric(cells, "return.point_win_rate", "B").value == 1
    if name == "repeated_let":
        assert [shot.id for shot in facts.shots if shot.excluded == "service_let"] == [
            events[0]["id"],
            events[3]["id"],
        ]
        assert _metric(cells, "shot.count", "A").numerator == 1
    if name == "ace":
        for metric_id in (
            "serve.point_win_rate",
            "serve.ace_count",
            "serve.ace_rate",
            "serve.first_point_win_rate",
            "shot.unreturned_point_count",
            "point.played_count",
        ):
            cell = _metric(cells, metric_id, "A")
            assert (cell.numerator, cell.denominator) == (1, 1)
        share = _metric(cells, "shot.type_share", "A", shot_subtype="serve_overhead")
        assert (share.numerator, share.denominator) == (1, 1)
    if name == "net_in_and_volley":
        assert shots[events[2]["id"]] == "legal"
        assert facts.unreturned_shot_id == events[2]["id"]


def test_scoped_s3_attribution_is_consumed_for_parts_of_a_point() -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    fixture.mappings(clip)
    point = fixture.point(clip, cause="unreturned")
    serve = fixture.event(point, 5, "serve_overhead", -1)
    # The old inference path would select A1 from these S2 and pair rows.
    fixture.add(
        "shot_hitter_estimates",
        ball_event_id=serve["id"],
        rule_version=DEFAULT_THRESHOLDS.rule_version,
        local_player_id=11,
        resolution_status="resolved",
    )
    fixture.attempt(point, serve, 1, "in")
    fixture.attribution(
        serve,
        scoring_team="A",
        pair_key="pair-A",
        global_player_id="A2",
        hitter_estimate_id=1,
        player_identity_map_id=2,
        team_pair_assignment_id=1,
    )
    _, cells = fixture.aggregate()
    assert _metric(cells, "serve.point_win_rate", "A2", kind="player").value == 1
    assert _metric(cells, "serve.point_win_rate", "A1", kind="player").denominator == 0


@pytest.mark.parametrize(
    ("subject_type", "subject_id", "export_values", "reason"),
    [
        (
            "player",
            "A1",
            {
                "identity_missing_reason": "identity_interval_missing_or_ambiguous",
                "pair_missing_reason": "global_identity_unresolved",
                "scoring_team_missing_reason": "court_pair_unresolved",
            },
            "identity_interval_missing_or_ambiguous",
        ),
        (
            "pair",
            "pair-A",
            {
                "global_player_id": "A1",
                "player_identity_map_id": 1,
                "pair_missing_reason": "court_pair_interval_missing_or_ambiguous",
                "scoring_team_missing_reason": "court_pair_unresolved",
            },
            "court_pair_interval_missing_or_ambiguous",
        ),
        (
            "team",
            "A",
            {
                "global_player_id": "A1",
                "player_identity_map_id": 1,
                "pair_key": "pair-A",
                "team_pair_assignment_id": 1,
                "scoring_team_missing_reason": "no_confirmed_scoring_anchor",
            },
            "no_confirmed_scoring_anchor",
        ),
        (
            "player",
            "A1",
            {
                "hitter_estimate_id": 1,
                "identity_missing_reason": "hitter_scene_lineage_mismatch",
                "pair_missing_reason": "global_identity_unresolved",
                "scoring_team_missing_reason": "court_pair_unresolved",
            },
            "hitter_scene_lineage_mismatch",
        ),
        ("team", "A", None, "s3_shot_attribution_missing"),
    ],
)
def test_s3_shot_holds_remain_unknown_despite_confirmed_server(
    subject_type: str,
    subject_id: str,
    export_values: dict[str, Any] | None,
    reason: str,
) -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    fixture.mappings(clip)
    point = fixture.point(clip, cause="unreturned")
    serve = fixture.event(point, 10, "serve_underhand", -1)
    fixture.attempt(point, serve, 1, "in")
    if export_values is not None:
        fixture.attribution(serve, **export_values)

    data, cells = fixture.aggregate()
    candidate = next(
        cell
        for cell in cells
        if cell.record.metric_id == "shot.count"
        and (cell.record.subject_type, cell.record.subject_id)
        == (subject_type, subject_id)
    )
    assert candidate.unknown_by_reason == {reason: 1}
    assert candidate.record.denominator == 0
    assert candidate.record.status == "unavailable"
    assert _metric(cells, "serve.point_win_rate", "A").value == 1
    assert data.contacts[0].views[0].attribution.team is None


@pytest.mark.parametrize("table", ["player_identity_maps", "team_pair_assignments"])
def test_s3_persisted_rows_require_the_scoped_attribution_export(table: str) -> None:
    fixture = MatchFixture()
    fixture.mappings(fixture.clip())
    for other in {"player_identity_maps", "team_pair_assignments"} - {table}:
        fixture.tables[other] = []
    del fixture.tables["shot_attributions"]
    with pytest.raises(ValueError, match="require S3 shot_attributions"):
        fixture.aggregate()


def test_contact_conditions_and_score_deduplicate_at_different_units() -> None:
    fixture = MatchFixture()
    for start, a_side, key in (
        (10.0, -1, "duplicated"),
        (10.0, -1, "duplicated"),
        (22.0, 1, "later"),
    ):
        clip = fixture.clip(start=start)
        fixture.mappings(clip, a_side=a_side)
        point = fixture.point(clip, key=key, cause="net_error", winner="B")
        serve = fixture.event(point, 4, "serve_overhead", a_side)
        fixture.attribute_to(serve, "A")
        fixture.attempt(point, serve, 1, "in", designated="B1")
        for index in range(6):
            side = -a_side if index % 2 == 0 else a_side
            shot = fixture.event(point, 14 + index * 10, "groundstroke_backhand", side)
            fixture.attribute_to(shot, "A" if side == a_side else "B")
            if key == "duplicated" and side == a_side:
                fixture.geometry(
                    shot,
                    landing_missing_reason="net_stopped"
                    if index == 5
                    else "intercepted_before_bounce",
                )
        fixture.event(point, 74, "net_fault", kind="net")
    data, cells = fixture.aggregate()

    assert set(METRIC_DEFINITIONS) - {"position.zone_share"} == {cell.record.metric_id for cell in cells}
    assert len(data.points) == 2 and len(data.contacts) == 14
    assert data.points[0].id == 1
    a_id = {"kind": "pair"}
    total = _metric(cells, "point.win_rate", "pair-A", **a_id)
    assert (total.numerator, total.denominator) == (0, 2)
    assert total.source_ids["denominator_point_ids"] == [1, 3]
    bins = {"contact_height": "1.0-1.5m"}
    conditional = _metric(cells, "conditional.point_win_rate", "A", bins=bins)
    assert (conditional.numerator, conditional.denominator) == (0, 1)
    assert conditional.source_ids["denominator_support_ball_event_ids"] == [3, 5, 7]
    errors = _metric(
        cells, "conditional.shot_error_rate", "A", bins=bins, shot_role="non_serve"
    )
    assert (errors.numerator, errors.denominator, errors.unknown_count) == (1, 1, 3)
    assert errors.excluded_by_reason["outcome_dependent_confirmation"] == 2
    assert errors.source_ids["numerator_ball_event_ids"] == [7]
    player = _metric(cells, "shot.terminal_error_rate", "A1", kind="player")
    assert (player.numerator, player.denominator) == (2, 2)
    coverage = _metric(
        cells, "conditional.landing_out_rate", "A", bins={"landing_lane": "left"}
    )
    assert coverage.value is None and coverage.status == "unavailable"
    assert coverage.excluded_by_reason["intercepted_before_bounce"] == 2
    assert coverage.excluded_by_reason["net_stopped"] == 1


def test_geometry_conflict_and_observed_only_landing_population() -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    fixture.mappings(clip)
    point = fixture.point(clip, cause="out_long", assessment="forced", winner="A")
    serve = fixture.event(point, 9, "serve_overhead", -1)
    fixture.attempt(point, serve, 1, "in")
    target = fixture.event(point, 22, "volley_forehand", 1)
    fixture.attribute_to(serve, "A")
    fixture.attribute_to(target, "B")
    fixture.event(point, 35, "bounce", kind="bounce")
    bins = {
        "contact_height": "1.0-1.5m",
        "landing_lane": "right",
        "landing_depth": "0-2m",
    }
    fixture.geometry(
        serve, bins_json={**bins, "landing_course": "crosscourt"},
        landing_source_kind="estimated", landing_missing_reason=None, landing_result="in",
        quality_json={"landing_region": "service_box"},
    )
    fixture.geometry(
        target, bins_json={**bins, "landing_course": "down_the_line"},
        landing_source_kind="observed", landing_missing_reason=None, landing_result="in",
        quality_json={"landing_region": "opponent_half"},
    )
    data, cells = fixture.aggregate(practical=True)
    assert data.local_points[1].diagnostics == (
        {
            "reason": "geometry_outcome_conflict",
            "ball_event_id": target["id"],
            "shot_geometry_id": 2,
            "linked_outcome": "out_long",
            "geometry_call": "in",
        },
    )
    assert data.local_points[1].cause == "out_long"
    rate = _metric(
        cells, "conditional.landing_out_rate", "B", bins={"landing_depth": "0-2m"}
    )
    assert (rate.value, rate.denominator) == (1, 1)
    assert rate.excluded_by_reason == {"estimated_landing": 1}
    for metric, expected in (
        ("conditional.landing_out_rate", 0.0),
        ("conditional.landing_geometry_out_rate", 0.0),
        ("conditional.landing_point_win_rate", 1.0),
    ):
        for condition in ({"landing_depth": "0-2m"}, {"landing_course": "crosscourt"}):
            estimated = _metric(cells, metric, "A", bins=condition)
            assert estimated.denominator == 0
            practical = estimated.practical_estimate
            assert practical is not None
            assert (practical.value, practical.numerator, practical.denominator) == (expected, int(expected), 1)
            assert practical.by_source == {"estimated_landing": 1, "unverified_estimate": 1}
    assert (
        _metric(
            cells,
            "conditional.landing_point_win_rate",
            "B",
            bins={"landing_lane": "right"},
        ).value
        == 0
    )
    assert _metric(cells, "point.forced_error_count", "B").value == 1
    assert _metric(cells, "point.unforced_error_count", "B").value == 0


def _return_contact(
    fixture: MatchFixture, point: Row, *, serve_team: Side = "B", receiver: int = 1,
) -> tuple[Row, Row]:
    side = 1 if serve_team == "B" else -1
    serve = fixture.event(point, 8, "serve_overhead", side)
    fixture.attribute_to(serve, serve_team)
    attempt = fixture.attempt(point, serve, 1, "in")
    returned = fixture.event(point, 25, "groundstroke_forehand", -side)
    team = "A" if serve_team == "B" else "B"
    fixture.attribution(returned, scoring_team=team, pair_key=f"pair-{team}", global_player_id=f"{team}{receiver}")
    return returned, attempt


def test_landing_rate_requires_adjudication_independent_of_receiver_contact() -> None:
    fixture = MatchFixture()
    continued_ids = []
    for _ in range(2):
        point = fixture.point(fixture.clip(), server="B", winner="B")
        returned, _ = _return_contact(fixture, point)
        next_shot = fixture.event(point, 65, "volley_forehand", 1)
        fixture.attribute_to(next_shot, "B")
        fixture.geometry(
            returned,
            bins_json={"landing_lane": "left"},
            landing_source_kind="observed",
            landing_result="in",
            landing_missing_reason=None,
        )
        continued_ids.append(returned["id"])
    point = fixture.point(fixture.clip(), server="B", winner="B")
    unreviewed, _ = _return_contact(fixture, point)
    fixture.geometry(
        unreviewed,
        bins_json={"landing_lane": "left"},
        landing_source_kind="observed",
        landing_result="in",
        landing_missing_reason=None,
    )

    metric = "conditional.landing_out_rate"
    bins = {"landing_lane": "left"}
    _, cells = fixture.aggregate()
    rate = _metric(cells, metric, "A", bins=bins)
    assert (rate.value, rate.denominator, rate.unknown_count, rate.status) == (
        None,
        0,
        1,
        "unavailable",
    )
    assert (rate.estimate_kind, rate.lower_bound, rate.upper_bound) == ("bounds", 0, 1)
    assert rate.excluded_by_reason["outcome_dependent_confirmation"] == 2
    assert rate.source_ids["excluded_ball_event_ids"] == continued_ids
    coverage = rate.filters["confirmation_evidence"]
    assert coverage["by_route"]["continued_play"]["excluded_by_reason"] == {
        "outcome_dependent_confirmation": 2
    }

    point.update(terminal_cause="out_long", terminal_cause_source="manual_confirmed")
    _, cells = fixture.aggregate()
    rate = _metric(cells, metric, "A", bins=bins)
    assert (rate.numerator, rate.denominator, rate.value) == (1, 1, None)
    assert rate.estimate_kind == "bounds"
    assert rate.lower_bound == pytest.approx(1 / 3)
    assert rate.upper_bound == 1.0
    assert rate.source_ids["denominator_ball_event_ids"] == [unreviewed["id"]]


def test_nonserve_error_rates_exclude_continuation_and_annotation_only_net() -> None:
    fixture = MatchFixture()
    continued = fixture.point(fixture.clip(), server="B", winner="B")
    legal, _ = _return_contact(fixture, continued)
    following = fixture.event(continued, 65, "volley_forehand", 1)
    fixture.attribute_to(following, "B")
    point = fixture.point(
        fixture.clip(),
        server="B",
        winner="B",
        cause="net_error",
        cause_source="derived_annotation_score",
    )
    net, _ = _return_contact(fixture, point)
    stop = fixture.event(point, 45, "net_fault", kind="net")
    for event in (legal, net):
        fixture.geometry(event)
    data, cells = fixture.aggregate()
    cases: tuple[tuple[str, dict[str, Any]], ...] = (
        ("shot.terminal_error_rate", {}),
        ("shot.miss_rate", {"bins": {"stroke": "forehand"}}),
        (
            "conditional.shot_error_rate",
            {"bins": {"contact_height": "1.0-1.5m"}, "shot_role": "return"},
        ),
    )
    for metric, filters in cases:
        rate = _metric(cells, metric, "A", **filters)
        assert (rate.value, rate.denominator, rate.unknown_count) == (None, 0, 0)
        assert rate.excluded_by_reason["outcome_dependent_confirmation"] == 2
        assert rate.source_ids["excluded_ball_event_ids"] == [legal["id"], net["id"]]
        assert stop["id"] in rate.source_ids["excluded_support_ball_event_ids"]
    net_outcome = shot_analysis_outcome(next(shot for shot in data.contacts if shot.id == net["id"]))
    assert net_outcome.to_record() == {
        "result": "net_error", "kind": "reference", "source": "annotated_net_stop",
        "hold_reason": "outcome_dependent_confirmation",
    }


def test_shot_analysis_means_and_miss_types_share_the_requested_condition() -> None:
    fixture = MatchFixture()
    contacts = []
    for subtype, contact_zone, speed_mps, height_m, cause in (
        ("groundstroke_forehand", "baseline", 12.5, 0.8, "out_wide"),
        ("groundstroke_forehand", "baseline", 20.0, 1.4, "unreturned"),
        ("groundstroke_forehand", "midcourt", 10.0, 1.1, "out_long"),
        ("volley_center", "baseline", 10.0, 2.0, "out_long"),
        (None, "baseline", 30.0, None, "out_long"),
        ("groundstroke_forehand", None, None, 1.2, "out_long"),
    ):
        clip = fixture.clip()
        fixture.mappings(clip)
        point = fixture.point(
            clip, server="B",
            winner="A" if cause == "unreturned" else "B", cause=cause,
        )
        returned, _ = _return_contact(fixture, point, receiver=2 if cause == "unreturned" else 1)
        returned["subtype"] = subtype
        fixture.event(point, 45, "bounce", kind="bounce")
        fixture.geometry(
            returned,
            outgoing_speed_mps=speed_mps,
            contact_height_m=height_m,
            landing_source_kind="observed",
            landing_missing_reason=None,
            landing_result="in" if cause == "unreturned" else cause,
            quality_json={
                "landing_region": "opponent_half",
                "speed_source_kind": {"outgoing": "estimated" if speed_mps == 20.0 else "observed"},
                "contact": {"position_source_kind": "observed"},
                "contact_zone": {
                    "version": CONTACT_ZONE_VERSION, "zone": contact_zone,
                    "missing_reason": "contact_zone_boundary_spanned" if contact_zone is None else None,
                },
            },
        )
        contacts.append(returned["id"])

    data, cells = fixture.aggregate()
    reviewed = shot_analysis_outcome(next(shot for shot in data.contacts if shot.id == contacts[0]))
    assert reviewed.to_record() == {
        "result": "out_wide", "kind": "confirmed", "source": "reviewed_terminal_cause",
        "hold_reason": None,
    }
    combined = {"stroke": "forehand", "zone": "baseline"}
    speed = _metric(cells, "shot.mean_speed", "A", bins=combined)
    assert (speed.numerator, speed.denominator, speed.estimate_kind, speed.bin_version) == (
        2, 2, "reference", CONTACT_ZONE_VERSION,
    )
    assert speed.value == pytest.approx(58.5)
    assert speed.source_ids["denominator_ball_event_ids"] == contacts[:2]
    for player, expected, event_id in (("A1", 45.0, contacts[0]), ("A2", 72.0, contacts[1])):
        individual = _metric(cells, "shot.mean_speed", player, kind="player", bins=combined)
        assert individual.value == expected
        assert individual.practical_estimate is not None and individual.practical_estimate.value == expected
        assert individual.source_ids["denominator_ball_event_ids"] == [event_id]
    with pytest.raises(ValueError, match="disagrees"):
        replace(speed, value=117.0)
    height = _metric(cells, "shot.mean_contact_height", "A", bins=combined)
    assert height.value == pytest.approx(1.1)
    assert height.unknown_count == 1
    outcomes = {
        "shot.miss_rate": 0.5,
        "shot.net_error_rate": 0.0,
        "shot.out_long_rate": 0.0,
        "shot.out_wide_rate": 0.5,
        "shot.out_both_rate": 0.0,
    }
    for metric_id, expected in outcomes.items():
        rate = _metric(cells, metric_id, "A", bins=combined)
        assert (rate.value, rate.denominator) == (expected, 2)
        assert rate.source_ids["denominator_ball_event_ids"] == contacts[:2]
        assert rate.excluded_by_reason["shot_subtype_unknown"] == 1
        assert rate.excluded_by_reason["volley_center"] == 1
        assert _metric(cells, metric_id, "A1", kind="player", bins=combined).value == (2 * expected)
        assert _metric(cells, metric_id, "A2", kind="player", bins=combined).value == 0
    zone = _metric(cells, "shot.mean_speed", "A", bins={"zone": "baseline"})
    assert zone.value == pytest.approx(65.25)
    assert zone.source_ids["denominator_ball_event_ids"] == [contacts[index] for index in (0, 1, 3, 4)]
    coverage = shot_analysis_coverage(data.contacts)
    assert (coverage["unknown_stroke"], coverage["volley_center"]) == (1, 1)
    assert coverage["zone_missing_by_reason"] == {"contact_zone_boundary_spanned": 1}


def test_terminal_cause_counts_exclude_annotation_only_net() -> None:
    fixture = MatchFixture()
    net = fixture.point(
        fixture.clip(), winner="B", cause="net_error", cause_source="derived_annotation_score"
    )
    out_clip = fixture.clip()
    fixture.mappings(out_clip)
    out = fixture.point(out_clip, winner="B", assessment="unforced")
    for point in (net, out):
        shot = fixture.event(point, 37, "groundstroke_forehand", -1)
        fixture.attribute_to(shot, "A")
    fixture.event(net, 47, "net_fault", kind="net")
    fixture.event(out, 51, "bounce", kind="bounce")
    metric = "point.terminal_cause_count"
    _, cells = fixture.aggregate()
    rate = _metric(cells, metric, "A", terminal_cause="net_error")
    assert (rate.value, rate.denominator, rate.unknown_count) == (None, 0, 1)
    assert rate.source_ids["excluded_point_ids"] == [net["id"]]
    assert rate.excluded_by_reason["outcome_dependent_confirmation"] == 1
    df = _metric(cells, "serve.double_fault_rate", "A")
    assert df.value is None
    assert (
        df.filters["confirmation_evidence"]["excluded_units"][str(net["id"])]["route"]
        == "annotated_net_stop"
    )

    out.update(terminal_cause="out_long", terminal_cause_source="manual_confirmed")
    _, cells = fixture.aggregate()
    rate = _metric(cells, metric, "A", terminal_cause="net_error")
    assert (rate.numerator, rate.denominator, rate.value) == (0, 1, 0.0)
    assert rate.source_ids["denominator_point_ids"] == [out["id"]]
    attributable = _metric(cells, metric, "A1", kind="player", terminal_cause="out_long")
    assert attributable.value == 1 and attributable.practical_estimate is not None
    assert attributable.practical_estimate.value == 1
    assert attributable.source_ids["numerator_point_ids"] == [out["id"]]
    assert _metric(cells, metric, "A2", kind="player", terminal_cause="out_long").value is None
    assert _metric(cells, "point.unforced_error_count", "A1", kind="player").value == 1
    df = _metric(cells, "serve.double_fault_rate", "A")
    assert (df.numerator, df.denominator) == (0, 1)


def test_service_rates_distinguish_return_established_serve_from_reviewed_result() -> (
    None
):
    fixture = MatchFixture()
    for source in ("derived_annotation_score", "manual_confirmed"):
        point = fixture.point(
            fixture.clip(),
            cause="out_long",
            winner="A",
        )
        _, attempt = _return_contact(fixture, point, serve_team="A")
        attempt["source_kind"] = source
        if source == "derived_annotation_score":
            attempt["evidence_json"].update(
                number_reason="confirmed_start_and_transitions",
                result_reason="certain_in_point_return",
            )
    point = fixture.point(fixture.clip(), cause="unreturned")
    ace = fixture.event(point, 8, "serve_overhead", -1)
    fixture.attribute_to(ace, "A")
    fixture.attempt(point, ace, 1, "in")
    _, cells = fixture.aggregate()
    for metric, actor, expected in (
        ("serve.first_in_rate", "A", (2, 2)),
        ("serve.ace_rate", "A", (1, 2)),
        ("return.in_play_rate", "B", (0, 2)),
    ):
        record = _metric(cells, metric, actor)
        assert (record.numerator, record.denominator) == expected
        assert record.excluded_by_reason["outcome_dependent_confirmation"] == 1


def test_first_serve_denominator_requires_numbering_independent_of_its_result() -> None:
    fixture = MatchFixture()
    for winner in ("A", "B"):
        point = fixture.point(fixture.clip(), winner=winner, start_frame=None)
        serve = fixture.event(point, 8, "serve_overhead", -1)
        fixture.attempt(point, serve, 1, "in").update(
            serve_number=None,
            source_kind="derived_annotation_score",
            evidence_json={"number_reason": "initial_or_transition_unconfirmed"},
        )
    point = fixture.point(fixture.clip(), start_frame=None)
    fault = fixture.event(point, 8, "serve_overhead", -1)
    second = fixture.event(point, 28, "serve_overhead", -1)
    for event, number, result in ((fault, 1, "fault"), (second, 2, "in")):
        fixture.attribute_to(event, "A")
        fixture.geometry(event)
        fixture.attempt(point, event, number, result).update(
            source_kind="derived_annotation_score",
            evidence_json={"number_reason": "observed_fault_transition"},
        )
    _, cells = fixture.aggregate()
    first = _metric(cells, "serve.first_in_rate", "A")
    assert (first.value, first.denominator, first.unknown_count) == (None, 0, 2)
    assert first.excluded_by_reason == {"serve_number_depends_on_own_result": 1}
    assert first.filters["confirmation_evidence"]["by_numbering_basis"][
        "observed_fault_transition"
    ] == {
        "candidates": 1,
        "adopted": 0,
        "excluded_by_reason": {"serve_number_depends_on_own_result": 1},
        "unknown_by_reason": {},
    }
    rate = _metric(cells, "serve.second_point_win_rate", "A")
    assert (rate.numerator, rate.denominator) == (1, 1)
    shot_rate = _metric(
        cells,
        "conditional.shot_error_rate",
        "A",
        shot_role="serve",
        bins={"contact_height": "1.0-1.5m"},
    )
    assert (shot_rate.value, shot_rate.denominator) == (None, 0)
    assert shot_rate.excluded_by_reason["outcome_dependent_confirmation"] == 1

    point = fixture.point(fixture.clip())
    serve = fixture.event(point, 8, "serve_overhead", -1)
    fixture.attempt(point, serve, 1, "in")
    _, cells = fixture.aggregate()
    first = _metric(cells, "serve.first_in_rate", "A")
    assert (first.numerator, first.denominator, first.status) == (1, 1, "partial")
    assert (
        first.filters["confirmation_evidence"]["by_numbering_basis"][
            "manual_confirmed"
        ]["adopted"]
        == 1
    )


@pytest.mark.parametrize("attempt_view", [0, 1], ids=["cut_clip", "full_clip"])
def test_return_and_rally_use_all_persisted_serve_observations(
    attempt_view: int,
) -> None:
    fixture = MatchFixture()
    points = [
        fixture.point(
            fixture.clip(start=10.0),
            key="same",
            completeness="truncated_end",
            end_frame=None,
        ),
        fixture.point(
            fixture.clip(start=10.0), key="same", cause="net_error", end_frame=36
        ),
    ]
    serves = [fixture.event(point, 5, "serve_overhead", -1) for point in points]
    returned = fixture.event(points[1], 26, "groundstroke_forehand", 1)
    fixture.event(points[1], 33, "net_fault", kind="net")
    for serve in serves:
        fixture.attribute_to(serve, "A")
    fixture.attribute_to(returned, "B")
    attempt = fixture.attempt(points[attempt_view], serves[attempt_view], 1, "in")
    attempt["evidence_json"]["overlapping_observations"] = [
        {
            "clip_id": point["clip_id"],
            "point_id": point["id"],
            "ball_event_id": serve["id"],
            "result": "in",
        }
        for point, serve in zip(points, serves, strict=True)
    ]
    data, cells = fixture.aggregate()
    rate = _metric(cells, "return.in_play_rate", "B")
    assert (rate.numerator, rate.denominator) == (0, 1)
    assert rate.source_ids["denominator_serve_attempt_ids"] == [attempt["id"]]
    assert data.points[0].serve_attempt_ids == (attempt["id"],)
    assert data.points[0].rally_contact_ids == (serves[0]["id"], returned["id"])
    assert data.points[0].rally_completed_ids == (serves[0]["id"],)


def test_context_held_serve_is_an_unknown_contact() -> None:
    fixture = MatchFixture()
    point = fixture.point(fixture.clip())
    first = fixture.event(point, 5, "serve_overhead", -1)
    second = fixture.event(point, 30, "serve_overhead", -1)
    for serve in (first, second):
        fixture.attribute_to(serve, "A")
    attempt = fixture.attempt(point, second, 2, "unknown")
    attempt.update(serve_number=None, source_kind="derived_annotation_score")
    attempt["evidence_json"]["point_context_reason"] = "serve_after_live_play"
    _, cells = fixture.aggregate()
    record = _metric(cells, "shot.count", "A")
    assert (record.numerator, record.denominator, record.unknown_count) == (1, 1, 1)
    assert record.source_ids["denominator_ball_event_ids"] == [first["id"]]
    cell = next(cell for cell in cells if cell.record is record)
    assert cell.unknown_by_reason == {"serve_after_live_play": 1}


@pytest.mark.parametrize("manual_cause", ["unknown", "other"])
def test_reviewed_double_fault_supplies_one_terminal_cause(manual_cause: str) -> None:
    fixture = MatchFixture()
    point = fixture.point(fixture.clip(), winner="B", cause=manual_cause)
    for number, frame in ((1, 7), (2, 28)):
        fault = fixture.event(point, frame, "serve_overhead", -1)
        fixture.attempt(point, fault, number, "fault", fault="net_fault")
        fixture.event(point, frame + 4, "net_fault", kind="net")
    data, cells = fixture.aggregate()
    cause = _metric(
        cells, "point.terminal_cause_count", "A", terminal_cause="double_fault"
    )
    double_fault = _metric(cells, "serve.double_fault_count", "A")
    if manual_cause == "unknown":
        assert data.points[0].local[0].cause == "double_fault"
        assert (cause.value, cause.denominator) == (None, 0)
        assert (double_fault.numerator, double_fault.denominator) == (1, 1)
        df_rate = _metric(cells, "serve.double_fault_rate", "A")
        assert (df_rate.numerator, df_rate.denominator) == (1, 1)
        assert cause.source_ids["excluded_support_serve_attempt_ids"] == [1, 2]
        assert cause.source_ids["excluded_point_ids"] == [point["id"]]
        assert (
            cause.filters["confirmation_evidence"]["excluded_units"][str(point["id"])][
                "route"
            ]
            == "reviewed_double_fault_from_attempts"
        )
    else:
        assert (cause.numerator, cause.denominator) == (0, 1)
        assert data.points[0].local[0].cause == "other"
        assert (
            data.points[0].local[0].diagnostics[-1]["reason"]
            == "manual_terminal_cause_conflicts_with_double_fault"
        )


@pytest.mark.parametrize(
    "metric_id,bins",
    [
        ("conditional.point_win_rate", {"contact_height": "1.0-1.5m"}),
        ("conditional.landing_point_win_rate", {"landing_lane": "right"}),
    ],
)
def test_conditional_points_keep_unobservable_points(
    metric_id: str, bins: dict[str, str]
) -> None:
    fixture = MatchFixture()
    covered = fixture.point(fixture.clip())
    shot = fixture.event(covered, 18, "volley_forehand", -1)
    fixture.attribute_to(shot, "A")
    fixture.geometry(shot, bins_json=bins, landing_source_kind="observed")
    fixture.point(fixture.clip(gaps=((0, 105),)), winner="B")
    outside = fixture.point(fixture.clip(), winner="B")
    other = fixture.event(outside, 18, "volley_forehand", -1)
    fixture.attribute_to(other, "A")
    fixture.geometry(
        other,
        bins_json={"contact_height": "0.5-1.0m", "landing_lane": "left"},
        landing_source_kind="observed",
    )
    landing = metric_id == "conditional.landing_point_win_rate"
    if landing:
        for reason in ("net_stopped", "tracking_gap"):
            point = fixture.point(fixture.clip(), winner="B")
            attempt = fixture.event(point, 18, "volley_forehand", -1)
            fixture.attribute_to(attempt, "A")
            fixture.geometry(attempt, bins_json={}, landing_missing_reason=reason)
    _, cells = fixture.aggregate()
    cell = next(
        cell
        for cell in cells
        if cell.record is _metric(cells, metric_id, "A", bins=bins)
    )
    record = cell.record
    assert (
        record.numerator,
        record.denominator,
        record.unknown_count,
        record.status,
    ) == (1, 1, 2 if landing else 1, "partial")
    assert record.excluded_by_reason == (
        {"other_bin": 1, "net_stopped": 1} if landing else {"other_bin": 1}
    )
    assert cell.unknown_by_reason == (
        {"point_contact_coverage_gap": 1, "tracking_gap": 1}
        if landing
        else {"point_contact_coverage_gap": 1}
    )


def test_coverage_gap_truncation_and_unconfirmed_scores_hold_only_affected_populations() -> (
    None
):
    fixture = MatchFixture()
    clip = fixture.clip(gaps=((14, 32),))
    point = fixture.point(clip, cause="unreturned")
    serve = fixture.event(point, 5, "serve_overhead", -1)
    fixture.attempt(point, serve, 1, "in")
    fixture.event(point, 19, "bounce", kind="bounce")
    clip2 = fixture.clip()
    early = fixture.point(
        clip2, completeness="truncated_start", end_frame=None, cause="unreturned"
    )
    fixture.event(early, 22, "volley_center", -1)
    clip3 = fixture.clip()
    late = fixture.point(clip3, completeness="truncated_end", cause="unreturned")
    late_serve = fixture.event(late, 9, "serve_underhand", -1)
    fixture.attempt(late, late_serve, 2, "in")
    fixture.clip(status="multiple_points")
    careless = fixture.point(
        fixture.clip(status="auto"), score_status="auto", cause="unreturned"
    )
    fixture.event(careless, 10, "serve_overhead", -1)

    data, cells = fixture.aggregate()
    assert data.local_points[1].ace is None
    assert data.local_points[1].terminal_reason == "terminal_contact_coverage_gap"
    assert data.local_points[2].terminal_reason == "point_end_unresolved"
    assert data.local_points[3].terminal_reason == "point_truncated"
    assert data.local_points[4].winner is None and data.local_points[4].cause is None
    rate = _metric(cells, "point.win_rate", "A")
    assert (rate.numerator, rate.denominator, rate.unknown_count, rate.status) == (
        3,
        3,
        2,
        "partial",
    )
    assert _metric(cells, "serve.ace_count", "A").status == "unavailable"
    assert all(point.rally_contact_ids is None for point in data.points)
    assert _metric(cells, "point.unforced_error_count", "B").value is None


def test_confirmed_annotated_terminal_event_can_close_the_rally_before_the_clip_tail() -> None:
    fixture = MatchFixture()
    clip = fixture.clip(gaps=((70, 88),))
    point = fixture.point(
        clip,
        end_frame=None,
        completeness="unknown",
        cause="net_error",
        cause_source="derived_annotation_score",
    )
    serve = fixture.event(point, 7, "serve_overhead", -1)
    fixture.attempt(point, serve, 1, "in")
    returned = fixture.event(point, 22, "groundstroke_backhand", 1)
    net = fixture.event(point, 35, "net_fault", kind="net")
    for frame, kind in ((42, "bounce"), (58, "shot")):
        fixture.event(
            point,
            frame,
            None,
            kind=kind,
            point_id=None,
            adopted=False,
            statistical_eligible=False,
            in_point=False,
            status=None,
            excluded_reason="after_terminal_net",
        )
    clip["metadata_json"]["terminal_annotation_evidence"] = {
        "cause": "net_error",
        "clip_id": clip["clip_id"],
        "source_event_ids": [
            event["source_event_id"] for event in (serve, returned, net)
        ],
    }
    facts = statistics_input(fixture.tables).local_points[1]
    assert facts.terminal_shot_id == returned["id"]
    assert facts.rally_contact_ids == (serve["id"], returned["id"])
    assert facts.rally_completed_ids == (serve["id"],)


@pytest.mark.parametrize("missing_terminal_window", [False, True])
def test_annotated_sequence_rally_covers_the_terminal_observation_window(
    missing_terminal_window: bool,
) -> None:
    fixture = MatchFixture()
    clip = fixture.clip(gaps=((36, 36),) if missing_terminal_window else ())
    point = fixture.point(
        clip, start_frame=8, end_frame=35, score_status="auto",
        score_source="match_sequence", cause="net_error", cause_source="match_sequence",
    )
    serve = fixture.event(point, 8, "serve_overhead", -1)
    fixture.attempt(point, serve, 1, "in")["source_kind"] = "match_sequence"
    returned = fixture.event(point, 22, "groundstroke_backhand", 1)
    net = fixture.event(point, 35, "net_fault", kind="net", frame_uncertainty=1)
    point["evidence_json"] = {
        "deciding_contact_ball_event_id": returned["id"],
        "terminal_ball_event_id": net["id"],
    }
    fixture.tables["match_sequence_points"] = [{
        "id": 1, "point_id": point["id"],
        "facts": {
            name: {"confirmed": value} for name, value in {
                "winner_side": -1, "server_side": -1, "server_player": None,
                "receiver_player": None, "terminal_cause": "net_error",
            }.items()
        },
    }]
    facts = statistics_input(fixture.tables).local_points[point["id"]]
    assert facts.row["end_frame"] == 35
    if missing_terminal_window:
        assert facts.rally_contact_ids is None
        assert facts.contact_coverage_reason == "point_contact_coverage_gap"
    else:
        assert facts.rally_contact_ids == (serve["id"], returned["id"])
        assert facts.rally_completed_ids == (serve["id"],)


def _score_ledger(
    fixture: MatchFixture, score: ScoreCount, winners: list[Side]
) -> None:
    rules = ScoringRules.soft_tennis(3)
    for winner in winners:
        after = advance_point(rules, score, winner)
        fixture.point(
            fixture.clip(),
            winner=winner,
            server=server_at(rules, score, "A"),
            score_before_json=count_to_dict(score),
            score_after_json=count_to_dict(after),
        )
        score = after


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"unexpected": True}, "keys must be exactly"),
        ({"version": "jsta-2099.v1"}, "Unknown competition rules version"),
        ({"version": "itf-2026.v1"}, "does not match sport"),
        ({"match_games": 11}, "three, five, seven or nine"),
    ],
)
def test_statistics_reject_incompatible_stored_match_rules(
    extra: dict[str, Any], message: str
) -> None:
    fixture = MatchFixture()
    _score_ledger(fixture, ScoreCount(), ["A"])
    fixture.tables["match_contexts"][0]["rules_json"].update(extra)
    with pytest.raises(ValueError, match=message):
        fixture.aggregate()


def test_score_populations_count_repeated_break_points_and_hold_incomplete_games() -> (
    None
):
    fixture = MatchFixture()
    _score_ledger(
        fixture, ScoreCount(), ["A", "A", "B", "B", "B", "A", "B", "A", "B", "B"]
    )
    _score_ledger(fixture, ScoreCount(games=(0, 1), points=(1, 3)), ["B"])
    _, cells = fixture.aggregate()
    converted = _metric(cells, "score.break_point_conversion_rate", "B")
    saved = _metric(cells, "score.break_point_saved_rate", "A")
    assert (converted.numerator, converted.denominator) == (1, 3)
    assert (saved.numerator, saved.denominator) == (2, 3)
    assert converted.source_ids["denominator_point_ids"] == [6, 8, 10]
    assert _metric(
        cells, "score.game_point_conversion_rate", "B"
    ).value == pytest.approx(1 / 3)
    regular = _metric(cells, "game.return_win_rate", "B")
    assert (regular.numerator, regular.denominator, regular.unknown_count) == (1, 1, 1)
    assert regular.source_ids["denominator_game_ids"] == [10]
    assert regular.source_ids["denominator_support_point_ids"] == list(range(1, 11))
    assert _metric(cells, "game.service_win_rate", "A").value == 0
    assert _metric(cells, "score.match_point_conversion_rate", "B").value is None


def test_practical_score_sources_include_the_predictions_that_complete_the_game() -> None:
    fixture = MatchFixture()
    _score_ledger(fixture, ScoreCount(), ["B"] * 4)
    ledger = fixture.ledger(InputPolicy.for_mode("gt"))
    initial = next(row for row in ledger.records if row.kind == "score_before" and row.subject.point_id == 2)
    candidate = Candidate(initial.value, replace(initial.source, kind=SourceKind.AUTO_SCORE))
    held = replace(initial, decision=Decision.HELD, value=None, hold_reason="score_before_unresolved",
                   hold_origin_missing_reason="source_evidence_unavailable",
                   candidates=(candidate,), prediction=candidate, chain=Chain.ROOT)
    ledger = replace(ledger, records=tuple(held if row == initial else row for row in ledger.records))
    for decision in (PolicyDecision.REJECT, PolicyDecision.ESTIMATE):
        policy = FactPolicy("a" * 64, {}, {"ingest": None}, {group_key(held): decision})
        _, cells = aggregate_statistics(fixture.tables, generation="fixture", ledger=ledger, fact_policy=policy)
        for metric in ("game.return_win_rate", "score.break_point_conversion_rate"):
            result = _metric(cells, metric, "B").practical_estimate
            assert result is not None
            if decision == PolicyDecision.REJECT:
                assert (result.value, result.denominator, result.estimated_count, result.by_source) == (None, 0, 0, {})
            else:
                assert (result.value, result.denominator, result.estimated_count, result.by_source) == (1.0, 1, 1, {"measured_estimate": 1})


def test_player_score_rates_require_the_game_server_and_attribute_each_break_point() -> None:
    fixture = MatchFixture()
    _score_ledger(fixture, ScoreCount(), ["A", "A", "B", "B", "B", "A", "B", "A", "B", "B"])
    _score_ledger(fixture, ScoreCount(games=(0, 1)), ["A", "A", "A", "B", "A"])
    data = statistics_input(fixture.tables)
    players = ("a1",) * 10 + ("b1", "b2", "b1", None, "b1")
    data = replace(data, players=("a1", "a2", "b1", "b2"), points=tuple(
        replace(point, local=(replace(
            point.local[0], server_player=player,
            server_player_hold="reviewed_server_player_conflict" if player is None else None,
        ),))
        for point, player in zip(data.points, players, strict=True)
    ))
    cells = aggregate_cells(fixture.tables, data, scope={"generation": "fixture"}, reference=False)
    game = _cell(cells, "game.service_win_rate", "a1", kind="player")
    assert (game.record.value, game.record.denominator) == (0, 1)
    assert game.record.source_ids["denominator_support_point_ids"] == list(range(1, 11))
    assert game.unknown_by_reason == {"game_server_player_unresolved": 1}
    assert game.record.practical_estimate is not None
    assert (game.record.practical_estimate.value, game.record.practical_estimate.unknown_count) == (0, 1)
    teammate = _metric(cells, "game.service_win_rate", "a2", kind="player")
    assert teammate.denominator == 0 and teammate.excluded_by_reason == {"other_player": 1}
    assert _metric(cells, "game.service_win_rate", "B").denominator == 1

    saved = _cell(cells, "score.break_point_saved_rate", "a1", kind="player")
    assert (saved.record.numerator, saved.record.denominator) == (2, 3)
    assert saved.record.value == pytest.approx(2 / 3)
    assert saved.record.source_ids["denominator_point_ids"] == [6, 8, 10]
    assert saved.unknown_by_reason == {"reviewed_server_player_conflict": 1}
    assert saved.record.practical_estimate is not None
    assert (saved.record.practical_estimate.value, saved.record.practical_estimate.unknown_count) == (pytest.approx(2 / 3), 1)
    assert _metric(cells, "score.break_point_saved_rate", "b1", kind="player").source_ids["denominator_point_ids"] == [15]
    assert _metric(cells, "score.break_point_saved_rate", "B").numerator == 1

    estimated = aggregate_cells(
        fixture.tables, replace(data, best_estimate=True),
        scope={"generation": "fixture", "input_policy": {"best_estimate": True}}, reference=False,
    )
    second = _metric(estimated, "game.service_win_rate", "b1", kind="player")
    assert (second.denominator, second.numerator) == (1, 0)
    [opening] = second.filters["confirmation_evidence"]["estimated_inputs"]
    assert (opening["reason"], opening["row_id"], opening["value"]) == (
        "game_server_player_unresolved", 11, "b1",
    )


def test_borrowed_point_roster_supports_game_membership_with_known_teams() -> None:
    fixture = MatchFixture()
    _score_ledger(fixture, ScoreCount(), ["A"] * 4)
    for clip in fixture.tables["clips"]:
        if clip["id"] != 2:
            fixture.mappings(clip)
    _, before = fixture.aggregate()
    metric = "game.service_win_rate"
    assert _cell(before, metric, "pair-A", kind="pair").unknown_by_reason == {"game_subject_unknown": 1}
    _, cells = aggregate_statistics(
        fixture.tables, generation="fixture", input_policy=InputPolicy.for_mode("gt", best_estimate=True),
    )
    server = _metric(cells, metric, "pair-A", kind="pair")
    other = _metric(cells, metric, "pair-B", kind="pair")
    assert (server.value, server.estimate_kind) == (1, "reference")
    assert other.excluded_by_reason == {"other_game_role": 1}
    for record in (server, other):
        [evidence] = record.filters["confirmation_evidence"]["estimated_inputs"]
        assert (evidence["reason"], evidence["row_id"]) == ("pair_participation_unknown", 2)


def test_final_game_is_a_match_point_population_without_a_regular_game() -> None:
    fixture = MatchFixture()
    _score_ledger(fixture, ScoreCount(games=(1, 1)), ["B"] * 7)
    _, cells = fixture.aggregate()
    assert _metric(cells, "game.service_win_rate", "B").excluded_by_reason == {
        "final_game_or_tiebreak": 1
    }
    assert _metric(cells, "score.break_point_conversion_rate", "A").denominator == 0
    last = _metric(cells, "score.match_point_conversion_rate", "B")
    assert last.source_ids["numerator_point_ids"] == [7]
    assert last.value == 1


def _cell(cells: list[Cell], metric_id: str, subject_id: str, **filters: Any) -> Cell:
    record = _metric(cells, metric_id, subject_id, **filters)
    return next(cell for cell in cells if cell.record is record)


def _routes(record: MetricRecord) -> set[str]:
    return set(record.filters["confirmation_evidence"]["by_route"])


def test_auto_score_rates_use_the_complete_game_and_report_the_stopped_tail() -> None:
    fixture = MatchFixture()
    fixture.tables["ingest_runs"] = [
        {"summary_json": {SCORE_EVIDENCE: {"estimator_version": AUTO_SCORE_VERSION}}}
    ]
    match = MatchSettings("A", "B", ScoringRules.soft_tennis(3), "A")
    before = ScoreCandidate(ScorePosition(ScoreCount(), "A"), 1)
    for point_id in range(1, 5):
        after = before.advance(match, "B")
        fixture.point(
            fixture.clip(),
            winner="B",
            score_status="auto",
            score_source="auto_score",
            outcome_prediction_id=point_id,
            score_before_json=count_to_dict(before.position.count),
            score_after_json=count_to_dict(after.position.count),
            evidence_json={
                SCORE_EVIDENCE: {"transitions": [ScoreTransition(before, after, "A", "B").to_record()]}
            },
        )
        before = after
    first_hold = "multiple_points_or_server_conflict"
    fixture.point(
        fixture.clip(),
        score_status="unknown",
        outcome_prediction_id=5,
        evidence_json={SCORE_EVIDENCE: {"hold_reason": first_hold}},
    )
    fixture.point(
        fixture.clip(),
        score_status="unknown",
        outcome_prediction_id=6,
        evidence_json={SCORE_EVIDENCE: {"hold_reason": "score_chain_interrupted"}},
    )
    data = statistics_input(fixture.tables)
    data = replace(data, players=("a1",), points=tuple(
        replace(point, local=(replace(point.local[0], server=None, server_player="a1"),))
        if point.id in (1, 2, 3, 4) else point for point in data.points
    ))
    cells = aggregate_cells(
        fixture.tables, data,
        scope={"generation": "fixture"}, reference=True,
    )
    game = _cell(cells, "game.return_win_rate", "B")
    assert (game.record.value, game.record.estimate_kind, game.record.denominator) == (
        None, "bounds", 0,
    )
    assert (game.record.lower_bound, game.record.upper_bound) == (0, 1)
    assert game.record.source_ids["excluded_game_ids"] == [4]
    assert game.record.source_ids["excluded_support_point_ids"] == [1, 2, 3, 4]
    assert _routes(game.record) == {"auto_game_ledger", "unconfirmed"}
    assert game.unknown_by_reason == {first_hold: 1}
    practical = game.record.practical_estimate
    assert practical is not None
    assert (practical.value, practical.denominator, practical.unknown_count) == (None, 0, 2)
    assert practical.by_source == {}
    converted = _cell(cells, "score.break_point_conversion_rate", "B")
    assert (converted.record.numerator, converted.record.denominator) == (0, 0)
    assert (converted.record.estimate_kind, converted.record.lower_bound, converted.record.upper_bound) == (
        "bounds", 0, 1,
    )
    assert converted.record.source_ids["excluded_point_ids"] == [4]
    assert converted.unknown_by_reason == {
        "score_chain_interrupted": 1, first_hold: 1,
    }
    for metric in ("game.service_win_rate", "score.break_point_saved_rate"):
        player = _metric(cells, metric, "a1", kind="player")
        assert (player.estimate_kind, player.lower_bound, player.upper_bound) == ("bounds", 0, 1)
        assert player.practical_estimate is not None
        assert (player.practical_estimate.value, player.practical_estimate.denominator) == (None, 0)


def test_saved_sequence_prediction_uses_a_connected_weighted_path() -> None:
    def edge(
        key: int, start: int, before: int, after: int, *,
        players: float = 0.0, repairs: int = 0, rejected: int = 0,
    ) -> Row:
        return {
            "id": key, "option_id": key, "start_layer": start, "stop_layer": start + 1,
            "before_state": before, "after_state": after,
            "evidence": {"cost": {
                "rejected": rejected, "local": 0.0,
                "players": players, "repairs": repairs, "shared": [[0.0, 0.0]],
            }},
        }

    rows = [
        edge(1, 0, 0, 1),
        edge(2, 0, 0, 2, players=2.0),
        edge(3, 1, 1, 3, repairs=1),
        edge(4, 1, 2, 3),
        edge(5, 0, 0, 4, rejected=1),
        edge(6, 1, 4, 3),
    ]
    # The most plausible first edge alone would take us through a costlier repair.
    # The cheaper two-edge path that rejects an observation is outside DP support.
    assert [row["id"] for row in most_likely_transitions(list(reversed(rows)))] == [2, 4]

    # Best-estimate statistics break ties on the minimum-rejection support
    # in projection order, even when a different path has higher weight.
    indices = {5: 0, 1: 1, 2: 2, 4: 3, 3: 4, 6: 5}
    for ordering in (rows, list(reversed(rows))):
        assert [row["id"] for row in first_minimum_path(ordering, indices)] == [1, 3]
    # The smallest option at the opening now costs a rejection one layer later.
    rows[2] = edge(3, 1, 1, 3, rejected=1)
    assert [row["id"] for row in first_minimum_path(rows, indices)] == [2, 4]


def test_split_statistics_keep_point_opportunities_and_require_complete_games() -> None:
    fixture = MatchFixture()
    rules = ScoringRules.soft_tennis(3)
    match = MatchSettings("A", "B", rules, "A")
    fixture.tables["ingest_runs"] = [
        {"summary_json": {SCORE_EVIDENCE: {"estimator_version": AUTO_SCORE_VERSION}}}
    ]
    before = ScoreCandidate(ScorePosition(ScoreCount(), "A"), 1)
    for index in range(8):
        after = before.advance(match, "B")
        server = server_at(rules, before.position.count, "A")
        clip = fixture.clip()
        if index != 5:
            fixture.mappings(clip)
        fixture.point(
            clip, winner="B", server=server,
            outcome_prediction_id=index + 1, score_status="unknown",
            evidence_json={
                SCORE_EVIDENCE: {"transitions": [ScoreTransition(before, after, server, "B").to_record()]}
            },
        )
        before = after

    data = statistics_input(fixture.tables)
    cells = aggregate_cells(
        fixture.tables, data, scope={"generation": "fixture"}, reference=True,
        clip_subset=frozenset({4, 5, 6, 7, 8}),
    )
    assert _metric(cells, "point.played_count", "A").value == 5
    assert _metric(cells, "game.return_win_rate", "B").estimate_kind == "unavailable"
    assert _metric(cells, "game.service_win_rate", "B").source_ids[
        "excluded_support_point_ids"
    ] == [5, 6, 7, 8]
    assert _metric(cells, "score.break_point_conversion_rate", "B").source_ids[
        "excluded_point_ids"
    ] == [4]
    held = _cell(cells, "game.service_win_rate", "pair-B", kind="pair")
    assert held.record.candidate_count == 1
    assert held.unknown_by_reason == {"game_subject_unknown": 1}
    whole = aggregate_cells(
        fixture.tables, data, scope={"generation": "fixture"}, reference=True,
    )
    assert _cell(whole, "game.service_win_rate", "pair-B", kind="pair").unknown_by_reason == (
        held.unknown_by_reason
    )
    policy = InputPolicy.for_mode("auto", event_source="rule", best_estimate=True)
    estimated = aggregate_cells(
        fixture.tables, statistics_input(fixture.tables, input_policy=policy),
        scope={"generation": "fixture", "input_policy": policy.to_record()}, reference=True,
        clip_subset=frozenset({4, 5, 6, 7, 8}),
    )
    for subject in ("pair-A", "pair-B"):
        game = _cell(estimated, "game.service_win_rate", subject, kind="pair")
        assert not game.unknown_by_reason
        [evidence] = game.record.filters["confirmation_evidence"]["estimated_inputs"]
        assert (evidence["reason"], evidence["row_id"]) == ("pair_participation_unknown", 6)


def test_annotated_sequence_statistics_reject_a_clip_subset() -> None:
    fixture = MatchFixture()
    fixture.point(fixture.clip())
    with pytest.raises(ValueError, match="require the whole match"):
        aggregate_cells(
            fixture.tables,
            statistics_input(fixture.tables),
            scope={"generation": "fixture", "mode": ANNOTATED_SEQUENCE},
            reference=True,
            clip_subset=frozenset({1}),
        )


def test_sequence_split_game_rates_keep_whole_supported_games_and_attribution_holds() -> None:
    fixture = MatchFixture()
    _score_ledger(fixture, ScoreCount(), ["B"] * 8)
    points = statistics_input(fixture.tables).points
    projected = tuple(
        replace(point, sequence={
            "projection_key": f"event/serve-{index}",
            "evidence": {"option_indices": [index]},
        })
        for index, point in enumerate(points)
    )
    fixture.tables["match_sequence_options"] = [
        {
            "id": index + 1, "option_index": index,
            "evidence": {
                "point": True,
                "serves": [{"attempt": {"source_event_id": f"serve-{index}"}}],
            },
        }
        for index in range(8)
    ]
    fixture.tables["match_sequence_transitions"] = [
        {
            "id": index + 1, "option_id": index + 1, "clip_id": row["clip_id"],
            "start_layer": index, "stop_layer": index + 1,
            "before_state": index, "after_state": index + 1,
            "facts": {
                "server_team": row["server_team"], "winner_team": row["winner_team"],
                "score_before": row["score_before_json"], "game_boundary": index in (3, 7),
                "server_player": "a1" if index < 4 else "b1",
            },
        }
        for index, row in enumerate(fixture.tables["points"])
    ]
    split = SequenceRatePopulation(
        fixture.tables, projected, ScoringRules.soft_tennis(3),
        clip_subset=frozenset({4, 5, 6, 7, 8}),
    )

    # The first game's end lies in the subset, and its other three points lie outside.
    [(_, completed)] = split.units("game.service_win_rate", "team", "B")
    assert completed.outcomes == {"won"}
    assert completed.point_ids == (5, 6, 7, 8)
    [(_, held)] = split.units("game.service_win_rate", "pair", "unresolved")
    assert held.hold_reason == "pair_participation_unknown"
    [(_, service)] = split.units("game.service_win_rate", "player", "b1")
    assert service.outcomes == {"won"} and service.point_ids == completed.point_ids
    [(_, opportunity), *_] = split.units("score.break_point_saved_rate", "player", "a1")
    assert opportunity.outcomes == {"lost"}
    transitions = fixture.tables["match_sequence_transitions"]
    conflicting = {**transitions[-1], "id": 9, "facts": {**transitions[-1]["facts"], "server_player": "b2"}}
    ambiguous = SequenceRatePopulation(
        {**fixture.tables, "match_sequence_transitions": [*transitions, conflicting]},
        projected, ScoringRules.soft_tennis(3), clip_subset=frozenset({4, 5, 6, 7, 8}),
    )
    [(_, disputed)] = ambiguous.units("game.service_win_rate", "player", "b1")
    assert disputed.hold_reason == "game_server_player_unresolved"
    with_servers = tuple(
        replace(point, local=(replace(point.local[0], server_player="b1" if i == 4 else "b2"),))
        for i, point in enumerate(projected)
    )
    estimated = SequenceRatePopulation(
        {**fixture.tables, "match_sequence_transitions": [*transitions, conflicting]},
        with_servers, ScoringRules.soft_tennis(3), best_estimate=True, clip_subset=split.clip_subset,
    )
    [(_, game)] = estimated.units("game.service_win_rate", "player", "b1")
    assert game.outcomes == {"won"}
    assert [(item.row_id, item.rule, item.value) for item in game.estimates] == [(5, "first_point_server", "b1")]
    [(_, excluded)] = estimated.units("game.service_win_rate", "player", "b2")
    assert excluded.outcomes == {"outside"} and excluded.estimates == game.estimates
    assert [
        point.clip_id for point, _ in split.units("score.game_point_conversion_rate", "team", "B")
    ] == [4, 5, 6, 7, 8]


def test_sequence_split_game_keeps_a_hold_when_a_scoring_edge_has_no_serve() -> None:
    fixture = MatchFixture()
    _score_ledger(fixture, ScoreCount(), ["B"] * 4)
    points = tuple(
        replace(point, clip_id=1, sequence={
            "projection_key": f"event/serve-{index}",
            "evidence": {"option_indices": [index]},
        })
        for index, point in enumerate(statistics_input(fixture.tables).points)
    )
    fixture.tables["match_sequence_options"] = [
        {
            "id": index + 1, "option_index": index,
            "evidence": {
                "point": True,
                "serves": [] if index == 1 else [
                    {"attempt": {"source_event_id": f"serve-{index}"}}
                ],
            },
        }
        for index in range(4)
    ]
    fixture.tables["match_sequence_transitions"] = [
        {
            "id": index + 1, "option_id": index + 1, "clip_id": 1,
            "start_layer": index, "stop_layer": index + 1,
            "before_state": index, "after_state": index + 1,
            "facts": {
                "server_team": row["server_team"], "winner_team": row["winner_team"],
                "score_before": row["score_before_json"], "game_boundary": index == 3,
            },
        }
        for index, row in enumerate(fixture.tables["points"])
    ]
    for subset in (None, frozenset({1})):
        population = SequenceRatePopulation(
            fixture.tables, points, ScoringRules.soft_tennis(3), clip_subset=subset,
        )
        [(closing, held)] = population.units("game.service_win_rate", "team", "B")
        assert closing.id == 4
        assert held.hold_reason == "game_boundaries_unresolved"


def _inferred_point(
    fixture: MatchFixture,
    *,
    cause: str,
    winner: Side | None,
    contacts: list[tuple[str, Side | None]],
    attempts: list[tuple[int, int, str, str]],
    deciding: int | None,
) -> Row:
    """Store one state-machine point with probable detected contacts."""
    clip = fixture.clip()
    fixture.mappings(clip)
    point: Row = fixture.point(
        clip,
        server="A",
        winner=winner,  # type: ignore[arg-type]
        cause=cause,
        cause_source="point_rule",
        score_status="unknown",
        outcome_prediction_id=1,
    )
    events = []
    for index, (kind, team) in enumerate(contacts):
        event = fixture.event(
            point,
            10 + 12 * index,
            None,
            kind=kind,
            status="probable",
            adopted=None,
            statistical_eligible=True,
            event_source="rule",
        )
        if team is not None:
            fixture.attribute_to(event, team)
        events.append(event)
    for position, number, result, reason in attempts:
        row = fixture.attempt(point, events[position], number, result)
        row.update(source_kind="point_rule", evidence_json={"number_reason": reason})
    point["evidence_json"] = {
        "deciding_contact_ball_event_id": events[deciding]["id"]
        if deciding is not None
        else None
    }
    return point


_FIRST = "rule_first_serve_after_oracle_clip"


def test_inferred_ace_supplies_winner_cause_and_serves() -> None:
    fixture = MatchFixture()
    adjudicated = _inferred_point(
        fixture,
        cause="unreturned",
        winner="A",
        contacts=[("shot", "A"), ("bounce", None), ("bounce", None)],
        attempts=[(0, 1, "in", _FIRST)],
        deciding=0,
    )
    held = _inferred_point(
        fixture,
        cause="unknown",
        winner=None,
        contacts=[("shot", "A")],
        attempts=[(0, 1, "unknown", _FIRST)],
        deciding=None,
    )
    _, cells = fixture.aggregate()
    assert _metric(cells, "point.played_count", "A").value == 2
    for metric_id, subject, route in (
        ("point.win_rate", "A", "point_rule_winner"),
        ("return.point_win_rate", "B", "point_rule_winner"),
        ("serve.first_in_rate", "A", "point_rule_serve_outcome"),
        ("serve.first_point_win_rate", "A", "point_rule_winner"),
        ("serve.ace_rate", "A", "point_rule_terminal_cause"),
        ("serve.double_fault_rate", "A", "point_rule_terminal_cause"),
    ):
        record = _metric(cells, metric_id, subject)
        assert (record.value, record.estimate_kind, record.denominator) == (
            None, "bounds", 0,
        ), metric_id
        assert (record.lower_bound, record.upper_bound, record.unknown_count) == (0, 1, 1)
        assert record.source_ids["excluded_point_ids"] == [adjudicated["id"]]
        assert held["id"] not in record.source_ids["excluded_point_ids"]
        assert record.filters["confirmation_evidence"]["excluded_units"] == {
            str(adjudicated["id"]): {
                "route": route,
                "reason": "outcome_dependent_confirmation",
                **(
                    {"numbering_basis": _FIRST}
                    if metric_id in ("serve.first_in_rate", "serve.first_point_win_rate")
                    else {}
                ),
            }
        }
    assert _metric(
        cells, "point.terminal_cause_count", "B", terminal_cause="unreturned"
    ).value == 1
    # An unreturned serve establishes a failed return but no return in play.
    returned = _metric(cells, "return.in_play_rate", "B")
    assert (returned.lower_bound, returned.upper_bound) == (0, 1)
    error = _cell(cells, "point.forced_error_count", "B")
    assert error.unknown_by_reason["error_assessment_undetermined"] == 1
    assert _cell(cells, "shot.terminal_error_rate", "A").record.value is None


@pytest.mark.parametrize(
    ("cause", "winner", "contacts", "attempts", "deciding", "expected"),
    [
        (
            "double_fault",
            "B",
            [("shot", "A"), ("net", None), ("shot", "A"), ("bounce", None)],
            [(0, 1, "fault", _FIRST), (2, 2, "fault", "rule_fault_transition")],
            2,
            {"serve.double_fault_count": 1, "serve.ace_count": 0},
        ),
        (
            "net_error",
            "A",
            [("shot", "A"), ("bounce", None), ("shot", "B"), ("net", None)],
            [(0, 1, "in", _FIRST)],
            2,
            {"serve.double_fault_count": 0, "serve.ace_count": 0},
        ),
    ],
    ids=["double_fault", "return_error"],
)
def test_other_inferred_endings_keep_raw_counts_and_bound_the_rates(
    cause: str,
    winner: Side,
    contacts: list[tuple[str, Side | None]],
    attempts: list[tuple[int, int, str, str]],
    deciding: int,
    expected: dict[str, int],
) -> None:
    fixture = MatchFixture()
    point = _inferred_point(
        fixture,
        cause=cause,
        winner=winner,
        contacts=contacts,
        attempts=attempts,
        deciding=deciding,
    )
    _, cells = fixture.aggregate()
    for metric_id, value in expected.items():
        record = _metric(cells, metric_id, "A")
        assert (record.value, record.estimate_kind) == (value, "exact"), metric_id
    for metric_id in ("serve.ace_rate", "serve.double_fault_rate"):
        rate = _metric(cells, metric_id, "A")
        assert (rate.denominator, rate.lower_bound, rate.upper_bound) == (0, 0, 1)
    if cause == "double_fault":
        rate = _metric(cells, "serve.second_point_win_rate", "A")
        assert rate.source_ids["excluded_point_ids"] == [point["id"]]
        assert _routes(rate) == {"point_rule_winner"}
    loser = "A" if winner == "B" else "B"
    assert _metric(cells, "point.terminal_cause_count", loser, terminal_cause=cause).value == 1
    assert _routes(_metric(cells, "serve.ace_rate", "A")) == {
        "point_rule_terminal_cause"
    }


def test_undecided_inferred_point_is_played_but_holds_its_winner() -> None:
    fixture = MatchFixture()
    _inferred_point(
        fixture,
        cause="unknown",
        winner=None,
        contacts=[("shot", "A"), ("bounce", None), ("shot", "B")],
        attempts=[(0, 1, "in", _FIRST)],
        deciding=None,
    )
    data, cells = fixture.aggregate()
    assert data.points[0].reason is None
    assert _metric(cells, "point.played_count", "A").value == 1
    assert _cell(cells, "point.win_rate", "A").unknown_by_reason == {
        "winner_unknown": 1
    }
    assert _cell(cells, "serve.ace_rate", "A").unknown_by_reason == {
        "ace_status_unknown": 1
    }
    # A legal serve only rules out double fault; it is excluded from the scalar rate.
    rate = _metric(cells, "serve.double_fault_rate", "A")
    assert (rate.value, rate.denominator, rate.lower_bound, rate.upper_bound) == (
        None, 0, 0, 1,
    )
    assert _routes(rate) == {"point_rule_serve_outcome"}


def test_conditioned_inferred_win_uses_the_winners_outcome_dependent_route() -> None:
    fixture = MatchFixture()
    point = _inferred_point(
        fixture,
        cause="unreturned",
        winner="A",
        contacts=[("shot", "A"), ("bounce", None), ("bounce", None)],
        attempts=[(0, 1, "in", _FIRST)],
        deciding=0,
    )
    shot = fixture.tables["ball_events"][0]
    shot["status"] = "certain"
    fixture.geometry(
        shot, bins_json={"contact_height": "1.0-1.5m", "landing_depth": "0-2m"},
        landing_source_kind="observed", landing_result="in",
    )
    _, cells = fixture.aggregate(practical=True)
    for metric, bins in (
        ("conditional.point_win_rate", {"contact_height": "1.0-1.5m"}),
        ("conditional.landing_point_win_rate", {"landing_depth": "0-2m"}),
    ):
        rate = _metric(cells, metric, "A", bins=bins)
        practical = rate.practical_estimate
        assert practical is not None
        assert (practical.value, practical.numerator, practical.denominator) == (1.0, 1, 1)
        assert practical.by_source["inferred_winner"] == 1
        assert (rate.value, rate.denominator, rate.lower_bound, rate.upper_bound) == (
            None, 0, 0, 1,
        )
        assert rate.source_ids["excluded_point_ids"] == [point["id"]]
        assert _routes(rate) == {"point_rule_winner"}
