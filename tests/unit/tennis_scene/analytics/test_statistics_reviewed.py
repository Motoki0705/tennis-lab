"""Reviewed scores and raw GT constrain every substitution in a best-estimate reading."""

import csv
import json
from dataclasses import replace
from io import StringIO

import pytest

from src.tennis_scene.analytics.export import write_csv, write_json
from src.tennis_scene.analytics.facts.context import Projection
from src.tennis_scene.analytics.facts.contracts import FactLedger, Scope
from src.tennis_scene.analytics.facts.observations import project_contacts
from src.tennis_scene.analytics.facts.readings import ReadingMode, read_view
from src.tennis_scene.analytics.facts.shot_outcomes import project_shot_outcomes
from src.tennis_scene.analytics.facts.statistics_reading import StatisticsReading
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from src.tennis_scene.analytics.sequence_outcomes import (
    SEQUENCE_BINDING,
    SequenceOutcomeBinding,
)
from src.tennis_scene.analytics.shot_outcomes import shot_analysis_outcome
from src.tennis_scene.analytics.statistics import aggregate_statistics
from src.tennis_scene.analytics.statistics_cells import Cell
from src.tennis_scene.analytics.statistics_inputs import statistics_input
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.tennis_scene.analytics.statistics_outcomes import PointFacts
from src.tennis_scene.analytics.statistics_serves import serve_number_evidence
from tests.support.tennis_scene.analytics_statistics import (
    FIXTURE_GT_SHA256,
    MatchFixture,
)

STRICT = InputPolicy.for_mode(
    "reviewed_sequence", oracle=False, sequence_identity="match_default",
    outcome_gt=OutcomeGtPolicy(FIXTURE_GT_SHA256, ("human_reviewed", "human_corrected"), "high"),
)
BEST = replace(STRICT, best_estimate=True)


def _review(
    *, source: str = "ai_draft", confidence: str = "high", cause: str = "out_long",
    projected: str | None = "out_long", winner: str = "A",
) -> MatchFixture:
    fixture = MatchFixture()
    clip = fixture.clip(gaps=((29, 33),))
    fixture.mappings(clip)
    for table in ("player_identity_maps", "team_pair_assignments"):
        for row in fixture.tables[table]:
            row["evidence_json"] = {}
    point = fixture.point(clip, start_frame=None, end_frame=None, score_source="match_sequence")
    serve = fixture.event(point, 18, "serve_overhead", -1)
    fixture.attribute_to(serve, "A")
    fixture.attempt(point, serve, 1, "unknown")["source_kind"] = "match_sequence"
    fixture.geometry(serve, landing_result="in", landing_source_kind="observed", landing_missing_reason=None,
                     quality_json={"landing_region": "service_box"})
    reply = fixture.event(point, 42, "groundstroke_forehand", 1)
    fixture.attribute_to(reply, "B")
    fixture.geometry(reply, landing_result="out_long", landing_source_kind="observed", landing_missing_reason=None,
                     quality_json={"landing_region": "opponent_half"})
    fixture.event(point, 69, "bounce", kind="bounce")
    fixture.gt_release()["projects_json_sha256"] = "b" * 64
    label = fixture.gt_label(point, cause, reply, source=source, confidence=confidence, terminal_frame=69)
    score = {
        "server_team": "A", "winner_team": winner,
        "score_before": {"games": [0, 0], "points": [0, 0]},
        "score_after": {"games": [0, 0], "points": [1, 0] if winner == "A" else [0, 1]},
    }
    label["evidence_json"][SEQUENCE_BINDING] = SequenceOutcomeBinding(17, 1, score).record()
    fixture.tables["match_sequence_points"] = [{
        "id": 17, "point_id": 1, "clip_id": 1, "anchor_event_id": serve["id"],
        "facts": {
            "terminal_cause": {"confirmed": projected, "hold_reason": "missing" if projected is None else None},
            "server_side": {"confirmed": -1}, "server_player": {"confirmed": None}, "server_pair": {"confirmed": None},
        },
    }]
    return fixture


def _read(fixture: MatchFixture) -> PointFacts:
    return statistics_input(fixture.tables, input_policy=BEST).local_points[1]


def _rules(cell: Cell) -> set[str]:
    return {item["rule"] for item in cell.record.filters["confirmation_evidence"]["estimated_inputs"]}


def test_bound_review_fills_only_best_and_traces_the_inputs_on_dependent_cells() -> None:
    fixture = _review()
    fixture.tables["points"][0]["end_frame"] = 69
    outside = fixture.event(fixture.tables["points"][0], 78, "volley_forehand",
                            point_id=None, in_point=False, adopted=False, statistical_eligible=False)
    strict, original = aggregate_statistics(fixture.tables, input_policy=STRICT, generation="strict")
    assert strict.local_points[1].cause is None and strict.local_points[1].row["start_frame"] is None
    assert len(strict.orphan_shot_groups) == 1 and all(not _rules(cell) for cell in original)
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    point = data.local_points[1]
    assert data.sequence_path is None and not data.orphan_shot_groups
    assert data.contacts[-1].id == outside["id"] and data.contacts[-1].exclusion
    assert point.winner == "A" and point.row["score_after_json"]["points"] == [1, 0]
    assert (point.row["start_frame"], point.row["end_frame"]) == (18, 69)
    assert point.cause == "out_long" and point.cause_source == "match_sequence"
    assert point.outcome_gt is None and point.cause_unknown_reason is None
    assert [(shot.role, shot.immediate) for shot in point.shots] == [("serve", "in"), ("return", "out_long")]
    assert point.unreturned_shot_id == 1 and point.return_in_play is False
    assert point.rally_contact_ids == (1, 2) and point.rally_completed_ids == (1,)
    assert fixture.tables["serve_attempts"][0]["result"] == "unknown"
    assert fixture.tables["points"][0]["start_frame"] is None
    [completed] = [cell for cell in cells if cell.record.metric_id == "rally.completed_shot_count"]
    assert {
        "annotated_point_interval", "point_contact_order", "count_annotated_contacts", "service_box_geometry",
        "terminal_result_matches_sequence_cause", "last_annotated_serve", "unreviewed_point_sequence_cause",
    } <= _rules(completed)
    [loss] = [
        cell for cell in cells if cell.record.metric_id == "point.terminal_cause_count"
        and cell.record.subject_id == "B1" and cell.record.filters["terminal_cause"] == "out_long"
    ]
    assert loss.record.value == 1
    assert {"last_losing_side_contact_hitter", "unreviewed_point_sequence_cause"} <= _rules(loss)
    for metric, rule in (
        ("conditional.point_win_rate", "exclude_outside_selected_points"),
        ("return.in_play_rate", "terminal_return_result"),
        ("shot.unreturned_point_count", "last_legal_contact"),
        ("serve.first_in_rate", "service_box_geometry"),
    ):
        assert any(rule in _rules(cell) for cell in cells if cell.record.metric_id == metric)
    assert not {"last_annotated_contact", "last_serve_result", "no_return_contact", "prefer_opponent_reply"} & {
        rule for cell in cells for rule in _rules(cell)
    }


@pytest.mark.parametrize("citation", ["deciding_contact_event_id", "terminal_event_id", "terminal_frame"])
def test_any_cited_frame_outside_the_proposed_interval_keeps_it_open(citation: str) -> None:
    fixture = _review(source="human_corrected", confidence="low", projected=None)
    [point] = fixture.tables["points"]
    [label] = fixture.tables["point_outcome_gt_labels"]
    outside = fixture.event(point, 80, "volley_forehand", in_point=False, point_id=None,
                            adopted=False, statistical_eligible=False)
    assert _read(fixture).row["end_frame"] == 69
    label[citation] = 80 if citation == "terminal_frame" else outside["id"]
    held = _read(fixture)
    assert held.row["end_frame"] is None and held.contact_coverage_reason == "point_contact_bounds_unconfirmed"
    if citation == "deciding_contact_event_id":
        assert held.rally_contact_ids is None and held.shots[1].immediate is None


def test_unbound_review_cannot_select_the_clip_or_admit_any_play_estimate() -> None:
    fixture = _review()
    [point] = fixture.tables["points"]
    point["end_frame"] = 69
    fixture.event(point, 80, "volley_forehand", in_point=False, point_id=None, adopted=False, statistical_eligible=False)
    [label] = fixture.tables["point_outcome_gt_labels"]
    label["evidence_json"][SEQUENCE_BINDING].update(score=None, hold_reason="sequence_score_conflict")
    data = statistics_input(fixture.tables, input_policy=BEST)
    held = data.local_points[1]
    assert held.winner is held.cause is None and not held.play_inputs
    assert all(shot.immediate is None and not shot.role_estimates for shot in held.shots)
    assert not data.points[0].path_inputs and len(data.orphan_shot_groups) == 1


@pytest.mark.parametrize(("source", "confidence", "projected", "expected"), [
    ("human_reviewed", "low", "out_long", "sequence_cause_agrees_with_review"),
    ("human_corrected", "low", "out_wide", None),
    ("human_corrected", "low", None, None),
    ("human_reviewed", "medium", "out_long", None),
    ("ai_draft", "high", None, None),
    ("ai_draft", "high", "out_wide", "unreviewed_point_sequence_cause"),
])
def test_only_admissible_projections_can_supply_an_unselected_ending(
    source: str, confidence: str, projected: str | None, expected: str | None,
) -> None:
    fixture = _review(source=source, confidence=confidence, projected=projected)
    point = _read(fixture)
    assert point.outcome_gt is None
    if expected is None:
        assert point.cause is None and point.cause_unknown_reason
        assert point.shots[-1].immediate is None
        assert point.rally_completed_ids is None and point.unreturned_shot_id is None
    else:
        [estimate] = point.play_inputs["terminal_cause"]
        assert (estimate.table, estimate.row_id, estimate.rule, estimate.value) == (
            "match_sequence_points", 17, expected, projected,
        )
        assert point.cause == projected
        # The point projection alone cannot establish the deciding shot.
        assert point.shots[-1].immediate == ("out_long" if projected == "out_long" else None)
    fixture.tables["match_sequence_points"][0]["facts"]["terminal_cause"]["hold_reason"] = "ambiguous"
    assert _read(fixture).cause is None


def test_admitted_review_overrides_projection_but_terminal_conflict_remains_a_hold() -> None:
    fixture = _review(source="human_corrected", projected="out_wide")
    point = _read(fixture)
    assert point.cause == point.shots[-1].immediate == "out_long"
    assert point.cause_source == "outcome_gt" and not point.shots[-1].immediate_estimates
    [label] = fixture.tables["point_outcome_gt_labels"]
    label["evidence_json"][SEQUENCE_BINDING]["terminal_hold_reason"] = "human_review_conflict"
    held = _read(fixture)
    assert held.cause is None and held.cause_unknown_reason == "human_review_conflict"
    assert held.shots[-1].immediate is None and held.unreturned_shot_id is None


def test_only_a_reviewed_out_subtype_can_replace_a_conflicting_out_call() -> None:
    fixture = _review(source="human_corrected")
    line = fixture.tables["shot_geometry_features"][1]
    line["landing_result"] = "out_both"
    strict = statistics_input(fixture.tables, input_policy=STRICT)
    reason = "geometry_conflicts_with_shot_outcome"
    assert shot_analysis_outcome(strict.contacts[1]).hold_reason == reason
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    outcome = shot_analysis_outcome(data.contacts[1])
    assert (outcome.result, outcome.kind, outcome.hold_reason) == ("out_long", "reference", None)
    assert line["landing_result"] == "out_both"
    rates = {
        c.record.metric_id: c for c in cells if c.record.subject_id == "B"
        and c.record.filters.get("bins") == {"stroke": "forehand"}
    }
    for metric, hits in (("shot.miss_rate", 1), ("shot.out_long_rate", 1), ("shot.out_both_rate", 0)):
        cell = rates[metric]
        assert (cell.record.numerator, cell.record.denominator, cell.unknown_by_reason) == (hits, 1, {})
        assert cell.record.source_ids["denominator_support_outcome_gt_label_ids"] == [1]
        [item] = [i for i in cell.record.filters["confirmation_evidence"]["estimated_inputs"] if i["reason"] == reason]
        assert (item["row_id"], item["rule"], item["value"]["geometry"]) == (1, "prefer_reviewed_out_subtype", "out_both")
    line["landing_result"] = "in"
    assert shot_analysis_outcome(statistics_input(fixture.tables, input_policy=BEST).contacts[1]).hold_reason == reason
    line["landing_result"] = "out_both"
    fixture.tables["point_outcome_gt_labels"][0]["confidence"] = "low"
    assert BEST.outcome_gt is not None
    low = replace(BEST, outcome_gt=replace(BEST.outcome_gt, min_confidence="low"))
    assert shot_analysis_outcome(statistics_input(fixture.tables, input_policy=low).contacts[1]).hold_reason == reason


def test_reviewed_out_subtype_keeps_inactive_contact_evidence() -> None:
    fixture = _review(source="human_corrected")
    fixture.tables["shot_geometry_features"][1]["landing_result"] = "out_both"
    fixture.tables["clips"][0]["metadata_json"]["inactive_ball_intervals"] = [[55, 58]]
    fixture.event(fixture.tables["points"][0], 56, "volley_forehand", -1)
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="subtype")
    [omitted] = data.local_points[1].shots[1].immediate_estimates
    assert omitted.reason == "no_active_ball" and omitted.value == [55, 58]
    rates = {
        c.record.metric_id: c for c in cells if c.record.subject_id == "B"
        and c.record.filters.get("bins") == {"stroke": "forehand"}
    }
    for metric in ("shot.miss_rate", "shot.out_long_rate", "shot.out_both_rate"):
        cell = rates[metric]
        proof = cell.record.filters["confirmation_evidence"]
        assert "prefer_reviewed_out_subtype" in _rules(cell)
        assert [i["value"] for i in proof["estimated_inputs"] if i["reason"] == "no_active_ball"] == [[55, 58]]
        assert proof["estimated_input_count"] == len(proof["estimated_inputs"])


def test_reviewed_out_subtype_does_not_admit_new_terminal_or_conditional_errors() -> None:
    fixture = _review(source="human_reviewed")
    for event in fixture.tables["ball_events"]:
        event["event_source"] = "annotation"
    fixture.tables["shot_geometry_features"][1]["landing_result"] = "out_wide"
    data = statistics_input(fixture.tables, input_policy=BEST)
    projection = Projection(fixture.tables)
    contacts = project_contacts(projection)
    project_shot_outcomes(projection, data.contacts, contacts)
    ledger = FactLedger(Scope(1, 1, 1), tuple(projection.records.values()))
    reading = StatisticsReading(read_view(ledger, ReadingMode.STRICT), ledger.records, practical=True)
    # Only the shot analysis has a subtype decision. No independent landing
    # was admitted for the other practical error rates.
    _, cells = aggregate_statistics(
        fixture.tables, input_policy=BEST, generation="subtype", practical=replace(data, reading=reading),
    )
    values = {
        c.record.metric_id: c.record.filters["confirmation_evidence"]["practical_estimate"]
        for c in cells if c.record.subject_id == "B" and (
            c.record.metric_id == "shot.terminal_error_rate"
            or c.record.filters.get("bins") == {"stroke": "forehand"}
            or (c.record.filters.get("bins") == {"shot_subtype": "groundstroke_forehand"}
                and c.record.filters.get("shot_role") == "non_serve")
        )
    }
    assert values["shot.out_long_rate"]["value"] == 1 and values["shot.out_wide_rate"]["value"] == 0
    for metric in ("shot.terminal_error_rate", "conditional.shot_error_rate"):
        assert values[metric]["denominator"] == 0 and values[metric]["unknown_count"] == 1


def test_unreturned_doubles_rally_excludes_individual_loss_but_keeps_team_result() -> None:
    fixture = _review(source="human_reviewed", winner="B", cause="unreturned", projected="unreturned")
    fixture.tables["shot_geometry_features"][1]["landing_result"] = "in"
    for pair in fixture.tables["team_pair_assignments"]:
        pair["evidence_json"]["players_per_side"] = 2

    def losses(policy: InputPolicy) -> dict[str, Cell]:
        _, cells = aggregate_statistics(fixture.tables, input_policy=policy, generation="rally")
        return {
            cell.record.subject_id: cell for cell in cells if cell.record.metric_id == "point.terminal_cause_count"
            and cell.record.filters["terminal_cause"] == "unreturned"
        }

    strict, best = losses(STRICT), losses(BEST)
    assert strict["A1"].unknown_by_reason == {"loss_player_unresolved": 1}
    assert best["A"].record.value == strict["A"].record.value == 1
    assert "exclude_unreturned_doubles_rally" not in _rules(best["A"])
    for player in ("A1", "A2", "B1", "B2"):
        cell = best[player]
        assert not cell.unknown_by_reason and cell.record.denominator == 0
        assert cell.record.excluded_by_reason == {"unreturned_doubles_rally": 1}
        assert "exclude_unreturned_doubles_rally" in _rules(cell)
    for pair in fixture.tables["team_pair_assignments"]:
        pair["evidence_json"]["players_per_side"] = 1
    assert losses(BEST)["A1"].unknown_by_reason == {"loss_player_unresolved": 1}


@pytest.mark.parametrize(("source", "gt_result", "line", "expected"), [
    ("human_reviewed", "unknown", "in", None),
    ("human_corrected", "unknown", "out_wide", None),
    ("human_corrected", "fault", "in", None),
    ("ai_draft", "in", "out_wide", None),
    ("ai_draft", "unknown", "in", "in"),
    ("ai_draft", "fault", "out_wide", "fault"),
])
def test_serve_respects_every_gt_source_including_human_unknown(
    source: str, gt_result: str, line: str, expected: str | None,
) -> None:
    fixture = _review(source=source, confidence="low")
    serve, *_ = fixture.tables["ball_events"]
    fixture.tables["shot_geometry_features"][0]["landing_result"] = line
    fixture.gt_attempt(fixture.tables["point_outcome_gt_labels"][0], serve, 1, gt_result)
    point = _read(fixture)
    assert point.shots[0].immediate == expected
    assert point.shots[1].role == ("return" if expected == "in" else None)
    if expected != "in":
        assert point.estimated_legal_serve is None and point.return_in_play is None
        assert point.rally_contact_ids is None
    assert all(item.rule != "prefer_opponent_reply" for shot in point.shots for item in shot.immediate_estimates)


@pytest.mark.parametrize(("frame", "gt_number", "expected"), [(14, 1, None), (15, 1, None), (16, 2, None), (16, 1, 1)])
def test_first_number_needs_lead_in_and_no_disagreeing_gt(frame: int, gt_number: int, expected: int | None) -> None:
    fixture = _review()
    serve, *_ = fixture.tables["ball_events"]
    serve.update(frame=frame, time_s=frame / 30)
    fixture.tables["serve_attempts"][0]["serve_number"] = None
    fixture.gt_attempt(fixture.tables["point_outcome_gt_labels"][0], serve, gt_number, "in")
    shot = _read(fixture).shots[0]
    assert shot.attempt and shot.attempt["serve_number"] == expected
    assert {item.rule for item in shot.number_estimates} == ({"clip_serve_order"} if expected else set())


@pytest.mark.parametrize(("line", "human_unknown", "number"), [
    ("in", False, None), ("out_long", True, None), ("out_long", False, 2),
])
def test_second_serve_needs_a_fault_even_with_an_intervening_contact(
    line: str, human_unknown: bool, number: int | None,
) -> None:
    fixture = _review(source="human_reviewed" if human_unknown else "ai_draft")
    serve, *_ = fixture.tables["ball_events"]
    fixture.tables["shot_geometry_features"][0]["landing_result"] = line
    [label] = fixture.tables["point_outcome_gt_labels"]
    if human_unknown:
        fixture.gt_attempt(label, serve, 1, "unknown")
    point = fixture.tables["points"][0]
    second = fixture.event(point, 50, "serve_overhead", -1)
    fixture.attribute_to(second, "A")
    fixture.attempt(point, second, 2, "in").update(serve_number=None, source_kind="match_sequence")
    decision = fixture.event(point, 62, "volley_forehand", 1)
    label["deciding_contact_event_id"] = decision["id"]
    first, reply, delivery, _ = _read(fixture).shots
    assert delivery.attempt and delivery.attempt["serve_number"] == number
    assert reply.role is None
    if number is not None:
        assert first.immediate == "fault"
        assert {item.rule for item in delivery.number_estimates} == {"second_serve_after_fault", "out_call_followed_by_serve"}
    else:
        assert first.immediate is None and not delivery.number_estimates


def _retry_after_fault() -> MatchFixture:
    fixture = _review(source="human_reviewed")
    [point] = fixture.tables["points"]
    fixture.tables["serve_attempts"][0]["result"] = "fault"
    fixture.tables["shot_attributions"][0].update(player_identity_map_id=1, team_pair_assignment_id=1)
    second = fixture.event(point, 36, "serve_overhead", -1)
    fixture.attribute_to(second, "A")
    fixture.attempt(point, second, 2, "in").update(source_kind="match_sequence", serve_number=None)
    return fixture


@pytest.mark.parametrize("fmt", ["json", "csv"])
def test_reviewed_second_serve_evidence_export(fmt: str) -> None:
    tables = _retry_after_fault().tables
    data = statistics_input(tables, input_policy=BEST)
    # Point evidence exports the local attempts, including the basis of a substituted number.
    evidence = {"serve_attempts": data.local_points[1].attempts}
    stream = StringIO()
    if fmt == "json":
        write_json(stream, evidence)
        saved = json.loads(stream.getvalue())
    else:
        write_csv(stream, ("record",), [{"record": evidence}])
        stream.seek(0)
        saved = json.loads(next(csv.DictReader(stream))["record"])
    retry = saved["serve_attempts"][1]
    assert retry["serve_number"] == 2
    estimate = retry["number_estimate"]
    assert estimate["rule"] == "second_serve_after_fault" and estimate["row_id"] == retry["id"]
    assert estimate["value"]["previous_attempt_id"] == 1 and estimate["value"]["previous_result"] == "fault"
    assert tables["serve_attempts"][1]["serve_number"] is None


@pytest.mark.parametrize("unnumbered_gt", [False, True])
def test_reviewed_server_conflict_blocks_second_serve_after_fault(unnumbered_gt: bool) -> None:
    fixture = _retry_after_fault()
    fixture.tables["match_sequence_points"][0]["facts"]["server_player"]["confirmed"] = "A2"
    if unnumbered_gt:
        fixture.tables["serve_attempts"][1]["serve_number"] = 2
        fixture.gt_attempt(fixture.tables["point_outcome_gt_labels"][0], fixture.tables["ball_events"][-1], None, "in")
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="conflict")
    point = data.local_points[1]
    first, retry, _ = point.shots
    assert first.immediate == "fault" and first.attribution.player == retry.attribution.player == "A1"
    assert point.server_player is None and point.server_player_hold == "reviewed_server_player_conflict"
    assert not retry.number_estimates and point.attempts[1]["serve_number"] == (2 if unnumbered_gt else None)
    assert serve_number_evidence(point.attempts[1])[1] == "reviewed_server_player_conflict"
    for subject in ("A", "pair-A"):
        [cell] = [c for c in cells if c.record.metric_id == "serve.second_point_win_rate"
                  and c.record.subject_id == subject]
        assert cell.record.denominator == 0 and cell.unknown_by_reason == {"reviewed_server_player_conflict": 1}
        assert "second_serve_after_fault" not in _rules(cell)


@pytest.mark.parametrize("block", [None, "different_player", "no_player", "missing_fault", "contrary_number"])
def test_second_serve_number_is_independent_only_after_same_server_fault(block: str | None) -> None:
    fixture = _review(source="human_reviewed")
    [point] = fixture.tables["points"]
    [label] = fixture.tables["point_outcome_gt_labels"]
    first = fixture.tables["ball_events"][0]
    if block != "missing_fault":
        fixture.tables["serve_attempts"][0]["result"] = "fault"
    human = fixture.gt_attempt(label, first, 1, "unknown")
    second = fixture.event(point, 36, "serve_overhead", -1)
    if block != "no_player":
        fixture.attribution(second, scoring_team="A", pair_key="pair-A",
                            global_player_id="A2" if block == "different_player" else "A1")
    attempt = fixture.attempt(point, second, 2, "in")
    attempt["source_kind"] = "match_sequence"
    fixture.gt_attempt(label, second, 1 if block == "contrary_number" else None, "in")
    before = statistics_input(fixture.tables, input_policy=STRICT).points[0].attempts[-1]
    assert serve_number_evidence(before)[1] is not None
    facts = _read(fixture)
    assert human["result"] == "unknown"
    assert facts.shots[0].immediate == (None if block == "missing_fault" else "fault")
    retry = facts.shots[1]
    assert retry.attempt is not None and retry.immediate == ("in" if block != "contrary_number" else None)
    if block is not None:
        assert not retry.number_estimates and serve_number_evidence(retry.attempt)[1] is not None
        return
    assert serve_number_evidence(retry.attempt) == ("second_serve_after_fault", None)
    [item] = retry.number_estimates
    assert item.reason == "serve_number_independence_unresolved" and item.row_id == attempt["id"]
    assert item.value["previous_event_id"] == first["id"] and item.value["server"] == "A1"
    assert facts.reviewed_play is not None
    unrelated = replace(facts.shots[0], event={**first, "point_id": point["id"] + 1})
    assert not facts.reviewed_play.allows_number(retry, 2, unrelated)
    assert attempt["source_kind"] == "match_sequence" and "outcome_gt" not in attempt["evidence_json"]
    _, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="retry")
    [win] = [c for c in cells if c.record.metric_id == "serve.second_point_win_rate" and c.record.subject_id == "A"]
    assert win.record.denominator == 1 and "second_serve_after_fault" in _rules(win)
    fixture.tables["point_outcome_gt_serve_attempts"].pop()
    attempt["serve_number"] = None
    _, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="sequence-retry")
    [win] = [c for c in cells if c.record.metric_id == "serve.second_point_win_rate" and c.record.subject_id == "A"]
    assert win.record.denominator == 1 and "second_serve_after_fault" in _rules(win)


def test_double_fault_label_blocks_conflicting_serve_and_all_later_roles() -> None:
    fixture = _review(source="human_corrected", confidence="low", cause="double_fault", projected=None)
    [label] = fixture.tables["point_outcome_gt_labels"]
    label["deciding_contact_event_id"] = 1
    point = _read(fixture)
    assert point.shots[0].immediate is point.shots[1].role is point.shots[1].immediate is None
    assert point.double_fault is None and point.ace is None
    assert point.unreturned_shot_id is None and point.rally_contact_ids is None


@pytest.mark.parametrize(("cause", "missing", "result"), [
    ("other", "self_court_bounce", "other"), ("net_error", "net_stopped", "net_error"),
    ("net_error", "self_court_bounce", None), ("unknown", "net_stopped", None),
])
def test_a_terminal_failure_requires_matching_s4_label_and_sequence(
    cause: str, missing: str, result: str | None,
) -> None:
    fixture = _review(cause=cause, projected=cause)
    fixture.tables["shot_geometry_features"][-1].update(
        landing_result=None, landing_source_kind=None, landing_missing_reason=missing,
    )
    point = _read(fixture)
    assert point.shots[-1].immediate == result
    if result is None:
        assert point.return_in_play is None
        assert point.rally_completed_ids is None and point.unreturned_shot_id is None
    else:
        assert point.unreturned_shot_id == 1 and point.rally_completed_ids == (1,)
        assert {item.rule for item in point.shots[-1].immediate_estimates} >= {
            "unreviewed_point_sequence_cause", "terminal_result_matches_sequence_cause",
        }


def test_annotated_continuation_stops_at_a_decision_or_an_unknown_label() -> None:
    fixture = _review(cause="unreturned", projected="unreturned")
    [point] = fixture.tables["points"]
    later = fixture.event(point, 62, "volley_forehand", -1)
    fixture.attribute_to(later, "A")
    fixture.geometry(later, landing_result="in", landing_source_kind="observed", landing_missing_reason=None,
                     quality_json={"landing_region": "opponent_half"})
    fixture.tables["clips"][0]["metadata_json"]["unlabelable_intervals"].append({"start": 53, "end": 54})
    [label] = fixture.tables["point_outcome_gt_labels"]
    held = _read(fixture)
    assert held.shots[1].immediate is held.shots[2].role is held.shots[2].immediate is None
    label["deciding_contact_event_id"] = later["id"]
    filled = _read(fixture)
    assert filled.shots[1].immediate == "legal" and filled.shots[2].role == "rally"
    assert filled.unreturned_shot_id == later["id"] and filled.rally_completed_ids == (1, 2, 4)
    assert "next_annotated_contact" in {item.rule for item in filled.play_inputs["rally.completed_shot_count"]}
    label.update(terminal_cause="unknown", undetermined_reason="incomplete")
    unknown = _read(fixture)
    assert unknown.shots[1].immediate is unknown.shots[2].immediate is None


def test_neither_loss_nor_unreturned_credit_can_cross_the_reviewed_winner() -> None:
    fixture = _review(winner="B")
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="winner")
    assert data.local_points[1].unreturned_shot_id is None
    losses = [cell for cell in cells if cell.record.subject_type == "player"
              and cell.record.metric_id == "point.terminal_cause_count"]
    assert losses and all(cell.record.denominator == 0 for cell in losses)
    assert not any("last_losing_side_contact_hitter" in _rules(cell) for cell in losses)


@pytest.mark.parametrize(("known", "x", "expected"), [("in", 1.35, "in"), ("in", -1.35, None), ("unknown", 1.35, "in")])
def test_adopted_bounce_can_locate_a_known_serve_only_on_agreement(
    known: str, x: float, expected: str | None,
) -> None:
    fixture = _review()
    fixture.tables["serve_attempts"][0]["result"] = known
    geometry = fixture.tables["shot_geometry_features"][0]
    geometry.update(profile_id=8, landing_source_kind=None, landing_result="not_applicable",
                    landing_missing_reason="bounce_outside_point",
                    quality_json={"landing_region": "service_box", "contact_x_side": -1})
    fixture.tables["court_net_profiles"] = [{"id": 8, **SOFT_TENNIS_STANDARD.to_record()}]
    bounce = fixture.event(fixture.tables["points"][0], 25, "bounce", kind="bounce")
    fixture.tables["clips"][0]["metadata_json"]["adopted_bounce_positions"] = {
        bounce["source_event_id"]: {"frame": 25, "xyz_m": [x, 4.2, 0.15], "source": "observed"},
    }
    shot = _read(fixture).shots[0]
    assert shot.immediate == "in"
    assert shot.adopted_bounce_xy == ((x, 4.2) if expected else None)
    if known == "in":
        assert not shot.immediate_estimates
        assert {item.rule for item in shot.bounce_estimates} == ({"first_adopted_bounce"} if expected else set())
    else:
        assert {"first_adopted_bounce", "first_adopted_bounce_geometry"} <= {
            item.rule for item in shot.immediate_estimates
        }


def test_a_missing_deciding_contact_blocks_even_a_supported_earlier_continuation() -> None:
    fixture = _review()
    [point] = fixture.tables["points"]
    clip = fixture.tables["clips"][0]
    clip["metadata_json"]["unlabelable_intervals"].append({"start": 48, "end": 50})
    fixture.event(point, 54, "volley_backhand", -1)
    deciding = fixture.event(point, 62, "volley_forehand", 1)
    [label] = fixture.tables["point_outcome_gt_labels"]
    label["deciding_contact_event_id"] = deciding["id"]
    assert _read(fixture).shots[1].immediate == "legal"
    clip["metadata_json"]["inactive_ball_intervals"] = [[62, 63]]
    held = _read(fixture)
    assert held.shots[1].immediate is None and held.rally_contact_ids is None
    assert held.return_in_play is None and held.unreturned_shot_id is None


def test_a_held_later_serve_still_blocks_an_in_call_and_a_return() -> None:
    fixture = _review()
    point = fixture.tables["points"][0]
    second = fixture.event(point, 35, "serve_overhead", -1)
    attempt = fixture.attempt(point, second, 2, "unknown")
    attempt.update(source_kind="match_sequence", evidence_json={"point_context_reason": "serve_after_live_play"})
    held = _read(fixture)
    assert held.shots[0].immediate is None and held.shots[1].context_hold == "serve_after_live_play"
    assert held.shots[2].role is None and held.estimated_legal_serve is None


def test_a_reviewed_other_failure_uses_the_matching_bounce_and_losing_hitter() -> None:
    fixture = _review(source="human_reviewed", cause="other", projected=None)
    fixture.tables["point_outcome_gt_labels"][0]["cause_detail"] = "failed_to_clear_no_net"
    fixture.tables["shot_geometry_features"][-1].update(
        landing_source_kind=None, landing_result=None, landing_missing_reason="self_court_bounce",
    )
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="other")
    point = data.local_points[1]
    assert point.cause_source == "outcome_gt" and point.shots[1].immediate == "other"
    assert "own_court_bounce_failure" in {item.rule for item in point.shots[1].immediate_estimates}
    assert point.unreturned_shot_id == 1
    [loss] = [
        cell for cell in cells if cell.record.metric_id == "point.terminal_cause_count"
        and cell.record.subject_id == "B1" and cell.record.filters["terminal_cause"] == "other"
    ]
    assert loss.record.value == 1
    assert {"last_losing_side_contact_hitter", "own_court_bounce_failure"} <= _rules(loss)


def _human_serve(*, cause: str = "unknown") -> MatchFixture:
    fixture = _review(source="human_corrected", cause=cause, projected=None)
    [label] = fixture.tables["point_outcome_gt_labels"]
    label["deciding_contact_event_id"] = None
    fixture.gt_attempt(label, fixture.tables["ball_events"][0], 1, "in", result_basis="human_review_correction")
    return fixture


def test_reviewed_ace_without_deciding_id_cannot_acquire_a_return_across_a_gap() -> None:
    fixture = _human_serve(cause="unreturned")
    fixture.tables["point_outcome_gt_labels"][0]["cause_detail"] = "serve_ace"
    fixture.tables["shot_geometry_features"][1]["landing_result"] = "in"
    facts = _read(fixture)
    serve, reply = facts.shots
    assert facts.ace is True and serve.immediate == "in"
    assert reply.role is None and reply.immediate is None
    assert facts.return_in_play is None and facts.rally_contact_ids is None
    assert facts.rally_completed_ids is None and facts.unreturned_shot_id is None


@pytest.mark.parametrize("line", ["in", "out_long"])
def test_unresolved_serve_after_reviewed_decision_gets_no_number_or_result(line: str) -> None:
    fixture = _review(source="human_corrected", projected=None)
    [point] = fixture.tables["points"]
    fixture.tables["serve_attempts"][0]["result"] = "fault"
    late = fixture.event(point, 50, "serve_overhead", -1)
    fixture.attempt(point, late, 2, "unknown").update(source_kind="match_sequence", serve_number=None)
    fixture.geometry(late, landing_source_kind="observed", landing_result=line, landing_missing_reason=None,
                     quality_json={"landing_region": "service_box"})
    data = statistics_input(fixture.tables, input_policy=BEST)
    final = data.local_points[1].shots[-1]
    assert final.immediate is None and not final.immediate_estimates
    assert final.attempt and final.attempt["serve_number"] is None and not final.number_estimates
    assert data.points[0].serve_attempt_id is None


@pytest.mark.parametrize("annotated", [True, False])
def test_later_let_blocks_an_in_call_without_consuming_a_serve_number(annotated: bool) -> None:
    fixture = _review()
    [point] = fixture.tables["points"]
    let = fixture.event(point, 24, "serve_overhead", -1)
    if annotated:
        fixture.event(point, 27, "service_let", kind="net")
    else:
        fixture.attempt(point, let, 2, "let")["source_kind"] = "match_sequence"
    data = statistics_input(fixture.tables, input_policy=BEST)
    facts = data.local_points[1]
    assert facts.shots[1].excluded == "service_let"
    assert facts.shots[0].immediate is None and facts.shots[-1].role is None
    assert data.points[0].serve_attempt_id is None and facts.rally_contact_ids is None

    fixture.tables["shot_geometry_features"][0]["landing_result"] = "out_long"
    replay = fixture.event(point, 36, "serve_overhead", -1)
    fixture.attribute_to(replay, "A")
    fixture.attempt(point, replay, 2, "in").update(source_kind="match_sequence", serve_number=None)
    assert _read(fixture).attempts[-1]["serve_number"] == 2


@pytest.mark.parametrize(("detail", "missing"), [
    ("partner_net_touch", "tracking_gap"),
    ("partner_net_touch", "self_court_bounce"),
    ("failed_to_clear_no_net", "tracking_gap"),
])
def test_other_without_shot_failure_cannot_charge_the_last_hitter(detail: str, missing: str) -> None:
    fixture = _review(source="human_corrected", cause="other", projected=None)
    [label] = fixture.tables["point_outcome_gt_labels"]
    label.update(deciding_contact_event_id=None, cause_detail=detail)
    fixture.tables["shot_geometry_features"][-1].update(
        landing_source_kind=None, landing_result=None, landing_missing_reason=missing,
    )
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="other")
    assert data.local_points[1].cause == "other" and data.points[0].shots[-1].player == "B1"
    losses = {
        cell.record.subject_id: cell for cell in cells if cell.record.metric_id == "point.terminal_cause_count"
        and cell.record.filters["terminal_cause"] == "other"
    }
    assert losses["B"].record.numerator == 1
    assert losses["B1"].unknown_by_reason == {"loss_player_unresolved": 1}
    assert losses["B1"].record.denominator == 0 and "last_losing_side_contact_hitter" not in _rules(losses["B1"])


@pytest.mark.parametrize("end", [None, 69])
def test_ace_denominator_requires_a_recorded_end_even_when_bounds_can_be_estimated(end: int | None) -> None:
    fixture = _human_serve()
    fixture.tables["points"][0]["end_frame"] = end
    fixture.tables["clips"][0]["metadata_json"]["unlabelable_intervals"] = []
    for policy in (STRICT, BEST):
        data, cells = aggregate_statistics(fixture.tables, input_policy=policy, generation=policy.estimation_mode)
        facts = data.local_points[1]
        assert facts.ace is False and facts.row["end_frame"] == (69 if policy.best_estimate else end)
        [rate] = [c.record for c in cells if c.record.metric_id == "serve.ace_rate" and c.record.subject_id == "A"]
        assert rate.denominator == (0 if end is None else 1)
        route = "receiver_contact_rules_out_ace" if end is None else "reviewed_legal_serve_and_covered_point"
        assert route in rate.filters["confirmation_evidence"]["by_route"]


def test_estimated_return_and_rally_keep_the_gt_that_supplied_the_legal_serve() -> None:
    fixture = _human_serve()
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="legal")
    facts = data.local_points[1]
    assert facts.cause is None and facts.shots[-1].role == "return"
    assert facts.rally_contact_ids == (1, 2)
    label = fixture.tables["point_outcome_gt_labels"][0]
    assert facts.rally_start_gt and facts.rally_start_gt.label_id == label["id"]
    counts = [
        cell for cell in cells if cell.record.metric_id == "rally.contact_count" or (
            cell.record.subject_id == "B" and (cell.record.metric_id == "shot.count" or (
                cell.record.metric_id == "shot.type_share"
                and cell.record.filters["shot_subtype"] == "groundstroke_forehand"
            ))
        )
    ]
    assert len(counts) == 3
    for cell in counts:
        assert cell.record.source_ids["denominator_support_outcome_gt_label_ids"] == [label["id"]]
        proof = cell.record.filters["confirmation_evidence"]
        assert proof["outcome_gt_labels"] == [
            {"label_id": label["id"], "source_kind": "human_corrected", "confidence": "high"}
        ]
        assert "point_contact_order" in _rules(cell)


def test_estimated_legal_delivery_follows_diagonal_receiver_into_player_rates() -> None:
    fixture = _review()
    fixture.tables["shot_attributions"][0].update(player_identity_map_id=1, team_pair_assignment_id=1)
    fixture.tables["serve_attempts"][0]["result"] = "fault"
    point = fixture.tables["points"][0]
    second = fixture.event(point, 36, "serve_overhead", -1)
    fixture.attribute_to(second, "A")
    fixture.attempt(point, second, 2, "unknown")["source_kind"] = "match_sequence"
    fixture.geometry(second, landing_source_kind="observed", landing_result="in", landing_missing_reason=None,
                     quality_json={"landing_region": "service_box"})
    for row, xy in zip(fixture.tables["player_identity_maps"], ((-3, -11), (4, -5), (-2, 8), (1, 10)), strict=True):
        row["evidence_json"]["serve_root_xy_m"] = {"36": xy}
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="receiver")
    assert data.local_points[1].receiver_player == "B2"
    rates = {c.record.subject_id: c for c in cells if c.record.metric_id == "return.point_win_rate"}
    assert rates["B2"].record.denominator == 1 and rates["B1"].record.excluded_by_reason == {"other_player": 1}
    for player in ("B1", "B2"):
        assert {"diagonal_to_server", "service_box_geometry"} <= _rules(rates[player])
    assert "service_box_geometry" not in _rules(rates["B"])


def test_renumbering_includes_only_the_inactive_interval_of_the_earlier_serve() -> None:
    fixture = _review()
    [point] = fixture.tables["points"]
    fixture.tables["clips"][0]["metadata_json"]["inactive_ball_intervals"] = [[17, 20], [22, 24], [55, 58]]
    fixture.event(point, 23, "bounce", kind="bounce")
    second = fixture.event(point, 36, "serve_overhead", -1)
    fixture.attribute_to(second, "A")
    fixture.attempt(point, second, 2, "in").update(source_kind="match_sequence", serve_number=None)
    fixture.event(point, 56, "serve_overhead", -1)
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="renumber")
    assert data.points[0].attempts[0]["serve_number"] == 1
    [first] = [c for c in cells if c.record.metric_id == "serve.first_in_rate" and c.record.subject_id == "A"]
    proof = first.record.filters["confirmation_evidence"]["estimated_inputs"]
    assert "clip_serve_order" in _rules(first)
    assert [(i["field"], i["value"]) for i in proof if i["reason"] == "no_active_ball"] == [
        ("inactive_ball_intervals/0", [17, 20])
    ]
