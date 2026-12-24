"""A tied score path has to produce one coherent set of statistics."""

from dataclasses import replace

import pytest

from src.tennis_scene.analytics.facts.context import Projection
from src.tennis_scene.analytics.facts.contracts import FactRecord, SourceKind
from src.tennis_scene.analytics.facts.readings import confirmed_facts
from src.tennis_scene.analytics.facts.shot_outcomes import project_shot_outcomes
from src.tennis_scene.analytics.facts.statistics_reading import practical_sources
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from src.tennis_scene.analytics.shot_outcomes import shot_analysis_outcome
from src.tennis_scene.analytics.statistics import aggregate_statistics
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_cells import Cell
from src.tennis_scene.analytics.statistics_endings import estimate_endings
from src.tennis_scene.analytics.statistics_inputs import Contact, statistics_input
from src.tennis_scene.analytics.statistics_play import PlayGeometry
from tests.support.tennis_scene.analytics_statistics import MatchFixture


def _project_outcome(fixture: MatchFixture, contact: Contact) -> FactRecord:
    projection = Projection(fixture.tables)
    project_shot_outcomes(projection, [contact], {})
    record: FactRecord
    [record] = projection.records.values()
    return record


def _match() -> MatchFixture:
    fixture = MatchFixture()
    clip = fixture.clip()
    point = fixture.point(
        clip, score_source="match_sequence", score_status="unknown", start_frame=10, end_frame=None,
        winner_team=None,
    )
    serve = fixture.event(point, 10, "serve_overhead", -1)
    fixture.attempt(point, serve, 1, "in")["source_kind"] = "match_sequence"
    fixture.attribute_to(serve, "A")
    fixture.geometry(serve)
    facts = {
        "server_team": "A", "server_side": -1, "winner_team": None, "winner_side": None,
        "server_player": "A1", "receiver_player": "B1", "game_boundary": None,
        "server_pair": None, "winner_pair": None, "terminal_cause": None,
        "score_before": {"games": [0, 0], "points": [3, 1]}, "score_after": None,
    }
    projection = {
        key: {"confirmed": value, "hold_reason": "point_or_value_unobserved" if value is None else None,
              "candidates": []} for key, value in facts.items()
    }
    projection["winner_team"]["candidates"] = ["A", "B"]
    fixture.tables["match_sequence_points"] = [{
        "id": 9, "point_id": point["id"], "clip_id": clip["id"], "projection_key": "event/e1",
        "evidence": {"option_indices": [3, 4]}, "facts": projection,
    }]
    fixture.tables["match_sequence_options"] = []
    fixture.tables["match_sequence_transitions"] = []
    for index, team, after, cause in (
        (4, "B", {"games": [0, 0], "points": [3, 2]}, None),
        (3, "A", {"games": [1, 0], "points": [0, 0]}, "unreturned"),
    ):
        option = fixture.add(
            "match_sequence_options", clip_id=clip["id"], status="supported", option_index=index,
            evidence={"point": True, "source_event_ids": ["e1", "e2"], "serves": [
                {"attempt": {"serve_number": 1, "result": "in", "source_event_id": "e1"}},
            ]},
        )
        fixture.add(
            "match_sequence_transitions", clip_id=clip["id"], option_id=option["id"],
            start_layer=0, stop_layer=1, before_state=0, after_state=index,
            facts={**facts, "winner_team": team, "winner_side": -1 if team == "A" else 1,
                   "score_after": after, "game_boundary": team == "A", "terminal_cause": cause},
            evidence={"cost": {"shared": []}},
        )
    return fixture


def _team(cells: list[Cell], metric: str, team: str = "A", **bins: str) -> Cell:
    [cell] = [
        item for item in cells if item.record.metric_id == metric and item.record.subject_type == "team"
        and item.record.subject_id == team and item.record.filters.get("bins", {}) == bins
        and "landing_result" not in item.record.filters
    ]
    return cell


def test_best_path_binds_point_and_service_rates_without_changing_strict_consensus() -> None:
    fixture = _match()
    policy = InputPolicy.for_mode("annotated_sequence", oracle=False, sequence_identity="match_default")
    before, strict = aggregate_statistics(fixture.tables, input_policy=policy, generation="strict")
    data, cells = aggregate_statistics(
        fixture.tables, input_policy=replace(policy, best_estimate=True), generation="best",
    )
    assert before.points[0].winner is None
    [point] = data.points
    assert point.winner == "A"
    assert point.local[0].cause == "unreturned"
    assert point.local[0].row["score_after_json"] == {"games": [1, 0], "points": [0, 0]}
    service = _team(cells, "serve.point_win_rate").record
    # An inferred result still follows the outcome-dependent confirmation policy.
    key = "score_candidate_outcomes"
    assert service.filters["confirmation_evidence"]["excluded_units"]["1"][key] == ["won"]
    prior = _team(strict, "serve.point_win_rate").record.filters["confirmation_evidence"]
    assert prior["excluded_units"]["1"][key] == ["lost", "won"]
    [winner] = service.filters["confirmation_evidence"]["estimated_inputs"]
    assert winner == {
        "table": "match_sequence_transitions", "row_id": 2, "field": "facts/winner_team",
        "value": "A", "reason": "winner_unknown", "rule": "minimum_rejection_path",
    }
    game = _team(cells, "game.service_win_rate").record
    assert game.filters["confirmation_evidence"]["excluded_units"]["1"][key] == ["won"]
    assert "game_boundaries_unresolved" in {
        item["reason"] for item in game.filters["confirmation_evidence"]["estimated_inputs"]
    }
    assert aggregate_statistics(fixture.tables, input_policy=policy, generation="strict") == (before, strict)


def test_selected_nonclosing_boundary_traces_the_exclusion_even_at_match_end() -> None:
    fixture = _match()
    [projection] = fixture.tables["match_sequence_points"]
    projection["facts"]["game_boundary"].update(candidates=[True, False], hold_reason="multiple_candidates")
    # Only the non-closing path accepts all observations.
    fixture.tables["match_sequence_transitions"][1]["evidence"]["cost"]["rejected"] = 1
    _, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    game = _team(cells, "game.service_win_rate")
    assert game.record.denominator == 0 and not game.unknown_by_reason
    assert game.record.excluded_by_reason == {"outside_played_games": 1}
    inputs = game.record.filters["confirmation_evidence"]["estimated_inputs"]
    assert [item for item in inputs if item["field"] == "facts/game_boundary"] == [{
        "table": "match_sequence_transitions", "row_id": 1, "field": "facts/game_boundary",
        "value": False, "reason": "game_boundaries_unresolved", "rule": "minimum_rejection_path",
    }]
    assert "game_boundaries_unresolved" not in _reasons(_team(cells, "serve.point_win_rate"))


def test_path_uses_only_selected_in_point_annotations_and_traces_absence() -> None:
    fixture = _match()
    [point] = fixture.tables["points"]
    reply = fixture.event(point, 45, "volley_forehand", 1, provenance_json={"annotation_in_point": True})
    fixture.attribute_to(reply, "B")
    fixture.geometry(reply, bins_json={"contact_height": "2.0-2.5m"})
    reply.update(point_id=None, in_point=False)
    fixture.event(point, 95, "volley_forehand", 1, point_id=None, in_point=False, adopted=False,
                  statistical_eligible=False, provenance_json={"annotation_in_point": False})
    policy = InputPolicy.for_mode("annotated_sequence", oracle=False, sequence_identity="match_default")
    _, strict = aggregate_statistics(fixture.tables, input_policy=policy, generation="strict")
    data, best = aggregate_statistics(fixture.tables, input_policy=replace(policy, best_estimate=True), generation="best")
    assert [shot.id for shot in data.points[0].shots] == [1, 2]
    assert data.contacts[-1].exclusion == "excluded_by_annotation"
    assert not data.orphan_shot_groups
    cell = _team(best, "shot.count", "B").record
    assert cell.value == 1
    assert "point_assignment_unknown" in {
        item["reason"] for item in cell.filters["confirmation_evidence"]["estimated_inputs"]
    }
    metric = "conditional.point_win_rate"
    assert "point_assignment_unknown" in _team(strict, metric, contact_height="1.0-1.5m").unknown_by_reason
    excluded = _team(best, metric, contact_height="2.0-2.5m")
    assert not excluded.unknown_by_reason
    inputs: list[Row] = excluded.record.filters["confirmation_evidence"]["estimated_inputs"]
    assert [(item["reason"], item["value"]) for item in inputs if item["field"] == "contact_bounds"] == [
        ("point_contact_bounds_unconfirmed", [10, 45]),
    ]
    assert [(item["reason"], item["value"]) for item in inputs if item["field"] == "outside_point_shot_ids"] == [
        ("point_assignment_unknown", [3]),
    ]
    assert all(item["field"] != "outside_point_shot_ids"
               for item in cell.filters["confirmation_evidence"]["estimated_inputs"])


def _open_serve() -> MatchFixture:
    fixture = _match()
    [attempt] = fixture.tables["serve_attempts"]
    attempt.update(result="unknown", serve_number=None)
    for option in fixture.tables["match_sequence_options"]:
        option["evidence"]["serves"][0]["attempt"].update(result="unknown", serve_number=None)
    for edge in fixture.tables["match_sequence_transitions"]:
        edge["facts"].update(terminal_cause=None, server_player=None)
    [event] = fixture.tables["ball_events"]
    fixture.tables["shot_geometry_features"].clear()
    fixture.geometry(event, landing_result="in", landing_source_kind="observed",
                     quality_json={"landing_region": "service_box"}, landing_missing_reason=None)
    return fixture


def _reasons(cell: Cell) -> set[str]:
    return {item["reason"] for item in cell.record.filters["confirmation_evidence"]["estimated_inputs"]}


BEST = InputPolicy.for_mode("annotated_sequence", oracle=False, sequence_identity="match_default", best_estimate=True)


def test_serve_geometry_and_order_are_shared_by_points_and_sequence_rates() -> None:
    fixture = _open_serve()
    fixture.mappings(fixture.tables["clips"][0])
    fixture.tables["match_sequence_points"][0]["facts"]["server_player"]["confirmed"] = None
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    [point] = data.points
    [attempt] = point.attempts
    assert (attempt["serve_number"], attempt["result"]) == (1, "in")
    assert _team(cells, "serve.ace_count").record.value == 1
    assert _team(cells, "serve.double_fault_count").record.value == 0
    assert {"ace_status_unknown", "serve_result_unresolved"} <= _reasons(_team(cells, "serve.ace_count"))
    assert "double_fault_status_unknown" in _reasons(_team(cells, "serve.double_fault_count"))
    [player] = [
        cell for cell in cells if cell.record.metric_id == "serve.first_in_rate"
        and cell.record.subject_type == "player" and cell.record.subject_id == "A1"
    ]
    assert not player.unknown_by_reason
    assert {"sequence_service_attribution_unknown", "server_player_unknown", "serve_number_or_result_unknown",
            "serve_number_unknown", "serve_result_unresolved"} <= _reasons(player)
    assert player.record.filters["confirmation_evidence"]["excluded_units"]["1"]["score_candidate_outcomes"] == ["won"]
    assert fixture.tables["serve_attempts"][0]["result"] == "unknown"


def test_sequence_shares_estimated_landing_evidence_with_service_and_terminal_metrics() -> None:
    fixture = _open_serve()
    [point] = fixture.tables["points"]
    [serve] = fixture.tables["shot_geometry_features"]
    serve.update(landing_result="uncertain",
                 quality_json={"landing_region": "service_box", "line_call_nominal": "in"})
    last = fixture.event(point, 40, "groundstroke_forehand", 1)
    fixture.attribute_to(last, "B")
    fixture.geometry(last, landing_source_kind="observed", landing_result="uncertain", landing_missing_reason=None,
                     quality_json={"landing_region": "opponent_half", "line_call_nominal": "out_wide"})
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    assert [shot.immediate for shot in data.contacts] == ["in", "out_wide"]
    assert data.local_points[1].cause == "out_wide"
    service = _team(cells, "serve.first_in_rate")
    assert not service.unknown_by_reason
    assert {"geometry_line_call_uncertain", "serve_result_unresolved"} <= _reasons(service)
    assert {"geometry_line_call_uncertain", "point_or_value_unobserved"} <= _reasons(_loss(cells, "out_wide"))
    assert _team(cells, "shot.miss_rate", "B", stroke="forehand").record.value == 1
    assert serve["landing_result"] == "uncertain"


def test_inactive_bounce_cannot_supply_a_sequence_service_result() -> None:
    fixture = _open_serve()
    [clip] = fixture.tables["clips"]
    clip["metadata_json"]["inactive_ball_intervals"] = [[31, 33]]
    [point] = fixture.tables["points"]
    fixture.event(point, 31, "bounce", kind="bounce")
    [row] = fixture.tables["shot_geometry_features"]
    row["first_bounce_frame"] = 31
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    [shot] = data.contacts
    assert shot.immediate is None and data.points[0].attempts[0]["result"] == "unknown"
    assert shot.geometry is not None and shot.geometry["landing_missing_reason"] == "no_active_ball"
    assert _team(cells, "serve.first_in_rate").unknown_by_reason == {"serve_number_or_result_unknown": 1}
    assert row["landing_result"] == "in"


def test_opponent_reply_counts_as_in_for_sequence_error_rates_only_in_best_mode() -> None:
    fixture = _open_serve()
    [point] = fixture.tables["points"]
    shot = fixture.event(point, 30, "groundstroke_forehand", 1)
    reply = fixture.event(point, 52, "volley_backhand", -1)
    fixture.attribute_to(shot, "B")
    fixture.attribute_to(reply, "A")
    fixture.geometry(shot, landing_result="out_long", landing_source_kind="observed", landing_missing_reason=None,
                     quality_json={"landing_region": "opponent_half"})
    _, strict = aggregate_statistics(fixture.tables, input_policy=replace(BEST, best_estimate=False), generation="strict")
    reason = "geometry_conflicts_with_shot_outcome"
    assert _team(strict, "shot.miss_rate", "B", stroke="forehand").unknown_by_reason == {reason: 1}
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    received = data.contacts[1]
    assert received.landing_call is None and received.estimated_line is None
    assert received.disputed_landing and received.evidence_ids == (reply["id"],)
    assert shot_analysis_outcome(received).result == "legal"
    [conditional] = [
        c for c in cells if c.record.metric_id == "conditional.shot_error_rate"
        and c.record.subject_type == "team" and c.record.subject_id == "B"
        and c.record.filters["shot_role"] == "return" and c.record.filters["bins"] == {"contact_height": "1.0-1.5m"}
    ]
    for cell in (conditional, _team(cells, "shot.terminal_error_rate", "B"),
                 _team(cells, "shot.miss_rate", "B", stroke="forehand")):
        assert (cell.record.numerator, cell.record.denominator, cell.record.value) == (0, 1, 0.0)
        assert reason in _reasons(cell) and not cell.unknown_by_reason


@pytest.mark.parametrize("number_source", ["match_sequence", "point_rule"])
def test_returned_first_serve_overrules_geometric_fault_and_excludes_its_course(number_source: str) -> None:
    fixture = _open_serve()
    [point] = fixture.tables["points"]
    fixture.tables["serve_attempts"][0].update(serve_number=1, source_kind=number_source)
    [serve] = fixture.tables["shot_geometry_features"]
    serve.update(
        landing_result="uncertain", quality_json={"landing_region": "service_box", "line_call_nominal": "out_long"},
        bins_json={"contact_height": "1.0-1.5m", "landing_depth": "out-long"},
    )
    reply = fixture.event(point, 35, "groundstroke_backhand", 1)
    fixture.attribute_to(reply, "B")
    fixture.geometry(reply, landing_result="out_wide", landing_source_kind="observed",
                     quality_json={"landing_region": "opponent_half"}, landing_missing_reason=None)
    reason = "geometry_conflicts_with_shot_outcome"
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    first = data.contacts[0]
    assert first.landing_call is None and first.disputed_landing
    assert first.immediate == data.points[0].attempts[0]["result"] == "in"
    assert first.evidence_ids == (reply["id"],)
    assert data.local_points[1].double_fault is False
    double_faults = _team(cells, "serve.double_fault_count")
    assert (double_faults.record.value, double_faults.record.denominator) == (0, 1)
    assert not _team(cells, "serve.double_fault_rate").unknown_by_reason
    assert {reason, "double_fault_status_unknown", "geometry_line_call_uncertain"} <= _reasons(double_faults)
    first_in = _team(cells, "serve.first_in_rate")
    proof = first_in.record.filters["confirmation_evidence"]
    assert proof["excluded_units"]["1"]["score_candidate_outcomes"] == ["won"]
    assert {reason, "serve_result_unresolved"} <= _reasons(first_in)
    [errors] = [
        c for c in cells if c.record.metric_id == "conditional.shot_error_rate"
        and c.record.subject_type == "team" and c.record.subject_id == "A"
        and c.record.filters["shot_role"] == "serve" and c.record.filters["bins"] == {"contact_height": "1.0-1.5m"}
    ]
    if number_source == "point_rule":
        assert (errors.record.value, errors.record.denominator) == (0, 1)
        assert reason in _reasons(errors)
    else:
        # A reply settles the service result but cannot certify the numbering.
        assert errors.record.excluded_by_reason["serve_number_depends_on_own_result"] == 1
    for cell in (
        _team(cells, "serve.course_share", serve_side="deuce", point_outcome="won", serve_course="t"),
        _team(cells, "conditional.landing_geometry_out_rate", landing_depth="out-long"),
    ):
        assert cell.record.denominator == 0 and cell.record.excluded_by_reason[reason] == 1
        assert not cell.unknown_by_reason
        assert any(item["rule"] == "exclude_disputed_landing" for item in
                   cell.record.filters["confirmation_evidence"]["estimated_inputs"])
    assert serve["landing_result"] == "uncertain" and fixture.tables["serve_attempts"][0]["result"] == "unknown"


def test_second_geometric_fault_does_not_create_an_ace_or_return_opportunity() -> None:
    fixture = _open_serve()
    [point] = fixture.tables["points"]
    fixture.tables["serve_attempts"][0]["result"] = "fault"
    second = fixture.event(point, 37, "serve_overhead", -1)
    attempt = fixture.attempt(point, second, 2, "unknown")
    attempt.update(source_kind="match_sequence", serve_number=None)
    fixture.geometry(second, landing_result="out_wide", landing_source_kind="observed",
                     quality_json={"landing_region": "service_box"}, landing_missing_reason=None)
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    assert data.points[0].attempts[1]["serve_number"] == 2
    assert data.local_points[1].cause == "double_fault"
    assert _loss(cells, "double_fault").record.value == 1
    assert "double_fault_status_unknown" in _reasons(_loss(cells, "double_fault"))
    assert _team(cells, "serve.double_fault_count").record.value == 1
    assert _team(cells, "serve.ace_count").record.value == 0
    assert _team(cells, "return.in_play_rate", "B").record.excluded_by_reason == {"double_fault": 1}
    assert [c.record.value for c in cells if c.record.metric_id.startswith("rally.")] == [0, 0]


def test_open_number_uses_clip_order_even_when_one_option_restarts_at_one() -> None:
    fixture = _open_serve()
    [point] = fixture.tables["points"]
    second = fixture.event(point, 45, "serve_overhead", -1)
    fixture.attempt(point, second, 2, "in").update(source_kind="match_sequence", serve_number=None)
    fixture.tables["shot_geometry_features"][0]["landing_result"] = "uncertain"
    for option in fixture.tables["match_sequence_options"]:
        option["evidence"]["serves"].append({
            "attempt": {"source_event_id": "e2", "serve_number": 1, "result": "in"},
        })
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    assert [a["serve_number"] for a in data.points[0].attempts] == [1, 2]
    first = _team(cells, "serve.first_point_win_rate").record
    assert first.excluded_by_reason == {"outside_service_population": 1}
    second_win = _team(cells, "serve.second_point_win_rate").record.filters["confirmation_evidence"]
    assert second_win["excluded_units"]["1"]["score_candidate_outcomes"] == ["won"]
    assert [(item["row_id"], item["value"]) for item in second_win["estimated_inputs"]
            if item["field"] == "sequence_serve_number"] == [(1, 1), (2, 2)]


def test_annotation_order_and_last_shot_do_not_fabricate_a_service_box_call() -> None:
    fixture = _open_serve()
    [point] = fixture.tables["points"]
    [clip] = fixture.tables["clips"]
    clip["metadata_json"]["unlabelable_intervals"] = [{"start": 11, "end": 65}]
    fixture.tables["shot_geometry_features"][0]["landing_result"] = "uncertain"
    reply = fixture.event(point, 31, "volley_forehand", 1)
    last = fixture.event(point, 54, "volley_backhand", -1)
    fixture.attribute_to(reply, "B")
    fixture.attribute_to(last, "A")
    fixture.geometry(last, landing_result="out_long", landing_source_kind="observed",
                     quality_json={"landing_region": "opponent_half"}, landing_missing_reason=None)
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    [bound] = data.points
    assert [(shot.role, shot.immediate) for shot in bound.shots] == [
        ("serve", None), ("return", "legal"), ("rally", "out_long"),
    ]
    assert bound.attempts[0]["result"] == "unknown"
    assert bound.local[0].double_fault is None
    assert bound.local[0].return_in_play is True
    assert bound.local[0].ace is False
    assert (bound.rally_contact_ids, bound.rally_completed_ids) == ((1, 2, 3), (1, 2))
    assert {"legal_serve_unknown", "return_result_unknown"} <= _reasons(_team(cells, "return.in_play_rate", "B"))
    assert "rally_boundaries_or_contacts_unknown" in _reasons(
        next(c for c in cells if c.record.metric_id == "rally.completed_shot_count")
    )
    assert "unreturned_shot_unknown" in _reasons(_team(cells, "shot.unreturned_point_count"))
    assert _team(cells, "shot.terminal_error_rate").record.value == 1
    assert "immediate_result_unknown" in _reasons(_team(cells, "shot.terminal_error_rate"))
    assert "shot_role_unknown" in _reasons(_team(cells, "shot.count", "B"))


def test_first_contact_supplies_server_and_last_contact_resolves_competing_shot_holds() -> None:
    fixture = _match()
    [point] = fixture.tables["points"]
    fixture.mappings(fixture.tables["clips"][0])
    point["server_team"] = None
    fixture.tables["match_sequence_points"][0]["facts"]["server_team"]["confirmed"] = None
    for edge in fixture.tables["match_sequence_transitions"]:
        edge["facts"]["server_team"] = "B"
    fixture.tables["shot_geometry_features"][0]["bins_json"] = {}
    missing = fixture.event(point, 29, "volley_forehand", 1)
    fixture.geometry(missing)
    last = fixture.event(point, 51, "volley_backhand", 1)
    fixture.attribute_to(last, "B")
    fixture.geometry(last)
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    assert data.points[0].server == "A"
    assert "server_unknown" in _reasons(_team(cells, "serve.ace_count"))
    for metric, side, outcome in (
        ("serve.point_win_rate", "A", "won"), ("return.point_win_rate", "B", "lost"),
        ("game.service_win_rate", "A", "won"),
    ):
        proof = _team(cells, metric, side).record.filters["confirmation_evidence"]
        assert proof["excluded_units"]["1"]["score_candidate_outcomes"] == [outcome]
        assert any(i["reason"] == "server_unknown" and i["value"] == "A" for i in proof["estimated_inputs"])
    assert all(edge["facts"]["server_team"] == "B" for edge in fixture.tables["match_sequence_transitions"])
    conditional = _team(cells, "conditional.point_win_rate", contact_height="1.0-1.5m")
    assert not conditional.unknown_by_reason
    assert "multiple_unresolved_shots" in _reasons(conditional)
    [loss] = [
        item for item in cells if item.record.metric_id == "point.terminal_cause_count"
        and item.record.subject_type == "player" and item.record.subject_id == "B1"
        and item.record.filters["terminal_cause"] == "unreturned"
    ]
    assert loss.record.value == 1
    assert {"winner_unknown", "point_or_value_unobserved", "loss_player_unresolved"} <= _reasons(loss)


def test_winning_last_hitter_cannot_be_charged_with_an_unreturned_loss() -> None:
    fixture = _match()
    fixture.mappings(fixture.tables["clips"][0])
    point = fixture.tables["points"][0]
    last = fixture.event(point, 41, "volley_backhand", -1)
    fixture.attribute_to(last, "A")
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    assert data.points[0].winner == "A" and data.local_points[1].cause == "unreturned"
    [loss] = [
        cell for cell in cells if cell.record.metric_id == "point.terminal_cause_count"
        and cell.record.subject_type == "player" and cell.record.subject_id == "A1"
        and cell.record.filters["terminal_cause"] == "unreturned"
    ]
    assert loss.record.denominator == 0 and loss.unknown_by_reason == {"loss_player_unresolved": 1}


def _loss(cells: list[Cell], cause: str) -> Cell:
    [cell] = [
        item for item in cells if item.record.metric_id == "point.terminal_cause_count"
        and item.record.subject_type == "team" and item.record.subject_id == "B"
        and item.record.filters["terminal_cause"] == cause
    ]
    return cell


def test_ending_uses_strongest_hypothesis_on_selected_winners_end() -> None:
    fixture = _open_serve()
    fixture.tables["match_sequence_options"][1]["evidence"]["local_outcome"] = {
        "decision": {"hypotheses": [
            {"winner_side": 1, "terminal_cause": "out_long", "weight": 0.99},
            {"winner_side": -1, "terminal_cause": "unknown", "weight": 0.95},
            {"winner_side": -1, "terminal_cause": "unreturned", "weight": 0.2},
            {"winner_side": -1, "terminal_cause": "out_wide", "weight": 0.7},
        ]},
    }
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    assert data.points[0].local[0].cause == "out_wide"
    loss = _loss(cells, "out_wide")
    assert loss.record.value == 1
    [entry] = [
        item for item in loss.record.filters["confirmation_evidence"]["estimated_inputs"]
        if item["reason"] == "point_or_value_unobserved"
    ]
    assert (entry["rule"], entry["field"], entry["value"]) == (
        "winner_consistent_local_hypothesis", "evidence/local_outcome/decision/hypotheses/3/terminal_cause", "out_wide",
    )


@pytest.mark.parametrize(("side", "line", "expected"), [
    (-1, "out_wide", "unreturned"), (1, "out_both", "out_both"), (1, "in", "other"),
])
def test_last_contact_uses_selected_winner_before_the_line_call(side: int, line: str, expected: str) -> None:
    fixture = _open_serve()
    fixture.tables["match_sequence_options"][1]["evidence"]["local_outcome"] = {
        "decision": {"hypotheses": [{"winner_side": 1, "terminal_cause": "net_error", "weight": 1.0}]},
    }
    [point] = fixture.tables["points"]
    last = fixture.event(point, 30, "groundstroke_forehand", side)
    fixture.geometry(last, landing_result=line, landing_source_kind="observed", landing_missing_reason=None,
                     quality_json={"landing_region": "opponent_half"})
    fixture.event(point, 32, "volley_forehand", -side, adopted=False, statistical_eligible=False)
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    assert data.local_points[1].cause == expected
    assert data.local_points[1].terminal_shot_id == last["id"]
    loss = _loss(cells, expected)
    assert loss.record.value == 1
    assert any(item["rule"] == "winner_and_last_contact" and item["row_id"] == last["id"]
               for item in loss.record.filters["confirmation_evidence"]["estimated_inputs"])


def test_no_contact_uses_whole_match_mode_for_same_winning_role() -> None:
    fixture = _open_serve()
    data, _ = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    [bound] = data.points
    assert bound.selected is not None
    template = bound.local[0]
    points = [
        replace(template, row={**template.row, "id": key}, winner=winner, server=server,
                shots=(), cause=cause, play_inputs={})
        for key, (winner, server, cause) in enumerate((
            ("B", "B", None), ("A", "B", "out_long"), ("B", "A", "out_long"),
            ("A", "B", "out_long"), ("A", "A", "net_error"), ("B", "B", "out_wide"), ("A", "A", "out_wide"),
        ), start=1)
    ]
    picks = {point.id: bound.selected for point in points}
    assert estimate_endings(points[:1], picks, PlayGeometry())[1].cause is None
    result = estimate_endings(points, picks, PlayGeometry())[1]
    assert result.cause == "out_wide"
    assert result.play_inputs["terminal_cause"][0].rule == "match_mode_by_server_win"


@pytest.mark.parametrize(("reason", "failure", "net_rate"), [
    ("net_stopped", "net_error", 1), ("self_court_bounce", "other", 0),
])
def test_unlanded_failures_count_in_shot_rates_only(reason: str, failure: str, net_rate: int) -> None:
    fixture = _open_serve()
    [point] = fixture.tables["points"]
    last = fixture.event(point, 40, "groundstroke_forehand", 1)
    fixture.attribute_to(last, "B")
    fixture.geometry(last, landing_result="not_applicable", landing_missing_reason=reason,
                     quality_json={"landing_region": "opponent_half"})
    fixture.tables["shot_geometry_features"][0]["bins_json"] = {"landing_lane": "left"}
    strict = replace(BEST, best_estimate=False)
    before, _ = aggregate_statistics(fixture.tables, input_policy=strict, generation="strict")
    assert before.local_points[1].cause is None
    assert before.contacts[-1].immediate is None
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    assert data.contacts[-1].immediate == failure
    outcome = shot_analysis_outcome(data.contacts[-1])
    assert outcome.result == failure
    assert _project_outcome(fixture, data.contacts[-1]).value == failure
    assert outcome.kind == "reference" and outcome.hold_reason is None
    assert data.local_points[1].cause == failure
    assert data.points[0].rally_completed_ids == (1,)
    for metric, expected in (("shot.miss_rate", 1), ("shot.net_error_rate", net_rate), ("shot.out_long_rate", 0)):
        cell = _team(cells, metric, "B", stroke="forehand")
        assert (cell.record.value, cell.record.denominator) == (expected, 1)
        assert "immediate_result_unknown" in _reasons(cell)
    assert _team(cells, "shot.terminal_error_rate", "B").record.value == 1
    landing = _team(cells, "conditional.landing_geometry_out_rate", "B", landing_lane="left")
    assert not landing.unknown_by_reason and landing.record.excluded_by_reason[reason] == 1


@pytest.mark.parametrize(("reason", "failure"), [("net_stopped", "net_error"), ("self_court_bounce", "other")])
@pytest.mark.parametrize("across_the_net", [False, True])
def test_only_a_contact_across_the_net_overrules_an_observed_failure(
    reason: str, failure: str, across_the_net: bool,
) -> None:
    fixture = _open_serve()
    [point] = fixture.tables["points"]
    failed = fixture.event(point, 40, "groundstroke_forehand", 1)
    fixture.attribute_to(failed, "B")
    fixture.geometry(failed, landing_result="not_applicable", landing_missing_reason=reason,
                     quality_json={"landing_region": "opponent_half"})
    following = fixture.event(point, 55, "volley_forehand", -1 if across_the_net else 1)
    fixture.attribute_to(following, "A" if across_the_net else "B")
    data, _ = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    [shot] = [contact for contact in data.contacts if contact.id == failed["id"]]
    assert shot.immediate == ("legal" if across_the_net else failure)


@pytest.mark.parametrize(("x", "expected"), [(-1.35, "in"), (1.35, "fault")])
def test_serve_uses_first_adopted_bounce_without_changing_geometry(x: float, expected: str) -> None:
    fixture = _open_serve()
    [point] = fixture.tables["points"]
    [clip] = fixture.tables["clips"]
    [serve] = fixture.tables["ball_events"]
    serve["court_side"] = 1
    [geometry] = fixture.tables["shot_geometry_features"]
    for edge in fixture.tables["match_sequence_transitions"]:
        edge["facts"]["score_before"] = {"games": [0, 0], "points": [3, 0]}
    geometry.update(profile_id=8, contact_x_m=2.0, landing_source_kind=None, landing_result="not_applicable",
                    landing_missing_reason="bounce_outside_point",
                    quality_json={"landing_region": "service_box", "contact_x_side": -1,
                                  "contact": {"position_source_kind": "observed"}})
    fixture.tables["court_net_profiles"] = [{"id": 8, **SOFT_TENNIS_STANDARD.to_record()}]
    fixture.event(point, 12, None, kind="bounce", in_point=False, point_id=None, adopted=False,
                  statistical_eligible=False)
    bounce = fixture.event(point, 20, "bounce", kind="bounce")
    next_bounce = fixture.event(point, 25, "bounce", kind="bounce")
    clip["metadata_json"]["adopted_bounce_positions"] = {
        "e3": {"frame": 20, "xyz_m": [x, -4.2, 0.15], "source": "observed"},
        "e4": {"frame": 25, "xyz_m": [-x, -4.1, 0.15], "source": "observed"},
    }
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    [shot] = data.contacts
    assert shot.immediate == expected
    assert shot.evidence_ids == (bounce["id"],)
    assert shot.immediate_estimates[0].rule == "first_adopted_bounce_geometry"
    assert not _team(cells, "serve.first_in_rate").unknown_by_reason
    if expected == "in":
        course = _team(cells, "serve.course_share", serve_side="ad", point_outcome="won", serve_course="t")
        assert course.record.value == 1
        assert "bounce_outside_point" in _reasons(course)
        assert course.record.filters["confirmation_evidence"]["winner_source"] == "match_sequence"
    assert geometry["landing_result"] == "not_applicable"
    assert fixture.tables["serve_attempts"][0]["result"] == "unknown"
    positions = clip["metadata_json"].pop("adopted_bounce_positions")
    with pytest.raises(ValueError, match="Reingest"):
        statistics_input(fixture.tables, input_policy=BEST)
    clip["metadata_json"]["adopted_bounce_positions"] = positions
    bounce["kind"] = "shot"
    rebound = statistics_input(fixture.tables, input_policy=BEST)
    assert rebound.contacts[0].immediate is None
    bounce["kind"] = "bounce"
    clip["metadata_json"]["inactive_ball_intervals"] = [[20, 21]]
    [active] = statistics_input(fixture.tables, input_policy=BEST).contacts
    assert active.evidence_ids == (next_bounce["id"],)
    assert active.immediate == ("fault" if expected == "in" else "in")
    # Conversely the excluded bounce itself can disappear from active events.
    geometry["quality_json"]["first_bounce_evidence"] = {"original_frame": 12}
    clip["metadata_json"]["inactive_ball_intervals"] = [[12, 13]]
    live, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="first-inactive")
    [recovered] = live.contacts
    assert recovered.immediate == expected and recovered.evidence_ids == (bounce["id"],)
    course = _team(cells, "serve.course_share", serve_side="ad", point_outcome="won", serve_course="t")
    assert course.record.denominator == 1 and not course.unknown_by_reason
    assert {"bounce_outside_point", "no_active_ball"} <= _reasons(course)
    assert "no_active_ball" in {item.reason for item in active.immediate_estimates}


@pytest.mark.parametrize(("call", "expected"), [("in", 0), ("out_long", 1)])
def test_geometric_serve_calls_use_the_same_line_policy_and_override_stale_options(call: str, expected: int) -> None:
    fixture = _open_serve()
    [row] = fixture.tables["shot_geometry_features"]
    row.update(landing_result=call, bins_json={"landing_lane": "left"})
    fixture.tables["ball_events"][0]["status"] = "probable"
    stale = "in" if expected else "fault"
    option = fixture.tables["match_sequence_options"][1]["evidence"]["serves"][0]["attempt"]
    option["result"] = stale
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    line = _team(cells, "conditional.landing_out_rate", landing_lane="left")
    assert (line.record.denominator, line.record.value) == (1, expected)
    assert line.record.filters["confirmation_evidence"]["by_route"]["geometry_line_call_candidate"]["adopted"] == 1
    first = _team(cells, "serve.first_in_rate")
    proof = first.record.filters["confirmation_evidence"]
    assert proof["excluded_units"]["1"]["score_candidate_outcomes"] == ["lost" if expected else "won"]
    assert {"contact_not_certain", "serve_result_unresolved"} <= _reasons(first)
    assert data.contacts[0].immediate == ("fault" if expected else "in")
    assert option["result"] == stale


def test_inactive_result_event_cannot_restore_a_candidate_serve_call() -> None:
    fixture = _open_serve()
    fixture.tables["clips"][0]["metadata_json"]["inactive_ball_intervals"] = [[21, 22]]
    [point] = fixture.tables["points"]
    fixture.event(point, 21, "bounce", kind="bounce")
    fixture.tables["shot_geometry_features"][0]["first_bounce_frame"] = 21
    option = fixture.tables["match_sequence_options"][1]["evidence"]["serves"][0]["attempt"]
    option.update(result="in", outcome_event_id="e2")
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    assert data.contacts[0].immediate is None
    first = _team(cells, "serve.first_in_rate")
    assert first.unknown_by_reason == {"serve_number_or_result_unknown": 1}
    assert "no_active_ball" in _reasons(first)
    assert option["result"] == "in"

    # A fresh decision from a separate live measurement can replace the rejected call.
    fixture.tables["shot_geometry_features"][0].update(first_bounce_frame=25, landing_result="out_long")
    _, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="live")
    first = _team(cells, "serve.first_in_rate")
    proof = first.record.filters["confirmation_evidence"]
    assert proof["excluded_units"]["1"]["score_candidate_outcomes"] == ["lost"]
    assert {"no_active_ball", "serve_result_unresolved"} <= _reasons(first)


@pytest.mark.parametrize(("result", "source", "practical"), [
    ("in", SourceKind.GEOMETRY_OBSERVED, "observed_landing"),
    ("uncertain", SourceKind.GEOMETRY_ESTIMATED, "estimated_landing"),
    ("tracking_gap", SourceKind.GEOMETRY_ESTIMATED, "estimated_landing"),
])
def test_terminal_return_uses_landing_and_preserves_ledger_source(
    result: str, source: SourceKind, practical: str,
) -> None:
    fixture = _open_serve()
    [point] = fixture.tables["points"]
    returned = fixture.event(point, 40, "groundstroke_forehand", 1)
    fixture.attribute_to(returned, "B")
    if result == "tracking_gap":
        fixture.tables["court_net_profiles"] = [{"id": 8, **SOFT_TENNIS_STANDARD.to_record()}]
        fixture.geometry(
            returned, profile_id=8, landing_result="not_applicable", landing_source_kind=None,
            landing_missing_reason=result, quality_json={
                "landing_region": "opponent_half", "hitter_court_side": 1, "match_format": "doubles",
                "estimation_support": {"bounce": {
                    "frame": 45, "fps": 30, "neighbors": [[44, -1, -5, 0.2], [46, -1, -5.5, 0.3]],
                }},
            },
        )
    else:
        fixture.geometry(returned, landing_result=result, landing_source_kind="observed", landing_missing_reason=None,
                         quality_json={"landing_region": "opponent_half", "line_call_nominal": "in"})
    data, cells = aggregate_statistics(fixture.tables, generation="best", input_policy=BEST)
    shot = data.contacts[-1]
    assert shot.immediate == "legal" and data.local_points[1].return_in_play is True
    assert data.local_points[1].rally_completed_ids == (1, 2)
    evidence = _team(cells, "return.in_play_rate", "B").record.filters["confirmation_evidence"]
    assert any(e["rule"] == "terminal_return_result" and e["value"] is True for e in evidence["estimated_inputs"])
    record = _project_outcome(fixture, shot)
    assert record.source.kind == source and record.metadata is not None
    assert record.metadata["evidence_geometry_ids"] == [2]
    [entry] = confirmed_facts([record])
    assert practical_sources(entry) == (practical,)


@pytest.mark.parametrize("with_hypothesis", [False, True])
def test_unmeasured_last_shot_waits_for_end_evidence_before_counting_completions(with_hypothesis: bool) -> None:
    fixture = _open_serve()
    [point] = fixture.tables["points"]
    last = fixture.event(point, 32, "volley_backhand", 1)
    fixture.attribute_to(last, "B")
    if with_hypothesis:
        fixture.tables["match_sequence_options"][1]["evidence"]["local_outcome"] = {
            "decision": {"hypotheses": [{"winner_side": -1, "terminal_cause": "net_error", "weight": 1.0}]},
        }
    data, cells = aggregate_statistics(fixture.tables, generation="best", input_policy=BEST)
    assert data.points[0].rally_contact_ids == (1, 2)
    completed = next(c for c in cells if c.record.metric_id == "rally.completed_shot_count")
    if with_hypothesis:
        assert data.points[0].rally_completed_ids == (1,) and completed.record.value == 1
        assert "point_or_value_unobserved" in _reasons(completed)
    else:
        assert data.points[0].rally_completed_ids is None
        assert completed.unknown_by_reason == {"rally_boundaries_or_contacts_unknown": 1}


def test_inactive_terminal_landing_skips_the_strongest_hypothesis() -> None:
    fixture = _open_serve()
    fixture.tables["clips"][0]["metadata_json"]["inactive_ball_intervals"] = [[31, 33]]
    [point] = fixture.tables["points"]
    fixture.event(point, 31, "bounce", kind="bounce")
    fixture.tables["match_sequence_options"][1]["evidence"]["local_outcome"] = {
        "decision": {"hypotheses": [
            {"winner_side": -1, "terminal_cause": "out_wide", "weight": 1.0, "observations": ["terminal_landing:e2"]},
            {"winner_side": -1, "terminal_cause": "net_error", "weight": 0.5},
        ]},
    }
    data, cells = aggregate_statistics(fixture.tables, generation="best", input_policy=BEST)
    assert data.local_points[1].cause == "net_error"
    assert "no_active_ball" in _reasons(_loss(cells, "net_error"))
    assert _loss(cells, "out_wide").record.value == 0


@pytest.mark.parametrize("cause", ["net_error", "double_fault"])
def test_path_ending_traces_dependent_service_decisions(cause: str) -> None:
    fixture = _open_serve()
    fixture.tables["match_sequence_transitions"][1]["facts"]["terminal_cause"] = cause
    data, cells = aggregate_statistics(fixture.tables, generation="best", input_policy=BEST)
    assert data.local_points[1].double_fault == (cause == "double_fault")
    for metric in ("serve.ace_count", "serve.double_fault_count", "return.in_play_rate"):
        cell = _team(cells, metric, "B" if metric.startswith("return") else "A")
        assert any(i["field"] == "facts/terminal_cause" and i["value"] == cause and i["rule"] == "minimum_rejection_path"
                   for i in cell.record.filters["confirmation_evidence"]["estimated_inputs"])
    assert "point_or_value_unobserved" not in _reasons(_team(cells, "serve.point_win_rate"))


def test_reply_after_gap_uses_estimated_opposing_team_in_misses_and_landing_exclusions() -> None:
    fixture = _open_serve()
    [point] = fixture.tables["points"]
    [clip] = fixture.tables["clips"]
    fixture.mappings(clip)
    clip["metadata_json"]["unlabelable_intervals"] = [{"start": 32, "end": 39}]
    target = fixture.event(point, 30, "groundstroke_forehand", 1)
    fixture.attribute_to(target, "B")
    fixture.geometry(target, landing_result="out_long", landing_source_kind="observed", landing_missing_reason=None,
                     quality_json={"landing_region": "opponent_half"}, bins_json={"landing_lane": "left"})
    reply = fixture.event(point, 44, "volley_backhand", 0)
    fixture.attribution(reply, global_player_id="A1", pair_missing_reason="court_pair_unresolved",
                        scoring_team_missing_reason="court_pair_unresolved")
    data, cells = aggregate_statistics(fixture.tables, generation="best", input_policy=BEST)
    assert data.contacts[1].disputed_landing
    for cell in (_team(cells, "shot.miss_rate", "B", stroke="forehand"),
                 _team(cells, "conditional.landing_out_rate", "B", landing_lane="left")):
        inputs = cell.record.filters["confirmation_evidence"]["estimated_inputs"]
        assert any(i["row_id"] == reply["id"] and i["rule"] == "nearest_player_pair" for i in inputs)
        assert any(i["rule"] == "prefer_opponent_reply" for i in inputs)
