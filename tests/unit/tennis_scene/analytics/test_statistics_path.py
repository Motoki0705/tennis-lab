"""A tied score path has to produce one coherent set of statistics."""

from dataclasses import replace

from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.statistics import Cell, aggregate_statistics
from src.tennis_scene.analytics.statistics_attribution import Row
from tests.support.tennis_scene.analytics_statistics import MatchFixture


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
    assert {"sequence_service_attribution_unknown", "serve_number_or_result_unknown",
            "serve_number_unknown", "serve_result_unresolved"} <= _reasons(player)
    assert player.record.filters["confirmation_evidence"]["excluded_units"]["1"]["score_candidate_outcomes"] == ["won"]
    assert fixture.tables["serve_attempts"][0]["result"] == "unknown"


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
    fixture.tables["shot_geometry_features"][0]["bins_json"] = {}
    missing = fixture.event(point, 29, "volley_forehand", 1)
    fixture.geometry(missing)
    last = fixture.event(point, 51, "volley_backhand", 1)
    fixture.attribute_to(last, "B")
    fixture.geometry(last)
    data, cells = aggregate_statistics(fixture.tables, input_policy=BEST, generation="best")
    assert data.points[0].server == "A"
    assert "server_unknown" in _reasons(_team(cells, "serve.ace_count"))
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
