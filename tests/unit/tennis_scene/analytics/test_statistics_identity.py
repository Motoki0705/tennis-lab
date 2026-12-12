"""Read the same held S2/S3 evidence with and without identity estimates."""

from dataclasses import replace

import pytest

from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.statistics import Cell, aggregate_statistics
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_inputs import statistics_input
from src.tennis_scene.analytics.statistics_sequence import SequenceRatePopulation
from src.utils.tennis_rules import ScoringRules
from tests.support.tennis_scene.analytics_statistics import MatchFixture

BEST = InputPolicy.for_mode("gt", best_estimate=True)


def _cell(cells: list[Cell], metric: str, subject: str, **bins: str) -> Cell:
    [cell] = [
        item for item in cells
        if item.record.metric_id == metric and item.record.subject_id == subject
        and item.record.filters.get("bins", {}) == bins
    ]
    return cell


def _proof(cell: Cell) -> dict[str, Row]:
    evidence = cell.record.filters["confirmation_evidence"]
    assert len(evidence["estimated_inputs"]) == evidence["estimated_input_count"]
    return {item["reason"]: item for item in evidence["estimated_inputs"]}


def _roster(fixture: MatchFixture, clip: Row, *, switch: bool = False) -> None:
    fixture.mappings(clip, a_side=1 if switch else -1)
    for index, row in enumerate(fixture.tables["player_identity_maps"][-4:]):
        row["evidence_json"] = {"local_player_index": index}
    for row in fixture.tables["team_pair_assignments"][-2:]:
        row.update(scoring_team=None, resolution_status="unresolved",
                   evidence_json={"scoring_team_missing_reason": "no_confirmed_scoring_anchor"})


def _held_hitter(fixture: MatchFixture, event: Row, *, score: float | None = 0.87) -> None:
    hitter = fixture.add(
        "shot_hitter_estimates", ball_event_id=event["id"],
        candidates_json=[
            {"score": 0.31 if score is not None else None, "local_player_index": 1, "local_player_id": 12},
            {"score": score, "local_player_index": 2, "local_player_id": 21, "contact": {"landmark": "root"}},
        ],
    )
    fixture.attribution(
        event, hitter_estimate_id=hitter["id"], identity_missing_reason="hitter_unresolved",
        pair_missing_reason="global_identity_unresolved", scoring_team_missing_reason="court_pair_unresolved",
    )


def test_first_serve_uses_source_time_and_keeps_the_pair_after_switching_ends() -> None:
    fixture = MatchFixture()
    later = fixture.clip(start=80)
    _roster(fixture, later, switch=True)
    second = fixture.point(later, server="B", winner="B")
    following = fixture.event(second, 9, "serve_overhead", 1)
    fixture.attribution(following, global_player_id="A1", pair_key="pair-A",
                        scoring_team_missing_reason="no_confirmed_scoring_anchor")
    early = fixture.clip(start=10)
    _roster(fixture, early)
    opening = fixture.point(early, cause="unreturned")
    shot = fixture.event(opening, 17, "serve_overhead", 1)
    fixture.attempt(opening, shot, 1, "in")
    _held_hitter(fixture, shot)
    fixture.geometry(shot)
    strict, before = fixture.aggregate()
    data, cells = aggregate_statistics(fixture.tables, generation="fixture", input_policy=BEST)
    assert strict.contacts[1].player is None
    assert _cell(before, "shot.count", "B1").unknown_by_reason == {"hitter_unresolved": 1}
    assert [(s.player, s.team) for s in data.contacts] == [("A1", "B"), ("B1", "A")]
    assert data.points[0].pairs == {"pair-A": "B", "pair-B": "A"}
    assert _cell(cells, "shot.count", "A").record.value == 1
    evidence = _proof(_cell(cells, "shot.count", "A"))
    assert evidence["no_confirmed_scoring_anchor"]["row_id"] == shot["id"]
    assert evidence["court_pair_unresolved"]["value"] == "pair-B"
    assert evidence["global_identity_unresolved"]["value"] == "B1"
    for subject in ("B1", "A2"):
        proof = _proof(_cell(cells, "shot.count", subject))
        assert proof["hitter_unresolved"]["value"] == 21
        assert proof["hitter_unresolved"]["rule"] == "highest_hitter_score"
        assert "no_confirmed_scoring_anchor" not in proof
    won = _cell(cells, "conditional.point_win_rate", "B1", contact_height="1.0-1.5m")
    assert _proof(won)["shot_scoring_team_unknown"]["value"] == "A"
    credit = _cell(cells, "shot.unreturned_point_count", "pair-B")
    assert credit.record.value == 1
    assert _proof(credit)["unreturned_attribution_unknown"]["value"] == "pair-B"
    assert fixture.aggregate()[1] == before


@pytest.mark.parametrize("reason", ["court_roster_not_stable", "court_roster_incomplete"])
def test_roster_and_point_use_the_next_observation_at_the_start_of_a_match(reason: str) -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    _roster(fixture, clip)
    for pair in fixture.tables["team_pair_assignments"]:
        pair["start_frame"] = 19
    point = fixture.point(clip)
    serve = fixture.event(point, 14, "serve_overhead", -1)
    fixture.attempt(point, serve, 1, "in")
    fixture.attribution(serve, global_player_id="A1", player_identity_map_id=1,
                        pair_missing_reason=reason, scoring_team_missing_reason="court_pair_unresolved")
    future = fixture.clip()
    _roster(fixture, future)
    fixture.point(future)
    strict = statistics_input(fixture.tables)
    assert not strict.points[0].pairs
    data, cells = aggregate_statistics(fixture.tables, generation="fixture", input_policy=BEST)
    assert data.points[0].pair_evidence("pair-B") == (4,)
    assert data.contacts[0].views[0].attribution.pair_ids == (1,)
    assert _proof(_cell(cells, "shot.count", "pair-A"))[reason]["value"] == ["A1", "A2"]
    played = _cell(cells, "point.played_count", "pair-B")
    assert played.record.value == 2
    assert _proof(played)["pair_participation_unknown"]["rule"] == "nearest_point_pairs"
    assert "scoring_team_unknown" in _proof(_cell(cells, "return.in_play_rate", "pair-B"))


def test_nearest_identity_stays_with_the_track_and_uses_half_open_bounds() -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    _roster(fixture, clip)
    past = fixture.tables["player_identity_maps"][0]
    past["end_frame"] = 10
    following = {**past, "id": 5, "start_frame": 15, "end_frame": 80, "global_player_id": "A2"}
    fixture.tables["player_identity_maps"].append(following)
    point = fixture.point(clip)
    for frame in (12, 13):
        shot = fixture.event(point, frame, "volley_forehand", -1)
        fixture.attribution(
            shot, local_player_index=0, local_player_id=11, identity_missing_reason="frame_global_identity_unresolved",
            pair_missing_reason="global_identity_unresolved", scoring_team_missing_reason="court_pair_unresolved",
        )
    data = statistics_input(fixture.tables, input_policy=BEST)
    assert [s.player for s in data.contacts] == ["A1", "A2"]
    assert data.contacts[1].attribution_inputs("player")[0].value == "A2"


def test_missing_observation_never_borrows_a_different_track_or_a_later_anchor() -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    _roster(fixture, clip)
    point = fixture.point(clip)
    _held_hitter(fixture, fixture.event(point, 7, "serve_overhead"), score=None)
    second = fixture.event(point, 17, "serve_overhead", 1)
    fixture.attribution(second, global_player_id="B1", pair_key="pair-B",
                        scoring_team_missing_reason="no_confirmed_scoring_anchor")
    data = statistics_input(fixture.tables, input_policy=BEST)
    assert data.contacts[0].player is None and not data.contacts[0].attribution_inputs("player")
    assert data.contacts[1].team is None and data.points[0].local[0].receiver_player is None


def test_diagonal_receiver_and_serve_hitter_are_traced_including_nonmembers() -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    _roster(fixture, clip)
    for row, xy in zip(fixture.tables["player_identity_maps"],
                       ((-3, -11), (4, -5), (-2, 8), (1, 10)), strict=True):
        row["evidence_json"]["serve_root_xy_m"] = {"9": xy}
    point = fixture.point(clip, cause="unreturned", score_source="match_sequence", score_status="auto")
    serve = fixture.event(point, 9, "serve_overhead", -1)
    fixture.attribution(serve, pair_key="pair-A", global_player_id="A1")
    fixture.attempt(point, serve, 1, "in")
    fixture.tables["match_sequence_points"] = [{
        "id": 1, "clip_id": 1, "point_id": 1, "facts": {
            field: {"confirmed": None} for field in (
                "receiver_player", "server_player", "terminal_cause", "server_side", "winner_side",
                "score_before", "server_team", "winner_team",
            )
        },
    }]
    strict = statistics_input(fixture.tables, input_policy=replace(BEST, best_estimate=False))
    assert strict.points[0].server_identity == (None, None)
    data, cells = aggregate_statistics(fixture.tables, generation="fixture", input_policy=BEST)
    assert data.points[0].server_identity == ("A1", None)
    assert data.local_points[1].receiver_player == "B2"
    for player in ("A1", "B2"):
        assert _proof(_cell(cells, "serve.ace_count", player))["server_player_unknown"]["value"] == "A1"
        assert _proof(_cell(cells, "return.in_play_rate", player))["designated_receiver_unknown"]["value"] == "B2"


def test_sequence_keeps_score_alternatives_while_filling_only_missing_roles() -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    _roster(fixture, clip)
    point = fixture.point(clip, score_source="match_sequence", score_status="auto")
    event = fixture.event(point, 9, "serve_overhead", 1)
    _held_hitter(fixture, event)
    fixture.tables["match_sequence_points"] = [{
        "id": 1, "clip_id": 1, "point_id": 1, "projection_key": "event/e1", "evidence": {"option_indices": [0]},
        "facts": {field: {"confirmed": None, "hold_reason": "point_or_value_unobserved"} for field in (
            "receiver_player", "server_player", "server_side", "winner_side", "winner_pair", "server_pair", "terminal_cause",
        )},
    }]
    fixture.tables["match_sequence_options"] = [{
        "id": 2, "clip_id": 1, "status": "supported", "option_index": 0,
        "evidence": {"point": True, "source_event_ids": ["e1"], "serves": [{
            "attempt": {"source_event_id": "e1", "serve_number": 1, "result": "in"},
        }]},
    }]
    edges: list[Row] = [
        {"id": index, "option_id": 2, "clip_id": 1, "stop_layer": 1, "after_state": index,
         "facts": {"server_team": "A", "winner_team": winner, "game_boundary": False,
                   "score_before": {"games": [0, 0], "points": [1, 3]}}}
        for index, winner in enumerate(("A", "B"), 1)
    ]
    fixture.tables["match_sequence_transitions"] = edges
    data = statistics_input(fixture.tables, input_policy=BEST)
    population = SequenceRatePopulation(fixture.tables, data.points, ScoringRules.soft_tennis(3), best_estimate=True)
    [(_, pair)] = population.units("score.break_point_saved_rate", "pair", "pair-B")
    assert pair.outcomes == {"lost", "won"}
    assert {item.row_id for item in pair.estimates if item.reason == "pair_participation_unknown"} == {1, 2}
    [(_, server)] = population.units("score.break_point_saved_rate", "player", "B1")
    assert server.outcomes == {"lost", "won"}
    assert {item.reason for item in server.estimates} >= {"server_player_unknown", "hitter_unresolved"}
    assert all("server_player" not in edge["facts"] for edge in edges)
    edges[1]["facts"]["server_player"] = "B2"
    [(_, service)] = population.service_units("serve.point_win_rate", "player", "B1")
    assert service.outcomes == {"won", "outside"}
