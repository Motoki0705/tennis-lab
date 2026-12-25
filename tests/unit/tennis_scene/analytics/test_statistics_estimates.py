"""Examples where an explicit best estimate changes a population or its evidence."""

from dataclasses import replace

import pytest

from src.tennis_scene.analytics.ingest.match_reader import inactive_ball_intervals
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.shot_analysis import SHOT_MISS_RESULTS
from src.tennis_scene.analytics.statistics import aggregate_statistics
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_cells import Cell
from src.tennis_scene.analytics.statistics_estimates import (
    EstimatedInput,
    compare_holds,
    estimate_records,
)
from src.tennis_scene.analytics.statistics_inputs import statistics_input
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from tests.support.tennis_scene.analytics_statistics import (
    FIXTURE_GT_SHA256,
    MatchFixture,
)


def _cell(cells: list[Cell], metric: str, team: str, **bins: str) -> Cell:
    [result] = [
        cell for cell in cells if cell.record.metric_id == metric
        and cell.record.subject_type == "team" and cell.record.subject_id == team
        and cell.record.filters.get("bins", {}) == bins and "landing_result" not in cell.record.filters
    ]
    return result


def test_best_estimate_admits_contacts_and_keeps_the_remaining_geometry_hold() -> None:
    fixture = MatchFixture()
    for status, result in (("probable", "out_wide"), ("uncertain", "in"), ("certain", "uncertain")):
        point = fixture.point(fixture.clip(), score_source="projects_json")
        shot = fixture.event(point, 9, "volley_forehand", -1, status=status)
        fixture.attribute_to(shot, "A")
        fixture.geometry(
            shot, bins_json={"landing_lane": "left"}, quality_json={"landing_region": "opponent_half"},
            landing_source_kind="observed", landing_result=result, landing_missing_reason=None,
        )
    policy = InputPolicy.for_mode("gt")
    ledger = fixture.ledger(policy)

    def generate(reading: InputPolicy) -> Cell:
        _, cells = aggregate_statistics(fixture.tables, input_policy=reading, ledger=ledger, generation="test")
        return _cell(cells, "conditional.landing_out_rate", "A", landing_lane="left")

    strict = generate(policy)
    assert strict.unknown_by_reason == {"contact_not_certain": 2, "landing_line_call_unknown": 1}
    best = generate(replace(policy, best_estimate=True))
    assert (best.record.value, best.record.status, best.record.denominator) == (0.5, "partial", 2)
    assert best.unknown_by_reason == {"geometry_line_call_uncertain": 1}
    evidence = best.record.filters["confirmation_evidence"]
    assert evidence["estimated_input_count"] == 4
    assert {(item["reason"], item["rule"], item["row_id"]) for item in evidence["estimated_inputs"]} == {
        ("contact_not_certain", "count_annotated_shot", 1), ("contact_not_certain", "count_annotated_shot", 2),
        ("landing_line_call_unknown", "use_observed_geometry", 1),
        ("landing_line_call_unknown", "use_observed_geometry", 2),
    }
    assert generate(policy) == strict
    assert strict.record.filters["confirmation_evidence"]["estimated_input_count"] == 0


@pytest.mark.parametrize(("cause", "detail", "later_contact", "missed", "net", "known"), [
    ("net_error", None, False, 1, 1, 2),
    # The opponent taps the dead ball. That contact does not show that the shot was returned.
    ("net_error", None, True, 0, 0, 1),
    ("other", "failed_to_clear_no_net", True, 0, 0, 1),
    # The review ends the point on another act, so the opponent did play this shot.
    ("other", "player_touched_net", True, 0, 0, 2),
])
def test_displayed_miss_rates_count_the_lost_shot_and_the_returned_shots_before_it(
    cause: str, detail: str | None, later_contact: bool, missed: int, net: int, known: int,
) -> None:
    # serve A, forehand B, forehand A, and the forehand B that ends the point.
    # No landing was observed, so each result is known only through the play that follows.
    fixture = MatchFixture()
    point = fixture.point(fixture.clip(), winner="A", score_source="projects_json")
    serve = fixture.event(point, 10, "serve_overhead", -1)
    fixture.attribute_to(serve, "A")
    shots = [fixture.event(point, frame, "groundstroke_forehand", side) for frame, side in ((25, 1), (40, -1), (55, 1))]
    for shot, team in zip(shots, ("B", "A", "B"), strict=True):
        fixture.attribute_to(shot, team)  # type: ignore[arg-type]
        fixture.geometry(shot, quality_json={"landing_region": "opponent_half"})
    if later_contact:
        fixture.attribute_to(fixture.event(point, 70, "volley_forehand", -1), "A")
    fixture.gt_release()
    fixture.gt_label(point, cause, shots[-1], source="human_reviewed", detail=detail)
    policy = InputPolicy.for_mode("gt", outcome_gt=OutcomeGtPolicy(FIXTURE_GT_SHA256, ("human_reviewed",), "high"))
    ledger = fixture.ledger(policy)

    def rates(reading: InputPolicy) -> dict[str, tuple[int, int, int]]:
        _, cells = aggregate_statistics(fixture.tables, input_policy=reading, ledger=ledger, generation="test")
        found = {}
        for metric in SHOT_MISS_RESULTS:
            cell = _cell(cells, metric, "B", stroke="forehand")
            # The strict value leaves both shots out: each was confirmed through its own result.
            assert cell.record.value is None
            assert cell.record.excluded_by_reason["outcome_dependent_confirmation"] == 2
            shown = cell.record.filters["confirmation_evidence"]["practical_estimate"]
            found[metric] = (shown["numerator"], shown["denominator"], shown["estimated_count"])
        return found

    assert rates(replace(policy, best_estimate=True)) == {
        "shot.miss_rate": (missed, known, known), "shot.net_error_rate": (net, known, known),
        "shot.out_long_rate": (0, known, known), "shot.out_wide_rate": (0, known, known),
        "shot.out_both_rate": (0, known, known),
    }
    assert rates(policy) == dict.fromkeys(SHOT_MISS_RESULTS, (0, 0, 0))


def test_coverage_and_unreviewed_errors_are_exclusions_without_erasing_truncation() -> None:
    fixture = MatchFixture()
    point = fixture.point(fixture.clip(), winner="B", assessment="forced")
    shot = fixture.event(point, 7, "volley_forehand", -1)
    fixture.attribute_to(shot, "A")
    fixture.geometry(shot)
    fixture.point(fixture.clip(gaps=((90, 104),)), winner="B")
    uncertain = fixture.point(fixture.clip(), winner="B")
    fixture.event(uncertain, 17, "bounce", kind="bounce", status="probable")
    fixture.point(fixture.clip(), completeness="truncated_end", winner="B")
    _, strict = fixture.aggregate()
    _, best = aggregate_statistics(
        fixture.tables, input_policy=InputPolicy.for_mode("gt", best_estimate=True), generation="best",
    )
    metric = "conditional.point_win_rate"
    before = _cell(strict, metric, "A", contact_height="1.0-1.5m")
    after = _cell(best, metric, "A", contact_height="1.0-1.5m")
    assert before.unknown_by_reason == {
        "point_contact_coverage_gap": 1, "point_contact_annotation_uncertain": 1,
        "point_contact_coverage_truncated": 1,
    }
    assert after.unknown_by_reason == {"point_contact_coverage_truncated": 1}
    assert after.record.filters["confirmation_evidence"]["estimated_input_count"] == 2
    assert after.record.excluded_by_reason == {"no_qualifying_shot": 2}
    assert _cell(strict, "point.forced_error_count", "A").unknown_by_reason == {"error_assessment_undetermined": 3}
    for metric, count in (("point.forced_error_count", 1), ("point.unforced_error_count", 0)):
        record = _cell(best, metric, "A").record
        assert (record.value, record.denominator, record.status) == (count, 1, "complete")
        assert record.excluded_by_reason == {"error_assessment_undetermined": 3}


def test_inactive_requires_all_views_and_excludes_only_those_contacts_in_best_estimate() -> None:
    fixture = MatchFixture()
    clip = fixture.clip(gaps=((3, 4),))
    codes = [[0] * 120, [0] * 120]
    codes[0][3:7] = [1, 1, 2, 1]
    codes[1][3:7] = [1, 1, 2, 0]
    metadata = {"external_ball": {"status_labels": ["observed", "no_active_ball", "unknown"], "status_codes": codes}}
    intervals = inactive_ball_intervals(metadata, 2, 120)
    assert intervals == ((3, 5),)
    clip["metadata_json"]["inactive_ball_intervals"] = intervals
    point = fixture.point(clip)
    for frame in (2, 3, 4, 5, 6):
        fixture.event(point, frame, "volley_forehand", 1 if frame >= 5 else -1)
    best, _ = aggregate_statistics(
        fixture.tables, input_policy=InputPolicy.for_mode("gt", best_estimate=True), generation="best",
    )
    strict, _ = fixture.aggregate()
    assert [shot.views[0].event["frame"] for shot in best.contacts] == [2, 5, 6]
    assert [shot.views[0].event["frame"] for shot in strict.contacts] == [2, 3, 4, 5, 6]
    assert best.contacts[0].immediate == "legal"
    assert strict.contacts[0].immediate is None
    assert best.inactive_intervals[0].rule == "outside_play_no_contact"
    assert not strict.inactive_intervals


def test_adjacent_estimate_supports_reply_role_and_previous_landing_only_when_used() -> None:
    fixture = MatchFixture()
    first = fixture.point(fixture.clip())
    opening = fixture.event(first, 10, "volley_forehand", -1, status="probable")
    reply = fixture.event(first, 30, "volley_backhand", 1)
    fixture.attribute_to(opening, "A")
    fixture.attribute_to(reply, "B")
    _, strict = fixture.aggregate()
    _, cells = aggregate_statistics(
        fixture.tables, input_policy=InputPolicy.for_mode("gt", best_estimate=True), generation="best",
    )
    assert _cell(strict, "shot.count", "B").unknown_by_reason == {"shot_role_unknown": 1}
    count = _cell(cells, "shot.count", "B").record
    assert (count.value, count.estimate_kind) == (1, "reference")
    evidence = count.filters["confirmation_evidence"]
    assert evidence["estimated_input_count"] == 1
    [support] = evidence["estimated_inputs"]
    assert (support["reason"], support["row_id"]) == ("contact_not_certain", opening["id"])

    fixture = MatchFixture()
    second = fixture.point(fixture.clip())
    preceding = fixture.event(second, 10, "volley_forehand", -1)
    following = fixture.event(second, 30, "volley_backhand", 1, status="uncertain")
    fixture.attribute_to(preceding, "A")
    fixture.attribute_to(following, "B")
    fixture.geometry(preceding, bins_json={"landing_lane": "left"}, landing_source_kind="observed",
                     landing_missing_reason=None, landing_result="uncertain")
    _, cells = aggregate_statistics(
        fixture.tables, input_policy=InputPolicy.for_mode("gt", best_estimate=True), generation="best",
    )
    landing = _cell(cells, "conditional.landing_out_rate", "A", landing_lane="left").record
    assert landing.estimate_kind == "bounds"
    assert [item["row_id"] for item in landing.filters["confirmation_evidence"]["estimated_inputs"]] == [
        following["id"]
    ]


def test_inactive_gap_is_traced_once_in_rally_and_does_not_mark_unrelated_intervals() -> None:
    fixture = MatchFixture()
    clip = fixture.clip(gaps=((14, 16),))
    clip["metadata_json"]["inactive_ball_intervals"] = [[0, 4], [14, 17], [111, 120]]
    point = fixture.point(clip)
    serve = fixture.event(point, 8, "serve_overhead", -1)
    fixture.attempt(point, serve, 1, "in")
    fixture.event(point, 30, "volley_backhand", 1)
    _, strict = fixture.aggregate()
    data, best = aggregate_statistics(
        fixture.tables, input_policy=InputPolicy.for_mode("gt", best_estimate=True), generation="best",
    )
    before, after = (next(c for c in group if c.record.metric_id == "rally.contact_count") for group in (strict, best))
    assert before.unknown_by_reason == {"rally_boundaries_or_contacts_unknown": 1}
    assert (after.record.value, after.record.estimate_kind) == (2, "reference")
    proof = after.record.filters["confirmation_evidence"]
    assert proof["estimated_input_count"] == 1
    assert proof["estimated_inputs"] == estimate_records([data.inactive_intervals[1]])
    assert data.local_points[point["id"]].coverage_estimates == (data.inactive_intervals[1],)
    ace = _cell(best, "serve.ace_count", "A").record
    assert ace.filters["confirmation_evidence"]["estimated_inputs"] == proof["estimated_inputs"]


def test_sequence_serve_candidates_do_not_reintroduce_an_inactive_first_serve() -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    clip["metadata_json"]["inactive_ball_intervals"] = [[7, 10]]
    point = fixture.point(clip, score_source="match_sequence", score_status="auto")
    shot = fixture.event(point, 8, "serve_overhead", -1)
    fixture.attempt(point, shot, 1, "in")["source_kind"] = "match_sequence"
    facts = {
        "server_team": "A", "winner_team": "A", "score_before": {"games": [0, 0], "points": [0, 0]},
        "game_boundary": False, "server_side": -1, "winner_side": -1, "server_player": None,
        "receiver_player": None, "terminal_cause": None,
    }
    fixture.tables["match_sequence_points"] = [{
        "id": 1, "point_id": point["id"], "clip_id": clip["id"], "projection_key": "event/e1",
        "evidence": {"option_indices": [0]},
        "facts": {key: {"confirmed": value, "hold_reason": None} for key, value in facts.items()},
    }]
    fixture.tables["match_sequence_options"] = [{
        "id": 2, "clip_id": clip["id"], "status": "supported", "option_index": 0,
        "evidence": {"point": True, "source_event_ids": ["e1"], "serves": [{
            "attempt": {"source_event_id": "e1", "serve_number": 1, "result": "in"},
        }]},
    }]
    fixture.tables["match_sequence_transitions"] = [{
        "id": 3, "option_id": 2, "clip_id": clip["id"], "facts": facts,
        "start_layer": 0, "before_state": 0, "stop_layer": 1, "after_state": 1,
        "evidence": {"cost": {"shared": []}},
    }]
    policy = InputPolicy.for_mode("annotated_sequence", oracle=False, sequence_identity="match_default")
    data, best = aggregate_statistics(fixture.tables, generation="best", input_policy=replace(policy, best_estimate=True))
    _, strict = aggregate_statistics(fixture.tables, generation="strict", input_policy=policy)
    assert not data.contacts and not data.points[0].attempts
    assert _cell(strict, "serve.first_in_rate", "A").record.estimate_kind == "bounds"
    for metric in ("serve.first_in_rate", "serve.first_point_win_rate", "serve.point_win_rate"):
        cell = _cell(best, metric, "A").record
        assert (cell.estimate_kind, cell.lower_bound, cell.upper_bound) == ("unavailable", None, None)
        assert cell.excluded_by_reason == {"outside_service_population": 1}
        proof = cell.filters["confirmation_evidence"]
        assert proof["estimated_inputs"] == estimate_records(data.inactive_intervals)
        assert "excluded_units" not in proof

    # A live second serve must not bring the excluded first serve back into an interval.
    second = fixture.event(point, 19, "serve_overhead", -1)
    fixture.attempt(point, second, 2, "in")["source_kind"] = "match_sequence"
    evidence = fixture.tables["match_sequence_options"][0]["evidence"]
    evidence["serves"][0]["attempt"]["result"] = "fault"
    evidence["serves"].append({"attempt": {"source_event_id": "e2", "serve_number": 2, "result": "in"}})
    evidence["source_event_ids"].append("e2")
    _, mixed = aggregate_statistics(fixture.tables, generation="mixed", input_policy=replace(policy, best_estimate=True))
    assert _cell(mixed, "serve.first_in_rate", "A").record.excluded_by_reason == {"outside_service_population": 1}
    assert _cell(mixed, "serve.second_point_win_rate", "A").record.estimate_kind == "bounds"

    # Without a common number the surviving attempt becomes the first one.
    fixture.tables["serve_attempts"][-1]["serve_number"] = None
    data, renumbered = aggregate_statistics(
        fixture.tables, generation="renumbered", input_policy=replace(policy, best_estimate=True),
    )
    assert data.points[0].attempts[0]["serve_number"] == 1
    first = _cell(renumbered, "serve.first_in_rate", "A").record.filters["confirmation_evidence"]
    assert first["excluded_units"]["1"]["score_candidate_outcomes"] == ["won"]
    assert {"serve_number_unknown", "no_active_ball"} <= {item["reason"] for item in first["estimated_inputs"]}
    assert _cell(renumbered, "serve.second_point_win_rate", "A").record.excluded_by_reason == {
        "outside_service_population": 1,
    }


def test_existing_policy_reading_cannot_supply_best_estimates() -> None:
    fixture = MatchFixture()
    fixture.point(fixture.clip(), score_source="projects_json")
    policy = InputPolicy.for_mode("gt")
    practical = fixture.practical(policy)
    best = replace(policy, best_estimate=True)
    with pytest.raises(ValueError, match="fact policy"):
        statistics_input(fixture.tables, input_policy=best, reading=practical.reading)
    with pytest.raises(ValueError, match="fact policy"):
        aggregate_statistics(fixture.tables, generation="invalid", input_policy=best,
                             practical=replace(practical, best_estimate=True))


def test_each_input_counts_once_and_conflicting_values_fail() -> None:
    estimate = EstimatedInput("points", 42, "winner_team", "winner_unknown", "sequence", "A")
    assert len(estimate_records([estimate, estimate])) == 1
    with pytest.raises(ValueError, match="Conflicting estimates"):
        estimate_records([estimate, replace(estimate, value="B")])


def test_hold_comparison_counts_cells_once_and_includes_empty_populations_only_in_totals() -> None:
    strict: Row = {
        "mode": "annotated_sequence", "manifest_sha256": "a" * 64, "clip_count": 2,
        "identity_manifest_sha256": None, "outcome_gt_policy": None,
        "metric_snapshots": [
            {"status": "partial", "unknown_by_reason": {"x": 2, "y": 1}},
            {"status": "unavailable", "unknown_by_reason": {}},
            {"status": "unavailable", "unknown_by_reason": {"x": 5}},
        ],
    }
    best = {**strict, "estimation_mode": "best_estimate", "metric_snapshots": [
        {"status": "complete", "unknown_by_reason": {}},
        {"status": "unavailable", "unknown_by_reason": {}},
        {"status": "partial", "unknown_by_reason": {"z": 1}},
    ]}
    report = compare_holds(strict, best)
    assert report["held_cell_count"] == {"strict": 2, "best_estimate": 1}
    assert report["by_reason"]["x"] == {"strict": 2, "best_estimate": 0}
    assert report["by_reason"]["z"] == {"strict": 0, "best_estimate": 1}
    assert report["by_status"]["unavailable"] == {"strict": 2, "best_estimate": 1}
    with pytest.raises(ValueError, match="manifest_sha256"):
        compare_holds(strict, {**best, "manifest_sha256": "b" * 64})
    with pytest.raises(ValueError, match="best_estimate"):
        compare_holds(strict, strict)
