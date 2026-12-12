"""Examples where an explicit best estimate changes a population or its evidence."""

from dataclasses import replace

import pytest

from src.tennis_scene.analytics.ingest.match_reader import inactive_ball_intervals
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.statistics import Cell, aggregate_statistics
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_estimates import (
    EstimatedInput,
    compare_holds,
    estimate_records,
)
from tests.support.tennis_scene.analytics_statistics import MatchFixture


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
