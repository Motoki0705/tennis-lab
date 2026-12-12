"""Pin geometry rules to numeric observations and the cells that actually use them."""

from __future__ import annotations

from copy import deepcopy
from math import sqrt

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.db.geometry import _shot_record
from src.tennis_scene.analytics.geometry import (
    BallTrajectory,
    GeometryEvent,
    extract_geometry,
)
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD as COURT
from src.tennis_scene.analytics.statistics import Cell, aggregate_statistics
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_geometry import estimate_geometry
from tests.support.tennis_scene.analytics_statistics import MatchFixture


def _cell(cells: list[Cell], metric: str, **bins: str) -> Cell:
    [cell] = [
        c for c in cells if c.record.metric_id == metric and c.record.subject_id == "A"
        and c.record.filters.get("bins", {}) == bins and "landing_result" not in c.record.filters
    ]
    return cell


def _reasons(cell: Cell) -> set[str]:
    return {entry["reason"] for entry in cell.record.filters["confirmation_evidence"]["estimated_inputs"]}


def _track(*, gap: int | None = None, missing: tuple[int, ...] = ()) -> BallTrajectory:
    t = (np.arange(41) - 10) / 30
    xyz = np.array([1.25, -7.3, 1.2]) + np.where(t[:, None] < 0, [-1.0, -9.0, 1.0], [3.0, 20.0, 2.0]) * t[:, None]
    xyz[:, 2] -= 9.81 * t**2 / 2
    valid: NDArray[np.bool_] = np.ones(41, dtype=bool)
    coverage = valid.copy()
    if gap is not None:
        coverage[gap - 2:gap + 3] = False
    valid[list(missing)] = False
    xyz[~valid] = np.nan
    return BallTrajectory(xyz, valid, 30.0, coverage)


def _row(track: BallTrajectory, *events: GeometryEvent, end: int | None = None) -> Row:
    shot = GeometryEvent("s", 10, "shot", "groundstroke_forehand", court_side=-1, point_end_frame=end)
    result = extract_geometry(track, [shot, *events], profile=COURT, match_format="doubles")
    first = result.shots[0]
    return {"id": 1, "quality_json": first.quality, **_shot_record(first, track.fps)}


def test_boundary_decisions_change_only_dependent_cells_and_leave_saved_geometry_intact() -> None:
    fixture = MatchFixture()
    fixture.tables["court_net_profiles"] = [{"id": 1, **COURT.to_record()}]
    point = fixture.point(fixture.clip(), score_source="projects_json")
    shot = fixture.event(point, 10, "groundstroke_forehand", 1)
    fixture.attribute_to(shot, "A")
    fixture.geometry(
        shot, profile_id=1, bins_json={}, contact_y_m=7.4, contact_height_m=1.5, outgoing_speed_mps=12.0,
        landing_source_kind="observed", landing_result="uncertain", landing_missing_reason=None,
        landing_depth_m=-0.06,
        quality_json={
            "contact_zone": {"version": "contact_zone.v2", "zone": None,
                             "missing_reason": "contact_zone_boundary_spanned"},
            "contact_height_bin_ambiguous": True,
            "contact_height_bin_candidates": ["1.0-1.5m", "1.5-2.0m"],
            "contact_analysis_xyz_m": [-0.01, -7.4, 1.5], "contact_x_side": 0,
            "landing_analysis_xyz_m": [1.84, COURT.half_length + 0.06, COURT.ball_radius_m],
            "landing_region": "opponent_half", "match_format": "doubles",
            "landing_bin_evidence": {
                "landing_lane": {"held_reason": "boundary_spanned"},
                "landing_depth": {"held_reason": "boundary_spanned"},
                "landing_course": {"held_reason": "contact_x_side_unresolved"},
            },
        },
    )
    before = deepcopy(fixture.tables)
    policy = InputPolicy.for_mode("gt", best_estimate=True)
    data, cells = aggregate_statistics(
        fixture.tables, input_policy=policy, generation="test", ledger=fixture.ledger(policy),
    )
    [contact] = data.contacts
    assert contact.zone.zone == "midcourt"
    assert contact.bins == {"contact_height": "1.5-2.0m", "landing_lane": "right",
                            "landing_depth": "out-long", "landing_course": "crosscourt"}
    lane = _cell(cells, "conditional.landing_out_rate", landing_lane="right")
    assert (lane.record.value, lane.record.denominator) == (1.0, 1)
    assert _reasons(lane) == {"boundary_spanned", "geometry_line_call_uncertain", "landing_line_call_unknown"}
    assert _reasons(_cell(cells, "conditional.landing_geometry_out_rate", landing_course="crosscourt")) == {
        "contact_x_side_unresolved", "geometry_line_call_uncertain",
    }
    assert _reasons(_cell(cells, "conditional.point_win_rate", contact_height="1.0-1.5m")) == {
        "contact_height_boundary_spanned",
    }
    assert _reasons(_cell(cells, "shot.mean_speed", zone="midcourt")) == {"contact_zone_boundary_spanned"}
    miss = _cell(cells, "shot.out_long_rate", zone="midcourt")
    assert miss.record.value == 1.0
    assert _reasons(miss) == {"contact_zone_boundary_spanned", "geometry_line_call_uncertain"}
    assert not _reasons(_cell(cells, "shot.mean_speed", stroke="forehand"))
    assert not _reasons(_cell(cells, "shot.count"))
    assert fixture.tables == before
    _, strict = fixture.aggregate()
    assert _cell(strict, "shot.mean_speed", zone="midcourt").unknown_by_reason == {"contact_zone_boundary_spanned": 1}
    assert _cell(strict, "conditional.landing_out_rate", landing_lane="right").unknown_by_reason == {"boundary_spanned": 1}


def test_held_miss_keeps_the_estimated_call_and_reply_that_disagree() -> None:
    fixture = MatchFixture()
    point = fixture.point(fixture.clip(), score_source="projects_json")
    shot = fixture.event(point, 10, "groundstroke_forehand", -1)
    reply = fixture.event(point, 30, "volley_backhand", 1, status="probable")
    fixture.attribute_to(shot, "A")
    fixture.attribute_to(reply, "B")
    fixture.geometry(
        shot, landing_source_kind="observed", landing_missing_reason=None, landing_result="uncertain",
        quality_json={"landing_region": "opponent_half", "line_call_nominal": "out_long"},
    )
    policy = InputPolicy.for_mode("gt", best_estimate=True)
    _, cells = aggregate_statistics(
        fixture.tables, input_policy=policy, generation="test", ledger=fixture.ledger(policy),
    )
    miss = _cell(cells, "shot.miss_rate", stroke="forehand")
    assert miss.unknown_by_reason == {"geometry_conflicts_with_shot_outcome": 1}
    assert miss.record.denominator == 0 and miss.record.value is None
    inputs = miss.record.filters["confirmation_evidence"]["estimated_inputs"]
    assert {(item["row_id"], item["reason"], item["rule"]) for item in inputs} == {
        (1, "geometry_line_call_uncertain", "call_at_center"),
        (reply["id"], "contact_not_certain", "count_annotated_shot"),
    }
    assert not _reasons(_cell(cells, "shot.mean_speed", stroke="forehand"))


def test_landing_side_uses_the_signed_center_even_within_one_ball_radius() -> None:
    row = {
        "id": 73, "bins_json": {}, "landing_source_kind": "observed", "landing_result": "in",
        "quality_json": {
            "match_format": "singles", "contact_analysis_xyz_m": [-2, -8, 1], "contact_x_side": -1,
            "landing_analysis_xyz_m": [-0.01, 4.0, 0.033],
            "landing_bin_evidence": {"landing_course": {"held_reason": "landing_x_side_unresolved"}},
        },
    }
    result, inputs = estimate_geometry(row, COURT)
    assert result["bins_json"] == {"landing_course": "down_the_line"}
    [side, course] = inputs["landing_course"]
    assert (side.row_id, side.reason, side.rule, side.value) == (73, "landing_x_side_unresolved", "use_center_side", -1)
    assert (course.field, course.value) == ("bins_json/landing_course", "down_the_line")


@pytest.mark.parametrize("sparse", [False, True])
def test_gap_fit_uses_observations_on_both_sides_or_time_weighted_interpolation(sparse: bool) -> None:
    track = _track(gap=10, missing=(6, 7, 8, 10, 11, 13, 14, 15) if sparse else ())
    original = _row(track)
    assert original["quality_json"]["contact"]["fit_missing_reason"] == "trajectory_coverage_gap"
    assert original["contact_height_m"] is original["outgoing_speed_mps"] is None
    row, inputs = estimate_geometry(original, COURT)
    [position, zone] = inputs["zone"]
    assert position.reason == "trajectory_coverage_gap"
    if sparse:
        # Neighbors 9 and 12 are one and two frames from the annotation.
        assert position.rule == "interpolate_3d"
        assert row["contact_y_m"] == pytest.approx(-7.3 + 2 * 0.3 / 3 + (40 / 30) / 3)
    else:
        assert position.rule == "fit_across_gap"
        assert row["contact_y_m"] == pytest.approx(-7.3, abs=0.02)
    assert row["quality_json"]["contact_zone"]["zone"] == zone.value == "service_line"


def test_measurements_and_bin_use_neighboring_positions_while_time_uses_annotation() -> None:
    row = _row(_track(gap=10))
    quality = row["quality_json"]
    quality["contact"]["fit_missing_reason"] = "trajectory_time_unresolved"
    quality["contact_zone"]["missing_reason"] = "trajectory_time_unresolved"
    quality["estimation_support"]["contact"] = {
        "frame": 10, "fps": 30, "anchor": [0.8, -6.1, 1.41],
        "neighbors": [[9, 0.6, -6.5, 0.8], [12, 0.9, -6.1, 1.1]],
    }
    best, inputs = estimate_geometry(row, COURT)
    assert (best["contact_time_s"], best["contact_y_m"]) == pytest.approx((1 / 3, -6.1))
    assert best["contact_height_m"] == pytest.approx(0.9)
    assert best["outgoing_speed_mps"] == pytest.approx(sqrt(34.0))
    assert best["bins_json"]["contact_height"] == "0.5-1.0m"
    assert {(item.reason, item.rule) for group in inputs.values() for item in group} >= {
        ("trajectory_time_unresolved", "use_annotated_frame"), ("contact_height_missing", "interpolate_3d"),
        ("outgoing_speed_missing", "difference_3d"), ("contact_height_bin_unassigned", "interpolate_3d"),
    }
    fixture = MatchFixture()
    point = fixture.point(fixture.clip())
    shot = fixture.event(point, 10, "groundstroke_forehand", -1)
    fixture.attribute_to(shot, "A")
    fixture.geometry(shot, **row)
    _, cells = aggregate_statistics(
        fixture.tables, generation="test", input_policy=InputPolicy.for_mode("gt", best_estimate=True),
    )
    speed = _cell(cells, "shot.mean_speed", zone="service_line")
    height = _cell(cells, "shot.mean_contact_height", stroke="forehand")
    assert speed.record.value == pytest.approx(sqrt(34.0) * 3.6)
    assert _reasons(speed) == {"trajectory_time_unresolved", "outgoing_speed_missing"}
    assert height.record.value == pytest.approx(0.9)
    assert _reasons(height) == {"contact_height_missing"}


def test_rejected_fit_keeps_best_subframe_and_annotated_bounce_pins_ground() -> None:
    row = _row(_track(), GeometryEvent("b", 31, "bounce", "bounce"))
    quality = row["quality_json"]
    quality["contact"]["fit_missing_reason"] = "trajectory_residual_too_large"
    quality["contact"]["fit"] = {"time_s": 0.341, "position_xyz_m": [-1.3, -8.4, 0.83]}
    quality["contact_zone"] = {"zone": None, "missing_reason": "trajectory_residual_too_large"}
    quality["estimation_support"] = {"bounce": {"frame": 31, "fps": 30.0, "anchor": [-1.0, 6.0, 0.58]}}
    row.update(contact_y_m=None, landing_source_kind=None, landing_missing_reason="trajectory_ground_contact_unresolved")
    best, inputs = estimate_geometry(row, COURT)
    assert (best["contact_time_s"], best["contact_y_m"]) == (0.341, -8.4)
    assert inputs["zone"][0].rule == "use_best_fit"
    assert (best["first_bounce_time_s"], best["first_bounce_y_m"], best["first_bounce_z_m"]) == (31 / 30, 6.0, 0.033)
    assert inputs["landing"][0].reason == "trajectory_ground_contact_unresolved"


def test_interpolate_missing_bounce_and_admit_its_landing_without_calling_it_observed() -> None:
    original = _row(_track(missing=(20, 31, 32)), GeometryEvent("b", 31, "bounce", "bounce"))
    assert original["landing_missing_reason"] == "tracking_gap"
    best, inputs = estimate_geometry(original, COURT)
    assert best["landing_source_kind"] == "estimated"
    assert best["first_bounce_x_m"] == pytest.approx(3.35)
    assert best["first_bounce_y_m"] == pytest.approx(6.7)
    assert inputs["landing"][0].rule == "interpolate_3d"
    assert inputs["landing"][0].value[0][0][:3] == pytest.approx([20, 2.25, -7.3 + 20 / 3])
    fixture = MatchFixture()
    fixture.tables["court_net_profiles"] = [{"id": 1, **COURT.to_record()}]
    point = fixture.point(fixture.clip())
    event = fixture.event(point, 10, "groundstroke_forehand", -1)
    fixture.attribute_to(event, "A")
    fixture.geometry(event, profile_id=1, **original)
    _, cells = aggregate_statistics(fixture.tables, generation="test", input_policy=InputPolicy.for_mode("gt", best_estimate=True))
    landing = _cell(cells, "conditional.landing_geometry_out_rate", landing_depth="4m+")
    assert (landing.record.value, landing.record.denominator) == (0.0, 1)
    assert _reasons(landing) == {"tracking_gap"}


def test_overlapping_windows_follow_annotation_order_and_do_not_take_a_later_bounce() -> None:
    bounce = GeometryEvent("b", 31, "bounce", "bounce", frame_uncertainty=3)
    reply = GeometryEvent("r", 34, "shot", "volley_forehand", court_side=1)
    original = _row(_track(), bounce, reply, GeometryEvent("b2", 39, "bounce", "bounce"))
    assert original["landing_missing_reason"] == "ambiguous_event_order"
    best, inputs = estimate_geometry(original, COURT)
    assert best["first_bounce_time_s"] == 31 / 30
    assert inputs["landing"][0].rule == "use_annotated_order"


def test_extrapolation_stops_at_point_boundary_and_uses_gravity() -> None:
    track = _track()
    # At frame 30 the ball is 1.22625 m above ground with zero vertical velocity.
    track.positions[29] = [0.9, 3.0, 0.033 + 1.22625 - 4.905 / 900]
    track.positions[30] = [1.0, 3.4, 0.033 + 1.22625]
    track.positions[31:] = 99
    original = _row(track, end=30)
    assert original["landing_missing_reason"] == "point_truncated"
    best, inputs = estimate_geometry(original, COURT)
    assert best["first_bounce_time_s"] == pytest.approx(1.5)
    assert (best["first_bounce_x_m"], best["first_bounce_y_m"]) == pytest.approx((2.5, 9.4))
    assert inputs["landing"][0].rule == "extrapolate_last_flight"


def test_without_observations_a_gap_remains_unresolved() -> None:
    original = _row(_track(gap=10, missing=tuple(range(41))), GeometryEvent("b", 30, "bounce", "bounce"))
    best, inputs = estimate_geometry(original, COURT)
    assert best["landing_missing_reason"] == "tracking_gap"
    assert best["contact_height_m"] is best["outgoing_speed_mps"] is None
    assert not inputs


def test_a_missing_tail_does_not_borrow_a_later_points_track_for_extrapolation() -> None:
    original = _row(_track(missing=tuple(range(26, 31))), end=30)
    best, inputs = estimate_geometry(original, COURT)
    assert original["landing_missing_reason"] == best["landing_missing_reason"] == "tracking_gap"
    assert "landing" not in inputs


@pytest.mark.parametrize(("kind", "subtype", "reason"), [
    ("net", "net_fault", "net_stopped"),
    ("shot", "volley_forehand", "intercepted_before_bounce"),
])
def test_a_gap_before_a_stop_does_not_create_a_bounce(kind: str, subtype: str, reason: str) -> None:
    original = _row(_track(gap=22, missing=(21, 22)), GeometryEvent("end", 31, kind, subtype))
    assert original["landing_missing_reason"] == "tracking_gap"
    best, inputs = estimate_geometry(original, COURT)
    assert best["landing_missing_reason"] == reason and best["first_bounce_time_s"] is None
    assert inputs["landing"][0].value[0][1][:3] == pytest.approx([22, 2.45, 0.7])
