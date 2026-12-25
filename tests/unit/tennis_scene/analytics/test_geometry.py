from __future__ import annotations

from collections.abc import Sequence
from math import atan2, hypot

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from src.tasks.blcs.generate_dataset.api_server.metrics import net_clearance_m
from src.tennis_scene.analytics.geometry import (
    BIN_VERSION,
    DEFINITION_VERSION,
    LEGACY_BIN_VERSION,
    BallTrajectory,
    GeometryEvent,
    GeometryResult,
    MatchFormat,
    extract_geometry,
    geometry_bin_version,
    landing_line_call,
    readable_geometry_by_event,
)
from src.tennis_scene.analytics.profiles import (
    SOFT_TENNIS_STANDARD,
    TENNIS_ITF_STANDARD,
)
from src.tennis_scene.analytics.shot_analysis import (
    CONTACT_ZONE_VERSION,
    contact_zone,
    merged_contact_zone,
    shot_trajectory_record,
)


def _shot(
    frame: int, subtype: str = "groundstroke_forehand", **kwargs
) -> GeometryEvent:
    return GeometryEvent(
        f"shot-{frame}", frame, "shot", subtype, **({"court_side": -1} | kwargs)
    )


def _bounce(frame: int, **kwargs) -> GeometryEvent:
    return GeometryEvent(f"bounce-{frame}", frame, "bounce", "bounce", **kwargs)


def _net(frame: int, subtype: str) -> GeometryEvent:
    return GeometryEvent(f"net-{frame}", frame, "net", subtype)


def _axis(
    y: Sequence[float],
    events: Sequence[GeometryEvent],
    *,
    x: float = 0.0,
    invalid: Sequence[int] = (),
    unlabelable: Sequence[int] = (),
    estimated: Sequence[int] = (),
) -> GeometryResult:
    track = np.stack((np.full(len(y), x), y, np.full(len(y), 0.9)), axis=1).astype(
        float
    )
    valid: NDArray[np.bool_] = np.ones(len(y), dtype=bool)
    coverage = np.ones_like(valid)
    modelled = np.zeros_like(valid)
    valid[list(invalid)] = False
    coverage[list(unlabelable)] = False
    modelled[list(estimated)] = True
    return extract_geometry(
        BallTrajectory(track, valid, 20.0, coverage, modelled),
        events,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
    )


def test_piecewise_ballistic_truth_quantifies_fractional_positions_speeds_and_clearances() -> (
    None
):
    # The two velocities either side of contact are different, with a second
    # discontinuity at the analytically known court impact.
    fps, contact_frame, bounce_time = 240.0, 10.25, 0.75
    t = (np.arange(200) - contact_frame) / fps
    gravity, radius = 9.81, 0.033
    height = radius + gravity * bounce_time**2 / 2 - 1.25 * bounce_time
    contact = np.array([-2.0, -8.0, height])
    velocity_in, velocity_out = (
        np.array([1.3, -15.0, -3.1]),
        np.array([5.5, 20.0, 1.25]),
    )
    track = np.where(t[:, None] < 0, velocity_in, velocity_out) * t[:, None] + contact
    track[:, 2] -= gravity * t**2 / 2
    after_bounce = t > bounce_time
    dt = t[after_bounce] - bounce_time
    track[after_bounce, 2] = radius + 2.5 * dt - gravity * dt**2 / 2
    result = extract_geometry(
        BallTrajectory(track, np.ones(len(track), dtype=bool), fps),
        [_shot(10, fractional_frame=10.25), _bounce(190, fractional_frame=190.25)],
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
    )
    shot = result.shots[0]
    assert shot.contact_position is not None
    assert shot.contact_position.source_kind == "observed"
    assert abs(shot.contact_time_s * fps - contact_frame) < 0.15
    assert shot.contact_position.xyz == pytest.approx(contact, abs=0.007)

    assert shot.incoming is not None and shot.outgoing is not None
    assert shot.incoming.frames[-1] == 10
    assert shot.outgoing.frames[0] == 11
    # This trajectory omits drag. A short flight fit still resolves both speeds.
    assert abs(shot.incoming.speed_mps - hypot(*velocity_in)) < 0.20
    assert abs(shot.outgoing.speed_mps - hypot(*velocity_out)) < 0.80
    assert shot.outgoing_heading_rad == pytest.approx(atan2(5.5, 20), abs=1e-6)

    (crossing,) = (row for row in result.crossings if row.status == "crossed")
    z_net_ball = height + 1.25 * 0.4 - gravity * 0.4**2 / 2
    assert crossing.fractional_frame == pytest.approx(106.25, abs=1e-10)
    assert crossing.used_frames == (106, 107)
    assert crossing.time_s is not None
    assert crossing.time_to_net_s == pytest.approx(crossing.time_s - shot.contact_time_s)
    assert crossing.x_m == pytest.approx(0.2, abs=1e-10)
    assert crossing.z_center_m == pytest.approx(z_net_ball, abs=2e-5)
    assert crossing.net_clearance_center_m == pytest.approx(z_net_ball - 1.07, abs=2e-5)
    assert crossing.net_clearance_bottom_m == pytest.approx(
        z_net_ball - 1.103, abs=2e-5
    )

    landing = shot.landing
    assert landing.position is not None and landing.bounce_event is not None
    assert landing.position.source_kind == "observed"
    assert landing.position.xyz == pytest.approx((2.125, 7.0, radius), abs=0.007)
    assert landing.position.fit.fractional_frame / fps - shot.contact_time_s == pytest.approx(
        0.75, abs=0.001
    )
    assert landing.depth_m == pytest.approx(4.885, abs=0.007)
    assert landing.line_margin_m == pytest.approx(3.393, abs=0.007)
    assert (landing.lane, landing.course, landing.result) == (
        "right",
        "crosscourt",
        "in",
    )


def _physical_shot(
    landing_xy: tuple[float, float],
    *,
    contact: tuple[float, float, float] = (-2.0, -6.0, 1.30),
    side: int = -1,
    subtype: str = "groundstroke_forehand",
    match_format: MatchFormat = "doubles",
    invalid: Sequence[int] = (),
    unlabelable: Sequence[int] = (),
    estimated: Sequence[int] = (),
    extra_events: Sequence[GeometryEvent] = (),
) -> GeometryResult:
    fps, shot_frame, bounce_frame = 120.0, 16.25, 100.4
    turn = (np.arange(118) - shot_frame) / fps
    end = (bounce_frame - shot_frame) / fps
    point = np.asarray(contact)
    incoming = np.array([-1.2, -12.0, 2.1])
    ground = np.array([*landing_xy, 0.033])
    outgoing = (ground - point) / end
    outgoing[2] += 9.81 * end / 2
    samples = np.where(turn[:, None] < 0, incoming, outgoing) * turn[:, None] + point
    samples[:, 2] -= 9.81 * turn**2 / 2
    post = turn > end
    post_time = turn[post] - end
    rebound = np.array([outgoing[0] * 0.5, outgoing[1] * 0.5, 3.5])
    samples[post] = ground + post_time[:, None] * rebound
    samples[post, 2] -= 9.81 * post_time**2 / 2
    valid: NDArray[np.bool_] = np.ones(len(samples), dtype=bool)
    covered = valid.copy()
    modelled = np.zeros_like(valid)
    valid[list(invalid)] = False
    covered[list(unlabelable)] = False
    modelled[list(estimated)] = True
    events = sorted(
        [_shot(16, subtype, court_side=side, frame_uncertainty=2),
         _bounce(100, frame_uncertainty=2), *extra_events],
        key=lambda event: event.frame,
    )
    return extract_geometry(
        BallTrajectory(samples * [-side, -side, 1], valid, fps, covered, modelled),
        events,
        profile=SOFT_TENNIS_STANDARD,
        match_format=match_format,
    )


def test_speed_fit_uses_its_own_flights_and_holds_height_at_a_boundary() -> None:
    result = _physical_shot((2.0, 8.0), contact=(-2.0, -6.0, 1.5))
    (shot,) = result.shots
    assert shot.incoming is not None and shot.outgoing is not None
    assert shot.incoming.frames[-1] == 16
    assert shot.outgoing.frames[0] == 17
    assert shot.incoming.velocity_mps == pytest.approx((-1.2, -12.0, 2.1), abs=0.26)
    assert shot.outgoing.velocity_mps[1] == pytest.approx(20.0, abs=0.8)
    assert shot.contact_height_m == pytest.approx(1.5, abs=0.02)
    assert shot.quality["contact"]["annotation_time_uncertainty_s"] == 2 / 120
    assert shot.quality["contact_height_bin_ambiguous"]
    assert "contact_height" not in shot.bins


@pytest.mark.parametrize(
    ("tail", "reason", "crossing_status", "invalid", "unlabelable"),
    [
        ([_net(8, "net_fault")], "net_stopped", "no_crossing_confirmed", [], []),
        (
            [_shot(8, "volley_center", court_side=1)],
            "intercepted_before_bounce",
            "no_crossing_confirmed",
            [],
            [],
        ),
        ([_bounce(10)], "tracking_gap", "unknown_gap", [5], []),
        ([_bounce(10)], "tracking_gap", "unknown_gap", [], [5]),
        (
            [GeometryEvent("unknown", 5, "unknown"), _bounce(10)],
            "unknown_event",
            "unknown_gap",
            [],
            [],
        ),
        ([], "point_truncated", "unknown_gap", [], []),
    ],
)
def test_missing_landings_and_crossings_keep_reason_and_null_measurements(
    tail: list[GeometryEvent],
    reason: str,
    crossing_status: str,
    invalid: list[int],
    unlabelable: list[int],
) -> None:
    y = np.linspace(-10.0, -0.1, 12)
    if invalid or unlabelable or reason == "unknown_event":
        y[5:] = np.arange(7) + 1
        y[5] = 0.0  # Sign change would be fabricated across a masked or unknown frame.
    result = _axis(
        y.tolist(), [_shot(1), *tail], invalid=invalid, unlabelable=unlabelable
    )
    landing = result.shots[0].landing
    assert landing.missing_reason == reason
    assert landing.position is None and landing.bounce_event is None
    assert landing.depth_m is None and landing.line_margin_m is None
    crossing = result.crossings[1]
    assert crossing.status == crossing_status
    assert (
        crossing.fractional_frame
        is crossing.time_to_net_s
        is crossing.z_center_m
        is None
    )
    assert not any(c.is_primary for c in result.crossings)


def test_fractional_contacts_do_not_borrow_samples_from_other_arcs() -> None:
    events = [
        _shot(2),
        GeometryEvent("unknown", 4, "unknown", fractional_frame=4.25),
        _shot(4, fractional_frame=4.5),
        _bounce(9),
    ]
    result = _axis([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6], events, invalid=[5])
    for shot in result.shots:
        assert shot.incoming is None and shot.outgoing is None
        assert shot.contact_position is None
        assert shot.quality["contact"]["fit_missing_reason"] == "trajectory_insufficient_samples"


def test_all_crossings_include_exact_plane_run_and_return_but_skip_touches() -> None:
    y = [-4, -3, -2, 0, 0, 2, 0, 3, -1, -2, 4, 5, 6, 7]
    result = _axis(y, [_shot(0), _bounce(12)], x=6.60, estimated=[8, 12])
    rows = [c for c in result.crossings if c.status == "crossed"]
    assert [c.fractional_frame for c in rows] == pytest.approx([3, 7.75, 9 + 1 / 3])
    assert [c.direction_y for c in rows] == [1, -1, 1]
    assert [c.is_primary for c in rows] == [True, False, False]
    assert [c.time_s for c in rows] == pytest.approx(
        [3 / 20, 7.75 / 20, (9 + 1 / 3) / 20]
    )
    assert all(c.time_to_net_s is None for c in rows)
    assert rows[0].used_frames == (2, 3, 4, 5)
    assert rows[1].used_frames == (7, 8)
    assert rows[1].source_kind == "estimated"
    assert all(c.crossing_in_net_span is False for c in rows)
    assert result.shots[0].landing.missing_reason == "trajectory_residual_too_large"


def test_excluded_return_after_bounce_ends_serve_crossing_attribution() -> None:
    rejected = GeometryEvent(
        "return",
        8,
        "shot",
        frame_uncertainty=None,
        in_point=False,
        excluded_reason="dead-ball return after fault",
    )
    result = _axis(
        [-5, -4, -2, 1, 3, 4, 5, 6, 5, 2, -1, -4, -6, -7],
        [_shot(0, "serve_overhead"), _bounce(6), rejected],
    )
    (serve,) = result.shots
    assert serve.landing.missing_reason == "trajectory_flights_disagree"
    (crossing,) = (row for row in result.crossings if row.status == "crossed")
    assert crossing.used_frames == (2, 3)
    assert result.arcs[2].end_event == rejected
    assert result.arcs[2].shot_boundary_reason == "excluded_contact"
    assert result.arcs[3].start_event == rejected
    assert result.arcs[3].shot_event is None
    assert result.arcs[3].sample_runs == ((9, 13),)
    assert result.crossings[-1].status == "not_applicable"


@pytest.mark.parametrize("subtype", ["net_in", "service_let"])
def test_net_contact_has_its_own_boundary_and_crossing_uses_shot_time(
    subtype: str,
) -> None:
    net = _net(6, subtype)
    bounce = _bounce(13, in_point=subtype != "service_let")
    result = _axis(
        [-8, -7, -6, -5, -4, -3, -2, -1, -0.5, 0.5, 2, 3, 4, 5, 6],
        [_shot(1), net, bounce],
    )
    (crossed,) = (row for row in result.crossings if row.status == "crossed")
    assert result.arcs[crossed.arc_index].start_event == net
    assert crossed.fractional_frame == 8.5
    assert crossed.time_to_net_s == pytest.approx(8.5 / 20 - result.shots[0].contact_time_s)
    assert crossed.net_clearance_bottom_m == pytest.approx(-0.203)
    landing = result.shots[0].landing
    if subtype == "service_let":
        assert landing.missing_reason == "let_after_bounce"
        assert landing.position is None
        assert (
            result.shots[0].quality["first_bounce_evidence"]["source_event_id"]
            == bounce.source_event_id
        )
    else:
        assert landing.missing_reason == "trajectory_ground_contact_unresolved"


def test_rotating_both_horizontal_axes_preserves_heading_lane_course_and_depth() -> (
    None
):
    features = []
    for side in (-1, 1):
        result = _physical_shot((3.3, 13.0), side=side)
        features.append(result.shots[0])
        assert [c.direction_y for c in result.crossings if c.is_primary] == [-side]
    a, b = features
    assert a.analysis_contact_xyz == b.analysis_contact_xyz
    assert a.analysis_landing_xyz == b.analysis_landing_xyz
    assert a.outgoing_heading_rad == pytest.approx(b.outgoing_heading_rad)
    assert a.landing.lane == b.landing.lane == "right"
    assert a.landing.course == b.landing.course == "crosscourt"
    assert a.landing.result == b.landing.result == "out_long"
    assert a.landing.depth_m == pytest.approx(11.885 - 13, abs=0.04)
    assert a.bins["landing_depth"] == "out-long"


@pytest.mark.parametrize(
    ("match_format", "subtype", "x", "y", "call", "margin"),
    [
        ("singles", "groundstroke_forehand", 4.9, 8.0, "out_wide", -0.752),
        ("doubles", "groundstroke_forehand", 4.9, 8.0, "in", 0.618),
        ("doubles", "groundstroke_forehand", 5.518, 8.0, "uncertain", 0.0),
        (
            "doubles",
            "groundstroke_forehand",
            5.511,
            11.911,
            "uncertain",
            0.033 - hypot(0.026, 0.026),
        ),
        ("doubles", "serve_underhand", -1.0, 7.0, "out_long", -0.567),
        ("doubles", "serve_underhand", 1.0, 5.0, "out_wide", -0.967),
        ("doubles", "groundstroke_forehand", -1.276, 1.831, "in", 1.864),
        ("doubles", "serve_underhand", -1.0, 0.2, "in", 0.233),
    ],
)
def test_landing_uses_match_lines_service_diagonal_and_ball_disk(
    match_format: MatchFormat,
    subtype: str,
    x: float,
    y: float,
    call: str,
    margin: float,
) -> None:
    result = _physical_shot(
        (x, y), subtype=subtype, match_format=match_format, contact=(2.0, -5.0, 1.3)
    )
    landing = result.shots[0].landing
    assert landing.result == call
    assert landing.line_margin_m == pytest.approx(margin, abs=0.035)
    assert landing.depth_m == pytest.approx(11.885 - y, abs=0.035)


def test_nominal_line_call_uses_ball_disk_at_court_corner() -> None:
    bounds = (-5.485, 5.485, 11.885, 0.033)
    edge, call = landing_line_call(5.518, 8.0, *bounds)
    assert call == "in" and edge == pytest.approx(0.0, abs=1e-12)
    margin, call = landing_line_call(5.511, 11.911, *bounds)
    assert call == "out_both"
    assert margin == pytest.approx(0.033 - hypot(0.026, 0.026))


def test_service_line_floor_holds_a_fit_on_either_side_of_the_line() -> None:
    (shot,) = _physical_shot(
        (-1.0, 6.43), subtype="serve_overhead", contact=(2.0, -5.0, 1.3)
    ).shots
    assert shot.landing.result == "uncertain"
    assert shot.quality["line_call_candidates"] == ["in", "out_long"]
    assert shot.quality["line_call_held_reason"] == "line_boundary_spanned"


def test_shallow_landing_height_uncertainty_spans_the_baseline() -> None:
    (shot,) = _physical_shot((0.0, 11.66)).shots
    landing = shot.landing
    assert landing.position is not None and landing.line_margin_m is not None
    assert landing.line_margin_m > max(0.15, landing.position.fit.error_xyz_m[1])
    assert shot.quality["line_call_error_xy_m"][1] >= landing.line_margin_m
    assert shot.quality["line_call_candidates"] == ["in", "out_long"]
    assert landing.result == "uncertain"


def test_unknown_service_side_preserves_each_boxes_fit_calls() -> None:
    (shot,) = _physical_shot(
        (-1.0, 6.43), subtype="serve_overhead", contact=(0.0, -5.0, 1.3)
    ).shots
    assert shot.landing.result == "uncertain"
    assert shot.quality["landing_context_reason"] == "service_box_side_unknown"
    assert shot.quality["service_box_line_call_candidates"] == {
        "right": ["in", "out_long"],
        "left": ["out_both", "out_wide"],
    }


@pytest.mark.parametrize(
    ("xy", "held_axis", "possible", "other_axis", "resolved_bin"),
    [
        ((-10.97 / 6, 8.0), "landing_lane", ["center", "left"], "landing_depth", "2-4m"),
        ((2.0, 9.885), "landing_depth", ["0-2m", "2-4m"], "landing_lane", "right"),
    ],
)
def test_fit_holds_only_the_axis_with_a_spanned_bin_boundary(
    xy: tuple[float, float],
    held_axis: str,
    possible: list[str],
    other_axis: str,
    resolved_bin: str,
) -> None:
    (shot,) = _physical_shot(xy).shots
    assert shot.landing.position is not None
    assert shot.landing.position.xyz == pytest.approx((*xy, 0.033), abs=0.035)
    assert held_axis not in shot.bins
    assert shot.bins[other_axis] == resolved_bin
    evidence = shot.quality["landing_bin_evidence"][held_axis]
    assert evidence["candidates"] == possible
    assert evidence["held_reason"] == "boundary_spanned"
    assert evidence["boundary_distance_m"] < 0.035


def test_missing_post_bounce_flight_holds_all_landing_measurements() -> None:
    (shot,) = _physical_shot((-1.0, 6.5), invalid=range(100, 118)).shots
    assert shot.landing.position is None
    assert shot.landing.missing_reason == "trajectory_missing_3d"
    assert shot.quality["first_bounce_evidence"]["original_frame"] == 100
    assert shot.quality["first_bounce_evidence"]["fit_missing_reason"] == shot.landing.missing_reason
    assert "landing_lane" not in shot.bins and "landing_depth" not in shot.bins


def test_self_court_bounce_preserves_evidence_and_withholds_landing() -> None:
    (shot,) = _physical_shot((0.0, -2.0)).shots
    assert shot.landing.missing_reason == "self_court_bounce"
    assert shot.landing.position is None and shot.landing.depth_m is None
    assert shot.quality["first_bounce_evidence"]["position_xyz_m"] == pytest.approx(
        [0.0, -2.0, 0.033], abs=0.035
    )


def test_a_volley_retains_an_observed_crossing_but_has_no_landing_for_incoming_shot() -> (
    None
):
    result = _axis(
        [-8, -7, -6, -4, -2, 2, 4, 6, 7, 5, 3, 1, -1, -4, -6],
        [_shot(1), _shot(8, "volley_center", court_side=1), _bounce(14)],
    )
    launch, volley = result.shots
    assert launch.landing.missing_reason == "intercepted_before_bounce"
    assert launch.landing.position is None
    assert volley.shot_event.frame == 8
    assert [row.fractional_frame for row in result.crossings if row.is_primary] == [
        4.5,
        11.5,
    ]


def test_a_new_point_cannot_supply_a_prior_shots_bounce_or_crossing() -> None:
    result = _axis(
        [-8, -7, -6, -5, -4, -2, 1, 3, 5, 7, 9, 10],
        [_shot(1, point_id=1, point_end_frame=4), _bounce(10, point_id=2)],
    )
    assert result.shots[0].landing.missing_reason == "point_truncated"
    assert result.crossings[1].status == "unknown_gap"
    assert result.crossings[1].fractional_frame is None
    assert result.arcs[1].shot_end_frame == 4


@pytest.mark.parametrize(
    ("distance", "zone"),
    [
        (0.0, "net_front"), (5.399, "net_front"), (5.4, "service_line"),
        (7.399, "service_line"), (7.4, "midcourt"), (10.884, "midcourt"),
        (10.885, "baseline"), (12.884, "baseline"), (12.885, "behind_baseline"),
    ],
)
def test_contact_zone_uses_the_same_line_boundaries_on_both_ends(distance: float, zone: str) -> None:
    for sign in (-1, 1):
        evidence = contact_zone(sign * distance, 0.0)
        assert evidence.zone == zone
        assert evidence.version == CONTACT_ZONE_VERSION


def test_contact_zone_holds_a_boundary_crossed_by_the_fit_error() -> None:
    (shot,) = _physical_shot((2.0, 8.0), contact=(-2.0, -7.4, 1.30)).shots
    evidence = shot.quality["contact_zone"]
    assert evidence["version"] == CONTACT_ZONE_VERSION
    assert evidence["zone"] is None
    assert evidence["missing_reason"] == "contact_zone_boundary_spanned"
    assert evidence["candidates"] == ["service_line", "midcourt"]
    assert evidence["boundary_distance_m"] < 0.035


def test_contact_zone_reader_rejects_mixed_evidence_versions() -> None:
    def row(version: str) -> dict:
        return {"quality_json": {"contact_zone": {
            "version": version, "zone": "baseline", "missing_reason": None,
        }}}

    legacy = row("contact_zone.v1")
    current = row(CONTACT_ZONE_VERSION)
    assert merged_contact_zone([legacy]).zone == merged_contact_zone([current]).zone
    with pytest.raises(ValueError, match="mixed persisted contact-zone versions"):
        merged_contact_zone([legacy, current])


def test_geometry_reader_requires_matching_versions_and_one_bin_definition() -> None:
    old = {"definition_version": "s4_geometry.v4", "bin_version": LEGACY_BIN_VERSION}
    new = {"definition_version": DEFINITION_VERSION, "bin_version": BIN_VERSION}
    assert geometry_bin_version([old]) == LEGACY_BIN_VERSION
    assert geometry_bin_version([new]) == BIN_VERSION
    with pytest.raises(ValueError, match="requires s4_bins.v3"):
        geometry_bin_version([{**new, "bin_version": LEGACY_BIN_VERSION}])
    with pytest.raises(ValueError, match="mixed bin versions"):
        geometry_bin_version([old, new])


def test_geometry_reader_keeps_fitted_rows_of_the_previous_ranking_apart() -> None:
    previous = {"ball_event_id": 1, "definition_version": "s4_geometry.v5", "bin_version": BIN_VERSION}
    new = {"ball_event_id": 2, "definition_version": DEFINITION_VERSION, "bin_version": BIN_VERSION}
    assert readable_geometry_by_event([previous]) == {1: previous}
    with pytest.raises(ValueError, match="requires s4_bins.v3"):
        geometry_bin_version([{**previous, "bin_version": LEGACY_BIN_VERSION}])
    # One match must not combine contact times chosen by two rules.
    with pytest.raises(ValueError, match="mixed definition versions"):
        readable_geometry_by_event([previous, new])


def test_shot_trajectory_keeps_run_endpoints_and_stops_at_fitted_bounce() -> None:
    (shot,) = _physical_shot((2.0, 8.0), invalid=(40,), estimated=(65,)).shots
    trajectory = shot.quality["trajectory"]
    assert trajectory["source_kind"] == "estimated"
    first, second = trajectory["segments"]
    frame = shot.contact_time_s * 120
    assert shot.contact_position is not None
    assert first[0] == [0.0, *shot.contact_position.xyz]
    assert first[-1][0] == pytest.approx((39 - frame) / 120)
    assert second[0][0] == pytest.approx((41 - frame) / 120)
    # An isolated 3D gap in the outbound flight prevents attribution of the
    # landing measurement. The trajectory still ends at the labelled bounce.
    assert shot.landing.missing_reason == "tracking_gap"
    assert second[-1][0] == pytest.approx((100 - frame) / 120)
    (complete,) = _physical_shot((2.0, 8.0)).shots
    time = complete.quality["trajectory"]["segments"][0][-1][0]
    assert complete.landing.position is not None
    assert time == pytest.approx(
        (int(complete.landing.position.fit.fractional_frame) - 120 * complete.contact_time_s) / 120
    )


def test_trajectory_without_scene_provenance_is_held() -> None:
    geometry = {
        "clip_id": 1, "definition_version": "geometry.v1",
        "quality_json": {"trajectory": {"segments": []}, "scene_schema_version": 5},
    }
    assert shot_trajectory_record(geometry, {1: {"scene_npz_sha256": None}}) == (
        None, "trajectory_scene_provenance_missing",
    )


def test_itf_clearance_matches_existing_blcs_simulator_and_its_ball_radius() -> None:
    track = np.tile(np.array([3.1995, -1.0, 1.2]), (8, 1))
    track[4:, 1] = 1.0
    result = extract_geometry(
        BallTrajectory(track, np.ones(len(track), dtype=bool), 25.0),
        [_shot(1), _bounce(7)],
        profile=TENNIS_ITF_STANDARD,
        match_format="singles",
    )
    (crossing,) = (row for row in result.crossings if row.is_primary)
    reference = net_clearance_m(torch.from_numpy(track))
    assert reference is not None
    assert crossing.net_clearance_center_m == pytest.approx(reference, abs=1e-12)
    assert crossing.net_clearance_bottom_m == pytest.approx(
        reference - 0.0335, abs=1e-12
    )
