from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import get_args

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.geometry import BallTrajectory, GeometryEvent
from src.tennis_scene.analytics.point_outcome.evidence import FlightEvidence
from src.tennis_scene.analytics.point_outcome.flight_bounds import (
    GAP_BOUNDARY_UNCERTAIN,
    GAP_CONTACT_POSSIBLE,
)
from src.tennis_scene.analytics.point_outcome.rules import (
    DETAILED_ANNOTATIONS,
    EvidenceMode,
    InputMode,
    PointOutcome,
    predict_point,
)
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD

XYZ = tuple[float, float, float]


def event(
    frame: int,
    kind: str,
    subtype: str | None = None,
    side: int = 0,
) -> GeometryEvent:
    return GeometryEvent(
        f"e{frame}",
        frame,
        kind,
        subtype,
        court_side=side,
        status="certain",
    )


def track(knots: dict[int, XYZ], *, gap: slice | None = None) -> BallTrajectory:
    frames = np.arange(140)
    timestamps = sorted(knots)
    positions = np.asarray([knots[f] for f in timestamps])
    xyz = np.stack(
        [np.interp(frames, timestamps, axis) for axis in positions.T], axis=-1
    )
    valid: NDArray[np.bool_] = np.ones(len(frames), dtype=np.bool_)
    if gap is not None:
        valid[gap] = False
    return BallTrajectory(xyz, valid, 30.0, np.ones_like(valid))


def predict(
    events: Sequence[GeometryEvent],
    knots: dict[int, XYZ],
    *,
    gap: slice | None = None,
    mode: EvidenceMode = "oracle_v4",
    dead_ball_ids: tuple[str, ...] = (),
) -> PointOutcome:
    return predict_point(
        track(knots, gap=gap),
        events,
        mode=mode,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        dead_ball_ids=dead_ball_ids,
    )


_SERVE = event(20, "shot", "serve_overhead", 1)
_SERVE_LANDING = event(36, "bounce", "bounce")
_RETURN = event(42, "shot", "groundstroke_forehand", -1)
_START = [_SERVE, _SERVE_LANDING, _RETURN]
_START_POS = {20: (2.0, 11.0, 2.0), 36: (-2.0, -4.0, 0.04), 42: (-2.0, -5.0, 1.0)}


@pytest.mark.parametrize(
    ("position", "reason"),
    [((0.0, 8.0, 0.03), "no_decisive_contact"), ((5.46, 8.0, 0.03), "near_line")],
)
def test_no_winner_on_single_legal_bounce_or_line_uncertainty(
    position: XYZ, reason: str
) -> None:
    result = predict(
        [*_START, event(72, "bounce", "bounce")],
        {**_START_POS, 72: position},
    )
    assert result.hold_reason == reason
    assert result.terminal_cause == "unknown"
    assert result.winner_side is result.terminal_time_s is None


@pytest.mark.parametrize(
    ("position", "cause"),
    [
        ((0.0, 13.0, 0.03), "out_long"),
        ((6.0, 8.0, 0.03), "out_wide"),
        ((6.0, 13.0, 0.03), "out_both"),
    ],
)
def test_out_comes_from_the_first_bounce_geometry(position: XYZ, cause: str) -> None:
    result = predict(
        [*_START, event(72, "bounce", "bounce")], {**_START_POS, 72: position}
    )
    assert (result.terminal_cause, result.winner_side, result.terminal_frame) == (
        cause,
        1,
        72,
    )
    assert result.terminal_time_s == pytest.approx(2.4)
    assert result.deciding_contact_event_id == "e42"
    assert "e72" in result.evidence_event_ids


@pytest.mark.parametrize(
    ("gap_at", "landing", "expected_hold"),
    [
        (59, (0.0, 13.0, 0.04), None),
        (72, (0.0, 13.0, 0.04), GAP_CONTACT_POSSIBLE),
        (59, (0.0, 12.10, 0.04), GAP_BOUNDARY_UNCERTAIN),
    ],
)
def test_flight_bounds_recover_a_measured_landing_with_line_margin(
    gap_at: int,
    landing: XYZ,
    expected_hold: str | None,
) -> None:
    ball = track(
        {**_START_POS, 55: (0.0, 1.0, 2.0), 65: (0.0, 8.0, 2.0), 72: landing},
        gap=slice(gap_at, gap_at + 1),
    )
    events = [*_START, event(72, "bounce", "bounce")]
    original = predict_point(
        ball,
        events,
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
    )
    bounded = predict_point(
        ball,
        events,
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        flight_error_m=0.08,
    )
    assert original.hold_reason == "tracking_gap"
    assert bounded.hold_reason == expected_hold
    if expected_hold is None:
        assert (
            bounded.terminal_cause,
            bounded.winner_side,
            bounded.terminal_frame,
        ) == (
            "out_long",
            1,
            72,
        )
    else:
        assert bounded.winner_side is None


def test_flight_bounds_link_two_measured_bounces_without_a_return() -> None:
    ball = track(
        {**_START_POS, 72: (0.0, 6.0, 0.04), 85: (0.0, 7.0, 1.5), 98: (0.0, 8.0, 0.04)},
        gap=slice(85, 86),
    )
    result = predict_point(
        ball,
        [*_START, event(72, "bounce", "bounce"), event(98, "bounce", "bounce")],
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        flight_error_m=0.08,
    )
    assert (result.terminal_cause, result.winner_side, result.terminal_frame) == (
        "unreturned",
        -1,
        98,
    )


def test_excluded_contact_window_at_anchor_blocks_recovered_landing() -> None:
    ball = track(
        {**_START_POS, 55: (0.0, 1.0, 2.0), 65: (0.0, 8.0, 2.0), 72: (0.0, 13.0, 0.04)},
        gap=slice(59, 60),
    )
    events = [*_START, event(72, "bounce", "bounce")]
    allowed = predict_point(
        ball,
        events,
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        flight_error_m=0.08,
    )
    held = predict_point(
        ball,
        events,
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        flight_error_m=0.08,
        excluded_contact_windows=((55, 58),),
    )
    assert allowed.terminal_cause == "out_long"
    assert held.hold_reason == GAP_CONTACT_POSSIBLE
    assert held.winner_side is None


@pytest.mark.parametrize(
    ("near_net", "expected"), [(False, None), (True, GAP_BOUNDARY_UNCERTAIN)]
)
def test_bounded_own_half_flight_stays_away_from_the_net(
    near_net: bool,
    expected: str | None,
) -> None:
    y = -0.65 if near_net else -2.0
    ball = track(
        {**_START_POS, 56: (0.0, y, 2.0), 64: (0.0, y, 2.0), 72: (0.0, -2.0, 0.04)},
        gap=slice(60, 61),
    )
    result = predict_point(
        ball,
        [*_START, event(72, "bounce", "bounce")],
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        flight_error_m=0.04,
    )
    assert result.hold_reason == expected
    if expected is None:
        assert result.cause_detail == "failed_to_clear_no_net"
        assert result.winner_side == 1
    else:
        assert result.winner_side is None


def test_net_stop_can_bridge_a_gap_after_measured_contact() -> None:
    ball = track(
        {
            **_START_POS,
            55: (0.0, 0.0, 0.8),
            63: (0.0, -2.0, 1.10),
            76: (0.0, -3.0, 0.04),
        },
        gap=slice(63, 64),
    )
    result = predict_point(
        ball,
        [*_START, event(55, "net"), event(76, "bounce", "bounce")],
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        flight_error_m=0.04,
    )
    assert (result.terminal_cause, result.winner_side, result.terminal_frame) == (
        "net_error",
        1,
        55,
    )


@pytest.mark.parametrize("mode", get_args(InputMode))
@pytest.mark.parametrize(
    ("gap", "reason"),
    [(None, "terminal_landing_followed_by_contact"), (slice(55, 58), "tracking_gap")],
    ids=["already-out", "flight-gap"],
)
def test_rally_cannot_advance_past_terminal_landing_or_gap(
    mode: InputMode, gap: slice | None, reason: str
) -> None:
    bounce = event(72, "bounce", "bounce")
    later_shot = event(98, "shot", "groundstroke_forehand", 1)
    net = event(113, "net", "net_fault" if mode == "oracle_v4" else None)
    later_bounce = event(126, "bounce", "bounce")
    knots = {
        **_START_POS,
        72: (0.0, 13.0, 0.03),
        98: (0.0, 13.0, 1.0),
        113: (0.0, 0.02, 0.8),
        126: (0.0, 1.8, 0.03),
    }
    prior = predict([*_START, bounce], knots, mode=mode)
    assert (prior.terminal_cause, prior.winner_side, prior.terminal_frame) == (
        "out_long",
        1,
        72,
    )

    result = predict(
        [*_START, bounce, later_shot, net, later_bounce], knots, gap=gap, mode=mode
    )
    assert (result.terminal_cause, result.winner_side, result.terminal_frame) == (
        "unknown",
        None,
        None,
    )
    assert result.hold_reason == reason
    assert "e98" in result.evidence_event_ids
    if gap is None:
        assert "e72" in result.evidence_event_ids


@pytest.mark.parametrize("mode", get_args(InputMode))
def test_net_in_and_second_bounce_establish_unreturned(mode: InputMode) -> None:
    net = event(55, "net", "net_in" if mode == "oracle_v4" else None)
    first, second = event(72, "bounce", "bounce"), event(94, "bounce", "bounce")
    events = [*_START, net, first, second]
    knots = {
        **_START_POS,
        55: (0.0, 0.0, 1.07),
        72: (1.0, 8.0, 0.03),
        94: (2.0, 13.0, 0.03),
    }
    result = predict(events, knots, mode=mode)
    assert (result.terminal_cause, result.winner_side, result.terminal_frame) == (
        "unreturned",
        -1,
        94,
    )
    assert result.cause_detail == "rally_untouched"
    assert (
        predict(events, knots, gap=slice(78, 80), mode=mode).hold_reason
        == "tracking_gap"
    )


def test_net_contact_requires_support_from_own_side_bounce_in_auto() -> None:
    net = event(55, "net")
    bounce = event(68, "bounce")
    knots = {**_START_POS, 55: (0.0, 0.0, 0.9), 68: (0.0, -2.0, 0.03)}
    assert predict([*_START, net], knots, mode="auto_events").winner_side is None
    decided = predict([*_START, net, bounce], knots, mode="auto_events")
    assert (decided.terminal_cause, decided.winner_side, decided.terminal_frame) == (
        "net_error",
        1,
        55,
    )
    assert "e68" in decided.evidence_event_ids


@pytest.mark.parametrize(
    ("excluded_reason", "dead_ball_ids"),
    [("dead_ball", ()), ("V4 exclusion annotation", ("e34",))],
    ids=["explicit-dead-ball", "source-outside-point"],
)
def test_first_fault_and_let_keep_separate_serve_numbers_across_dead_ball(
    excluded_reason: str, dead_ball_ids: tuple[str, ...]
) -> None:
    fault = event(30, "net", "net_fault")
    dead = replace(event(34, "bounce"), in_point=False, excluded_reason=excluded_reason)
    second = event(47, "shot", "serve_overhead", 1)
    let = event(60, "net", "service_let")
    replay = event(81, "shot", "serve_underhand", 1)
    end = event(99, "net", "net_fault")
    knots = {
        20: (2.0, 11.0, 2.0),
        30: (1.0, 0.1, 0.8),
        34: (1.0, 2.0, 0.03),
        47: (2.0, 11.0, 2.0),
        60: (1.0, 0.1, 1.1),
        81: (2.0, 10.0, 1.0),
        99: (0.0, 0.0, 0.5),
    }
    result = predict(
        [_SERVE, fault, dead, second, let, replay, end],
        knots,
        dead_ball_ids=dead_ball_ids,
    )
    assert (result.terminal_cause, result.winner_side) == ("double_fault", -1)
    assert [
        (a.serve_number, a.replay_index, a.result, a.fault_cause)
        for a in result.serve_attempts
    ] == [
        (1, 0, "fault", "net"),
        (2, 0, "let", None),
        (2, 1, "fault", "net"),
    ]
    assert (
        predict([_SERVE, fault], knots).hold_reason
        == "first_fault_without_second_serve"
    )
    assert (
        predict(
            [_SERVE, fault, dead, second, let], knots, dead_ball_ids=dead_ball_ids
        ).hold_reason
        == "service_let_without_replay"
    )


@pytest.mark.parametrize("mode", get_args(InputMode))
@pytest.mark.parametrize(
    ("interruption", "gap", "reason"),
    [
        (event(54, "unknown"), None, "serve_restart_unknown_contact"),
        (None, slice(46, 80), "serve_restart_tracking_gap"),
    ],
    ids=["unknown-contact", "tracking-gap"],
)
def test_second_serve_requires_continuity_from_the_first_fault(
    mode: InputMode,
    interruption: GeometryEvent | None,
    gap: slice | None,
    reason: str,
) -> None:
    fault = event(36, "bounce", "bounce")
    dead = replace(event(44, "bounce"), in_point=False, excluded_reason="dead_ball")
    second = event(92, "shot", "serve_overhead", 1)
    end = event(113, "net", "net_fault" if mode == "oracle_v4" else None)
    events = [_SERVE, fault, dead]
    if interruption is not None:
        events.append(interruption)
    events.extend([second, end, event(126, "bounce", "bounce")])
    knots = {
        20: (2.0, 11.0, 2.0),
        36: (-1.0, -7.7, 0.03),
        44: (-1.0, -8.0, 0.03),
        92: (2.0, 11.0, 2.0),
        113: (0.0, 0.02, 0.8),
        126: (0.0, 1.8, 0.03),
    }

    result = predict(events, knots, gap=gap, mode=mode)
    assert (result.terminal_cause, result.winner_side) == ("unknown", None)
    assert result.hold_reason == reason
    assert [(a.serve_number, a.result) for a in result.serve_attempts] == [(1, "fault")]
    assert "e92" in result.evidence_event_ids


def test_decisive_rally_then_new_serve_across_dead_ball_is_ambiguous() -> None:
    events = [
        *_START,
        event(72, "bounce"),
        event(94, "bounce"),
        replace(event(98, "bounce"), in_point=False, excluded_reason="dead_ball"),
        event(112, "shot", "serve_overhead", 1),
    ]
    knots = {
        **_START_POS,
        72: (1.0, 8.0, 0.03),
        94: (2.0, 13.0, 0.03),
        112: (2.0, 11.0, 2.0),
    }
    assert predict(events, knots).hold_reason == "multiple_points_or_server_conflict"


def test_volley_without_decisive_contact_leaves_point_unresolved() -> None:
    events = [*_START, event(67, "shot", "volley_forehand", 1)]
    result = predict(events, {**_START_POS, 67: (0.0, 3.0, 1.5)})
    assert result.hold_reason == "point_truncated"
    assert result.winner_side is None


def test_receiving_volley_of_a_serve_after_net_crossing_is_a_violation() -> None:
    reply = event(50, "shot", "volley_forehand", -1)
    result = predict([_SERVE, reply], {20: (2.0, 11.0, 2.0), 50: (-2.0, -4.0, 1.4)})
    assert (result.terminal_cause, result.cause_detail) == (
        "other",
        "serve_volleyed_before_bounce",
    )
    assert (result.winner_side, result.terminal_frame) == (1, 50)


@pytest.mark.parametrize("mode", get_args(InputMode))
@pytest.mark.parametrize(
    ("subtype", "status", "attempt_result", "reason"),
    [
        ("net_in", "certain", "let", "service_let_without_replay"),
        ("service_let", "uncertain", "unknown", "serve_volley_net_contact_unresolved"),
    ],
    ids=["confirmed-net-touch", "unresolved-net-touch"],
)
def test_receiving_volley_must_not_decide_point_after_service_net_contact(
    mode: InputMode, subtype: str, status: str, attempt_result: str, reason: str
) -> None:
    net = replace(event(43, "net", subtype), status=status)
    reply = event(50, "shot", "volley_forehand", -1)
    knots = {
        20: (2.0, 11.0, 2.0),
        41: (0.2, 0.25, 1.15),
        42: (0.1, -0.05, 1.1),
        43: (0.0, -0.1, 1.08),
        50: (-2.0, -4.0, 1.4),
    }
    clear = predict([_SERVE, reply], knots, mode=mode)
    assert (clear.cause_detail, clear.winner_side) == (
        "serve_volleyed_before_bounce",
        1,
    )

    result = predict([_SERVE, net, reply], knots, mode=mode)
    assert (result.terminal_cause, result.winner_side) == ("unknown", None)
    assert result.hold_reason == reason
    assert [(a.result, a.outcome_event_id) for a in result.serve_attempts] == [
        (attempt_result, "e43")
    ]


@pytest.mark.parametrize("direction", [1, -1])
def test_first_own_half_bounce_stops_point_even_if_ball_then_crosses(
    direction: int,
) -> None:
    events = [
        *_START,
        event(72, "bounce", "bounce"),
        event(112, "bounce", "bounce"),
    ]
    events = [replace(e, court_side=direction * e.court_side) for e in events]
    positions = {**_START_POS, 72: (0.0, -2.0, 0.05), 112: (1.0, 3.0, 0.05)}
    knots = {f: (x * direction, y * direction, z) for f, (x, y, z) in positions.items()}
    outcome = predict(events, knots)
    assert (
        outcome.terminal_cause,
        outcome.cause_detail,
        outcome.terminal_frame,
        outcome.winner_side,
    ) == ("other", "failed_to_clear_no_net", 72, direction)
    assert predict(events, knots, gap=slice(63, 65)).winner_side is None


def test_own_half_bounce_near_net_keeps_cause_and_winner_open() -> None:
    events = [*_START, event(72, "bounce", "bounce")]
    knots = {**_START_POS, 66: (0.0, -0.10, 0.8), 72: (0.0, -0.8, 0.05)}
    outcome = predict(events, knots)
    assert outcome.hold_reason == "self_court_bounce"
    assert outcome.winner_side is None


def test_probable_bounce_can_use_measured_vertical_reversal_for_line_call() -> None:
    events = [
        *_START,
        replace(event(70, "bounce", "bounce"), frame_uncertainty=4, status="probable"),
    ]
    knots = {
        **_START_POS,
        66: (1.0, 11.4, 0.45),
        68: (1.0, 11.8, 0.23),
        69: (1.0, 12.15, 0.12),
        70: (1.0, 12.35, 0.03),
        71: (1.0, 12.55, 0.14),
        73: (1.0, 12.85, 0.31),
    }
    outcome = predict(events, knots)
    assert (outcome.terminal_cause, outcome.winner_side, outcome.terminal_event_id) == (
        "out_long",
        1,
        "e70",
    )
    assert predict(events, knots, gap=slice(69, 70)).winner_side is None
    knots[69] = (1.0, 11.98, 0.12)
    assert predict(events, knots).hold_reason == "near_line"


@pytest.mark.parametrize(
    (
        "last_y",
        "rebound_z",
        "has_reply",
        "gap",
        "mode",
        "serve_in",
        "flight_error_m",
        "detailed_service_line",
    ),
    [
        (-6.30, 0.16, True, None, DETAILED_ANNOTATIONS, True, None, True),
        (-6.34, 0.16, True, None, DETAILED_ANNOTATIONS, False, None, True),
        (-6.30, 0.02, True, None, DETAILED_ANNOTATIONS, False, None, True),
        (-6.30, 0.16, False, None, DETAILED_ANNOTATIONS, False, None, True),
        (-6.30, 0.16, True, slice(40, 41), DETAILED_ANNOTATIONS, False, None, True),
        (-6.30, 0.16, True, slice(44, 45), DETAILED_ANNOTATIONS, False, 0.12, True),
        (-6.30, 0.16, True, None, "oracle_v4", False, None, True),
        (-6.30, 0.16, True, None, DETAILED_ANNOTATIONS, False, None, False),
    ],
    ids=[
        "all-samples-clear",
        "edge-sample-within-error",
        "bounce-not-corroborated",
        "missing-reply",
        "gap-before-reply",
        "bounded-gap-before-reply",
        "oracle-v4-unchanged",
        "detailed-service-line-disabled",
    ],
)
def test_detailed_service_in_requires_calibrated_margin_and_covered_return(
    last_y: float,
    rebound_z: float,
    has_reply: bool,
    gap: slice | None,
    mode: EvidenceMode,
    serve_in: bool,
    flight_error_m: float | None,
    detailed_service_line: bool,
) -> None:
    bounce = replace(_SERVE_LANDING, frame_uncertainty=1)
    reply = _RETURN if flight_error_m is None else replace(_RETURN, frame=50)
    events = [_SERVE, bounce]
    if has_reply:
        events.extend((reply, event(54, "net", "net_fault")))
    knots = {
        20: (2.0, 11.0, 2.0),
        33: (-1.9, -5.8, 0.45),
        34: (-1.9, -6.2, 0.30),
        35: (-1.9, -6.27, 0.16),
        36: (-2.0, -6.30, 0.033),
        37: (-2.0, last_y, rebound_z),
        38: (-2.05, -6.60, 2 * rebound_z - 0.033),
        42: (-2.4, -8.0, 0.85),
        54: (-1.0, 0.0, 0.6),
    }
    if flight_error_m is not None:
        knots[50] = (-2.7, -10.0, 1.1)
    ball = track(knots, gap=gap)
    if flight_error_m is not None:
        # The gap can be bounded in free flight before the measured reply.
        evidence = FlightEvidence(
            ball,
            events,
            SOFT_TENNIS_STANDARD,
            corroborate=True,
            flight_error_m=flight_error_m,
        )
        assert evidence.link_hold(bounce, reply) is None
    result = predict_point(
        ball,
        events,
        mode=mode,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        flight_error_m=flight_error_m,
        detailed_service_line=detailed_service_line,
    )
    [serve] = result.serve_attempts
    if serve_in:
        assert (serve.result, serve.outcome_event_id) == ("in", bounce.source_event_id)
        assert (
            result.winner_side,
            result.terminal_cause,
            result.terminal_event_id,
        ) == (
            1,
            "net_error",
            "e54",
        )
    else:
        assert (serve.result, serve.hold_reason) == ("unknown", "near_line")
        if mode == DETAILED_ANNOTATIONS:
            assert result.hold_reason == "near_line"
            assert result.winner_side is None


def test_resolved_out_winner_can_keep_out_direction_uncertain() -> None:
    event_window = replace(event(72, "bounce", "bounce"), frame_uncertainty=1)
    knots = {
        **_START_POS,
        71: (5.35, 12.8, 0.12),
        72: (5.49, 13.0, 0.04),
        73: (5.63, 13.2, 0.15),
    }
    outcome = predict([*_START, event_window], knots)
    assert (outcome.terminal_cause, outcome.winner_side, outcome.hold_reason) == (
        "unknown",
        1,
        None,
    )
    assert outcome.cause_hold_reason == "out_direction_uncertain"


def test_automatic_fault_can_resume_only_with_same_side_serve_candidate() -> None:
    # Both possible service boxes end at Y=6.4. Wrong-box side is immaterial.
    first = replace(_SERVE, frame_uncertainty=1)
    events = [
        first,
        event(36, "bounce"),
        event(44, "shot", side=-1),
        event(69, "shot", side=1),
        event(99, "net", "net_fault"),
    ]
    trajectory = track(
        {
            20: (0.0, 11.0, 2.0),
            36: (1.0, -7.7, 0.06),
            44: (1.0, -10.5, 0.8),
            69: (2.0, 11.0, 2.0),
            99: (0.0, 0.0, 0.85),
        }
    )
    held = predict_point(
        trajectory,
        events,
        mode="auto_events",
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
    )
    assert held.hold_reason == "service_fault_followed_by_return"
    decided = predict_point(
        trajectory,
        events,
        mode="auto_events",
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        retry_candidates={"e44", "e69"},
    )
    assert (decided.terminal_cause, decided.winner_side) == ("double_fault", -1)
    assert [
        (a.source_event_id, a.serve_number, a.fault_cause)
        for a in decided.serve_attempts
    ] == [
        ("e20", 1, "long"),
        ("e69", 2, "net"),
    ]
    unresolved = predict_point(
        trajectory,
        [*events[:3], event(55, "unknown"), *events[3:]],
        mode="auto_events",
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        retry_candidates={"e69"},
    )
    assert unresolved.winner_side is None
    assert unresolved.hold_reason == "serve_restart_unknown_contact"


def test_proven_out_precedes_an_unassigned_automatic_shot() -> None:
    candidate = event(96, "shot", side=0)
    bounce = event(72, "bounce", "bounce")
    knots = {**_START_POS, 72: (0.0, 14.0, 0.03), 96: (1.0, 17.0, 1.2)}
    outcome = predict([*_START, bounce, candidate], knots, mode="auto_events")
    assert (outcome.terminal_cause, outcome.winner_side) == ("out_long", 1)
    assert (
        predict([*_START, candidate], knots, mode="auto_events").hold_reason
        == "contact_side_unknown"
    )


def test_automatic_net_stop_tolerates_small_y_sign_change_at_the_net() -> None:
    events = [*_START, event(55, "net"), event(68, "bounce")]
    knots = {**_START_POS, 55: (0.0, 0.02, 0.9), 68: (0.0, 0.06, 0.04)}
    outcome = predict(events, knots, mode="auto_events")
    assert (outcome.terminal_cause, outcome.terminal_frame) == ("net_error", 55)
    knots[59] = (0.0, 0.8, 0.75)
    assert predict(events, knots, mode="auto_events").winner_side is None


def test_probable_service_let_uses_soft_tennis_tape_and_legal_bounce() -> None:
    let = replace(
        event(45, "net", "service_let"),
        status="probable",
        frame_uncertainty=1,
    )
    bounce = replace(event(65, "bounce", "bounce"), in_point=False)
    replay = event(105, "shot", "serve_overhead", 1)
    fault = event(125, "net", "net_fault")
    knots = {
        20: (2.0, 11.0, 2.6),
        43: (0.15, 0.8, 1.23),
        44: (0.05, 0.4, 1.18),
        45: (0.0, 0.02, 1.09),
        46: (-0.1, -0.1, 1.06),
        47: (-0.2, -0.24, 1.01),
        63: (-1.7, -3.8, 0.23),
        64: (-1.8, -3.9, 0.14),
        65: (-1.9, -4.0, 0.05),
        66: (-2.0, -4.1, 0.15),
        67: (-2.1, -4.2, 0.25),
        105: (2.0, 11.0, 2.5),
        125: (0.0, 0.1, 0.7),
    }
    events = [_SERVE, let, bounce, replay, fault]
    result = predict(events, knots)
    assert [
        (a.serve_number, a.replay_index, a.result) for a in result.serve_attempts
    ] == [
        (1, 0, "let"),
        (1, 1, "fault"),
    ]
    assert result.serve_attempts[0].corroborating_bounce_frame == 65
    assert result.hold_reason == "first_fault_without_second_serve"
    for f in (44, 45, 46):
        x, y, _ = knots[f]
        knots[f] = (x, y, 1.35)
    assert predict(events, knots).hold_reason == "serve_restart_unresolved"
