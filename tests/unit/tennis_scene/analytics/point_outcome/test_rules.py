from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import get_args

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.geometry import BallTrajectory, GeometryEvent
from src.tennis_scene.analytics.point_outcome.rules import (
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
    mode: InputMode = "oracle_v4",
) -> PointOutcome:
    return predict_point(
        track(knots, gap=gap),
        events,
        mode=mode,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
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


def test_first_fault_and_let_keep_separate_serve_numbers_across_dead_ball() -> None:
    fault = event(30, "net", "net_fault")
    dead = replace(event(34, "bounce"), in_point=False, excluded_reason="dead_ball")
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
    result = predict([_SERVE, fault, dead, second, let, replay, end], knots)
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
        predict([_SERVE, fault, dead, second, let], knots).hold_reason
        == "service_let_without_replay"
    )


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
