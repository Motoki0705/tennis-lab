from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import cast, get_args

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.geometry import (
    BallTrajectory,
    FittedRacketContact,
    GeometryEvent,
)
from src.tennis_scene.analytics.point_outcome import whole_clip
from src.tennis_scene.analytics.point_outcome.evidence import FlightEvidence
from src.tennis_scene.analytics.point_outcome.flight_bounds import (
    GAP_BOUNDARY_UNCERTAIN,
    GAP_CONTACT_POSSIBLE,
)
from src.tennis_scene.analytics.point_outcome.geometry import (
    TimingLanding,
    TimingShot,
)
from src.tennis_scene.analytics.point_outcome.rules import (
    DETAILED_ANNOTATIONS,
    EvidenceMode,
    InputMode,
    PointOutcome,
    predict_point,
)
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from src.utils.physics.ball.localization import EventEstimate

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
    mode: EvidenceMode = "annotation_oracle",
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
    ("landing", "trajectory_gap", "winner", "cause", "reason"),
    [
        ((0.0, 8.0, 0.04), None, -1, "unreturned", None),
        ((0.0, 13.0, 0.04), None, 1, "out_long", None),
        ((0.0, -3.0, 0.04), None, 1, "other", None),
        (None, None, None, "unknown", "point_truncated"),
        (
            (0.0, 8.0, 0.04),
            slice(90, 100),
            None,
            "unknown",
            "flight_gap_missing_measured_anchors",
        ),
    ],
    ids=["unreturned", "out", "own-half", "airborne", "unobserved-tail"],
)
def test_bounded_clip_uses_observed_terminal_landing(
    landing: XYZ | None,
    trajectory_gap: slice | None,
    winner: int | None,
    cause: str,
    reason: str | None,
) -> None:
    events = [*_START]
    knots = {**_START_POS, 139: (0.0, 9.5, 0.7)}
    if landing is not None:
        events.append(event(72, "bounce"))
        knots[72] = landing
    result = predict_point(
        track(knots, gap=trajectory_gap),
        events,
        mode="annotation_oracle",
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        one_point_per_clip=True,
    )
    assert (result.winner_side, result.terminal_cause, result.hold_reason) == (
        winner,
        cause,
        reason,
    )
    if cause == "unreturned":
        assert result.terminal_frame is None
        assert "e72" in result.evidence_event_ids
        assert result.decision is not None
        assert result.decision.observed_through_frame == 139


@pytest.mark.parametrize("same_end", [True, False])
def test_same_side_replay_keeps_first_service_call_and_next_number_open(
    same_end: bool,
) -> None:
    end = 1 if same_end else -1
    events = [
        _SERVE,
        _SERVE_LANDING,
        event(70, "shot", "serve_overhead", end),
        event(89, "bounce"),
        event(99, "shot", "groundstroke_forehand", -end),
        event(120, "net", "net_fault"),
    ]
    positions = {
        20: _START_POS[20],
        36: (-2.0, -6.37, 0.04),
        70: (2.0, 11.0 * end, 2.0),
        89: (-2.0, -4.0 * end, 0.04),
        99: (-2.0, -6.0 * end, 0.85),
        120: (-1.0, 0.0, 0.7),
    }
    result = predict_point(
        track(positions),
        events,
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        one_point_per_clip=True,
    )
    if same_end:
        assert (result.winner_side, result.terminal_cause) == (1, "net_error")
        assert [(a.serve_number, a.result) for a in result.serve_attempts] == [
            (1, "unknown"),
            (None, "unknown"),
        ]
        assert result.serve_attempts[1].hold_reason == "replay_service_line_unconfirmed"
        assert result.decision is not None
        assert result.decision.restarts[0].condition == "same_side_replay"
    else:
        assert result.winner_side is None
        assert result.hold_reason == "multiple_points_or_server_conflict"


@pytest.mark.parametrize("dropped_flight", [False, True], ids=["two-bounces", "return-label"])
def test_replay_cannot_discard_evidence_of_a_live_service(dropped_flight: bool) -> None:
    intervening = (
        event(53, "shot", "groundstroke_forehand", -1)
        if dropped_flight
        else event(53, "bounce", "bounce")
    )
    observations = track(
        {
            20: _START_POS[20],
            36: _START_POS[36],
            53: (-2, -6, 0.8 if dropped_flight else 0.04),
            70: (2, 11, 2),
            89: (-2, -4, 0.04),
            99: (-2, -8, 0.85),
            120: (0, 0, 0.7),
        },
        gap=slice(40, 51) if dropped_flight else None,
    )
    result = predict_point(
        observations,
        [
            _SERVE,
            _SERVE_LANDING,
            intervening,
            event(70, "shot", "serve_overhead", 1),
            event(89, "bounce"),
            event(99, "shot", "groundstroke_forehand", -1),
            event(120, "net", "net_fault"),
        ],
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        one_point_per_clip=True,
    )
    assert result.winner_side is None
    assert result.hold_reason == (
        "legal_serve_followed_by_serve" if dropped_flight else "multiple_points_or_server_conflict"
    )
    assert result.serve_attempts[0].result == "in"


@pytest.mark.parametrize(
    "rally_winner", [-1, 1], ids=["same-winner", "conflicting-winner"]
)
def test_near_line_second_serve_does_not_use_a_return_as_a_line_call(
    rally_winner: int,
) -> None:
    final = (
        event(123, "bounce") if rally_winner == -1 else event(123, "net", "net_fault")
    )
    events = [
        _SERVE,
        _SERVE_LANDING,
        event(70, "shot", "serve_overhead", 1),
        event(89, "bounce"),
        event(99, "shot", "groundstroke_forehand", -1),
        final,
    ]
    positions = {
        20: _START_POS[20],
        36: (-2.0, -7.7, 0.04),
        70: (2.0, 11.0, 2.0),
        89: (-2.0, -6.37, 0.04),
        99: (-2.0, -8.0, 1.0),
        123: (0.0, 3.5, 0.04) if rally_winner == -1 else (0.0, 0.0, 0.6),
    }
    result = predict_point(
        track(positions),
        events,
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        one_point_per_clip=True,
    )
    assert result.serve_attempts[1].result == "unknown"
    assert result.decision is not None and result.decision.line_margin_m is not None
    assert [row.serve_call for row in result.decision.hypotheses] == ["in", "fault"]
    assert result.terminal_cause == "unknown"
    if rally_winner == -1:
        assert result.winner_side == -1 and result.hold_reason is None
        assert result.cause_hold_reason == "near_line"
    else:
        assert result.winner_side is None and result.hold_reason == "near_line"
        assert result.decision.ranking_penalty(
            1, "in"
        ) < result.decision.ranking_penalty(-1, "fault")


@pytest.mark.parametrize(
    ("gap_end", "same_player", "missing", "winner"),
    [
        (69, True, False, 1),
        (70, True, False, None),
        (69, False, False, None),
        (69, True, True, None),
    ],
    ids=[
        "covered-retry-suffix",
        "nominal-contact-hidden",
        "different-server",
        "missing-3d",
    ],
)
def test_fault_residual_gap_cannot_erase_an_unobserved_replay_contact(
    gap_end: int, same_player: bool, missing: bool, winner: int | None
) -> None:
    events = [
        _SERVE,
        event(36, "net", "net_fault"),
        replace(event(70, "shot", "serve_overhead", 1), frame_uncertainty=3),
        event(89, "bounce"),
        event(99, "shot", "groundstroke_forehand", -1),
        event(120, "net", "net_fault"),
    ]
    trajectory = track(
        {
            20: _START_POS[20],
            36: (0.0, 0.0, 0.7),
            70: (2.0, 11.0, 2.0),
            89: (-2.0, -4.0, 0.04),
            99: (-2.0, -6.0, 0.85),
            120: (-1.0, 0.0, 0.7),
        },
        gap=slice(68, 69) if missing else None,
    )
    coverage = np.ones_like(trajectory.valid)
    coverage[55 : gap_end + 1] = False
    result = predict_point(
        replace(trajectory, event_coverage=coverage),
        events,
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        one_point_per_clip=True,
        dead_ball_windows=((55, gap_end),),
        serving_players={
            "e20": "server",
            "e70": "server" if same_player else "partner",
        },
    )
    assert result.winner_side == winner
    assert result.decision is not None
    if winner is not None:
        assert result.decision.restarts[0].contact_window == (70, 73)
        assert [(a.serve_number, a.result) for a in result.serve_attempts] == [
            (1, "fault"),
            (2, "unknown"),
        ]
    else:
        assert result.hold_reason in (
            "serve_restart_tracking_gap",
            "multiple_points_or_server_conflict",
        )


@pytest.mark.parametrize(
    ("missing", "reversal", "winner", "reason"),
    [
        (False, False, -1, None),
        (True, False, None, "flight_gap_missing_measured_anchors"),
        (False, True, None, "flight_gap_contact_possible"),
    ],
    ids=["continuous-after-landing", "no-3d", "possible-contact"],
)
def test_uncovered_tail_requires_measured_continuous_motion(
    missing: bool,
    reversal: bool,
    winner: int | None,
    reason: str | None,
) -> None:
    trajectory = track(
        {
            **_START_POS,
            72: (0.0, 6.0, 0.04),
            94: (0.0, 7.0, 0.04),
            98: (0.0, 8.0, 0.04) if reversal else (0.0, 7.1, 0.04),
            102: (0.0, 7.2, 0.04),
            139: (0.0, 8.0, 0.04),
        },
        gap=slice(98, 99) if missing else None,
    )
    coverage = np.ones_like(trajectory.valid)
    coverage[94:103] = False
    result = predict_point(
        replace(trajectory, event_coverage=coverage),
        [*_START, event(72, "bounce")],
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        one_point_per_clip=True,
    )
    assert (result.winner_side, result.hold_reason) == (winner, reason)


@pytest.mark.parametrize(
    ("missing_from", "shared", "last_contact", "winner", "reason"),
    [
        (137, 137, None, -1, None),
        (137, None, None, None, "flight_gap_missing_measured_anchors"),
        (136, 137, None, None, "flight_gap_missing_measured_anchors"),
        (137, 137, 138, None, GAP_CONTACT_POSSIBLE),
    ],
    ids=["footage-ends", "ball-lost", "ball-lost-before-the-end", "contact-seen-by-one-view"],
)
def test_the_tail_is_observed_until_the_footage_shared_by_the_views_ends(
    missing_from: int, shared: int | None, last_contact: int | None,
    winner: int | None, reason: str | None,
) -> None:
    trajectory = track(
        {**_START_POS, 72: (0.0, 6.0, 0.04), 139: (0.0, 8.0, 0.04)}, gap=slice(missing_from, None)
    )
    result = predict_point(
        replace(trajectory, event_coverage=trajectory.valid, shared_frames=shared),
        [*_START, event(72, "bounce")],
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        one_point_per_clip=True,
        unadopted_shot_frames=() if last_contact is None else (last_contact,),
    )
    assert (result.winner_side, result.hold_reason) == (winner, reason)
    if winner is not None:
        assert result.decision is not None
        assert result.decision.observed_through_frame == 136


@pytest.mark.parametrize(("shared", "observed"), [(137, True), (None, False)])
def test_no_unseen_serve_fits_after_the_shared_footage(shared: int | None, observed: bool) -> None:
    trajectory = track(_START_POS, gap=slice(137, None))
    evidence = FlightEvidence(
        replace(trajectory, event_coverage=trajectory.valid, shared_frames=shared),
        [_SERVE], SOFT_TENNIS_STANDARD, corroborate=False,
    )
    assert evidence.observed_until_last_possible_serve(_SERVE, ()) is observed
    # A shot that one view shows there still counts.
    assert not evidence.observed_until_last_possible_serve(_SERVE, (138,))


def test_a_reversal_at_the_end_of_the_shared_footage_is_still_a_possible_contact() -> None:
    knots = {**_START_POS, 72: (0, 6, 0.04), 135: (0, 7.2, 0.8), 136: (0, 7.1, 0.8)}
    trajectory = track(knots, gap=slice(137, None))
    coverage = trajectory.valid.copy()
    coverage[133:] = False
    result = predict_point(
        replace(trajectory, event_coverage=coverage, shared_frames=137),
        [*_START, event(72, "bounce")],
        mode="annotation_oracle",
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        one_point_per_clip=True,
    )
    assert (result.winner_side, result.hold_reason) == (None, GAP_CONTACT_POSSIBLE)


@pytest.mark.parametrize("what", ["excluded-window", "excluded-shot", "last-step-reversal", "straight-tail"])
def test_single_bounce_does_not_hide_possible_tail_contact(what: str) -> None:
    reversing = what == "last-step-reversal"
    trajectory = track(
        {
            **_START_POS,
            72: (0, 6, 0.04),
            131: (0, 6 + 8 / 30, 0.8),
            138: (0, 7.2, 0.8),
            139: (0, 7.2 + (-3 if reversing else 4) / 30, 0.8),
        }
    )
    coverage = np.ones_like(trajectory.valid)
    if what in ("last-step-reversal", "straight-tail"):
        coverage[134:] = False
    result = predict_point(
        replace(trajectory, event_coverage=coverage),
        [*_START, event(72, "bounce")],
        mode="annotation_oracle",
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        one_point_per_clip=True,
        excluded_contact_windows=((72, 139),) if what.startswith("excluded") else (),
        unadopted_shot_frames=(73,) if what == "excluded-shot" else None,
    )
    if what == "straight-tail":
        assert (result.winner_side, result.terminal_cause) == (-1, "unreturned")
    else:
        assert (result.winner_side, result.hold_reason) == (None, GAP_CONTACT_POSSIBLE)


@pytest.mark.parametrize(
    ("gap_start", "excluded_retry", "winner"),
    [(139, None, 1), (138, None, None), (140, 109, None), (140, 139, 1)],
    ids=["cannot-fit-another-scored-serve", "possible-unobserved-retry", "excluded-retry", "excluded-final-frame"],
)
def test_first_serve_fault_explanation_needs_room_for_a_scored_retry(
    gap_start: int, excluded_retry: int | None, winner: int | None
) -> None:
    trajectory = track(
        {
            **_START_POS,
            36: (-2.0, -6.37, 0.04),
            72: (0.0, 0.0, 0.6),
        }
    )
    coverage = np.ones_like(trajectory.valid)
    coverage[gap_start:] = False
    result = predict_point(
        replace(trajectory, event_coverage=coverage),
        [*_START, event(72, "net", "net_fault")],
        mode="auto_events",
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        one_point_per_clip=True,
        restart_blockers=() if excluded_retry is None else (excluded_retry,),
    )
    assert result.winner_side == winner
    [serve] = result.serve_attempts
    assert serve.serve_number == 1
    assert (serve.result, serve.hold_reason) == ("unknown", "near_line")


@pytest.mark.parametrize("two_bounces", [False, True])
def test_bounded_rule_does_not_restore_an_in_call_when_the_service_box_is_uncertain(
    monkeypatch: pytest.MonkeyPatch, two_bounces: bool,
) -> None:
    original = whole_clip.extract_geometry

    def ambiguous_service_box(*args, **kwargs):
        geometry = original(*args, **kwargs)
        [serve] = geometry.shots
        quality = dict(serve.quality)
        del quality["line_call_bounds_m"]
        quality["landing_context_reason"] = "service_box_side_unknown"
        return replace(geometry, shots=(replace(serve, quality=quality),))

    monkeypatch.setattr(whole_clip, "extract_geometry", ambiguous_service_box)
    events = [_SERVE, _SERVE_LANDING]
    if two_bounces:
        events.append(event(77, "bounce"))
    result = predict_point(
        track({20: _START_POS[20], 36: _START_POS[36], 139: (-2, -6, 0.04)}),
        events,
        mode="annotation_oracle",
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        one_point_per_clip=True,
    )
    assert result.winner_side is None
    [serve] = result.serve_attempts
    assert (serve.result, result.hold_reason) == ("unknown", "service_box_side_unknown")


@pytest.mark.parametrize(
    ("contact_x", "landing_x", "uncovered", "winner", "reason"),
    [
        ((2.0, 1.8), -2.0, slice(55, 70), 1, None),
        ((2.0, 1.8), 2.0, slice(55, 70), -1, None),
        ((0.1, -0.1), -2.0, slice(55, 70), None, "service_box_side_unknown"),
        ((0.3, 0.3), -2.0, slice(55, 70), None, "service_box_side_unknown"),
        ((0.3, 0.3), 2.0, slice(55, 70), None, "service_box_side_unknown"),
        ((2.0, 1.8), -2.0, slice(55, 71), None, "serve_restart_tracking_gap"),
    ],
    ids=[
        "ace", "double-fault", "around-the-centre-mark",
        "in-if-the-side-is-right", "out-if-the-side-is-right", "contact-hidden",
    ],
)
def test_service_side_comes_from_the_contact_frames_when_no_fit_of_the_contact_is_accepted(
    contact_x: tuple[float, float], landing_x: float, uncovered: slice,
    winner: int | None, reason: str | None,
) -> None:
    # The ball of the first serve is still in view until the second one is struck.
    # Without covered frames before the contact, no fit places it. Its frames can then
    # be off by as much as a rejected fit allows, which 0.3 m from the centre is not clear of.
    trajectory = track(
        {
            20: _START_POS[20],
            36: (0.0, 0.0, 0.7),
            60: (contact_x[0], 11.0, 2.0),
            70: (contact_x[0], 11.0, 2.0),
            71: (contact_x[1], 10.2, 1.9),
            89: (landing_x, -4.0, 0.04),
            139: (1.2 * landing_x, -9.0, 0.04),
        }
    )
    coverage = np.ones_like(trajectory.valid)
    coverage[uncovered] = False
    second = replace(event(70, "shot", "serve_overhead", 1), frame_uncertainty=1.0)
    result = predict_point(
        replace(trajectory, event_coverage=coverage),
        [_SERVE, event(36, "net", "net_fault"), second, event(89, "bounce")],
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        one_point_per_clip=True,
        dead_ball_windows=((55, uncovered.stop - 1),),
        serving_players={"e20": "server", "e70": "server"},
    )
    assert (result.winner_side, result.hold_reason) == (winner, reason)


def test_the_contact_frames_choose_a_side_only_without_a_fit_and_when_all_are_covered() -> None:
    trajectory = track({20: (2.0, 11.0, 2.0), 36: _START_POS[36], 139: (-2.0, -6.0, 0.04)})
    serve = replace(_SERVE, frame_uncertainty=1.0)
    fit = cast(EventEstimate, SimpleNamespace(fractional_frame=20.0))
    fitted = FittedRacketContact(
        "e20", 20, "shot", "serve_overhead", 1.0, 1, "certain", 20.0, fit=fit
    )
    hidden = np.ones_like(trajectory.valid)
    hidden[19] = False
    quality = {"match_format": "doubles", "landing_context_reason": "service_box_side_unknown"}

    def call(shot: GeometryEvent, coverage: NDArray[np.bool_]) -> tuple[set[str], str | None]:
        evidence = FlightEvidence(
            replace(trajectory, event_coverage=coverage), [shot, _SERVE_LANDING],
            SOFT_TENNIS_STANDARD, corroborate=False, flight_error_m=0.12,
        )
        landing = TimingLanding(_SERVE_LANDING, trajectory.xyz(36))
        return evidence.landing(TimingShot(shot, 1, landing, quality), _SERVE_LANDING)

    assert call(serve, trajectory.valid) == ({"in"}, None)
    # The fit lies within its error of the centre mark, whatever its frames show.
    assert call(fitted, trajectory.valid) == (set(), "service_box_side_unknown")
    assert call(serve, hidden) == (set(), "service_box_side_unknown")


@pytest.mark.parametrize("unknown_contact", [False, True])
def test_dead_ball_after_a_known_let_does_not_advance_service_number(
    unknown_contact: bool,
) -> None:
    first_end = event(36, "net", "service_let")
    second = event(70, "shot", "serve_overhead", 1)
    events = [_SERVE, first_end, second, event(88, "net", "net_fault")]
    if unknown_contact:
        events.insert(2, event(59, "unknown"))
    trajectory = track(
        {
            20: _START_POS[20],
            36: (0.0, 0.0, 0.9),
            70: (2.0, 11.0, 2.0),
            88: (0.0, 0.0, 0.7),
        },
        gap=slice(50, 61),
    )
    result = predict_point(
        trajectory,
        events,
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        one_point_per_clip=True,
        serving_players={"e20": "server", "e70": "server"},
    )
    assert result.winner_side is None
    if unknown_contact:
        assert result.hold_reason == "serve_restart_unknown_contact"
    else:
        assert result.hold_reason == "first_fault_without_second_serve"
        assert [
            (attempt.serve_number, attempt.result) for attempt in result.serve_attempts
        ] == [
            (1, "let"),
            (1, "fault"),
        ]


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
        bounded_contacts=True,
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
        bounded_contacts=True,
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
        bounded_contacts=True,
    )
    held = predict_point(
        ball,
        events,
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        bounded_contacts=True,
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
        bounded_contacts=True,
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
        bounded_contacts=True,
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
    net = event(113, "net", "net_fault" if mode == "annotation_oracle" else None)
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
    net = event(55, "net", "net_in" if mode == "annotation_oracle" else None)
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
    [("dead_ball", ()), ("annotation exclusion annotation", ("e34",))],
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
    end = event(113, "net", "net_fault" if mode == "annotation_oracle" else None)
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
        "bounded_gap",
        "bounded_contacts",
    ),
    [
        (-6.30, 0.16, True, None, DETAILED_ANNOTATIONS, True, False, True),
        (-6.34, 0.16, True, None, DETAILED_ANNOTATIONS, False, False, True),
        (-6.30, 0.02, True, None, DETAILED_ANNOTATIONS, False, False, True),
        (-6.30, 0.16, False, None, DETAILED_ANNOTATIONS, False, False, True),
        (-6.30, 0.16, True, slice(40, 41), DETAILED_ANNOTATIONS, False, False, True),
        (-6.30, 0.16, True, slice(44, 45), DETAILED_ANNOTATIONS, False, True, True),
        (-6.30, 0.16, True, None, "annotation_oracle", False, False, False),
        (-6.30, 0.16, True, None, DETAILED_ANNOTATIONS, False, False, False),
    ],
    ids=[
        "all-samples-clear",
        "edge-sample-within-error",
        "bounce-not-corroborated",
        "missing-reply",
        "gap-before-reply",
        "bounded-gap-before-reply",
        "annotation-oracle",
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
    bounded_gap: bool,
    bounded_contacts: bool,
) -> None:
    bounce = replace(_SERVE_LANDING, frame_uncertainty=1)
    reply = replace(_RETURN, frame=50) if bounded_gap else _RETURN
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
    if bounded_gap:
        knots[50] = (-2.7, -10.0, 1.1)
    ball = track(knots, gap=gap)
    if bounded_gap:
        # The gap can be bounded in free flight before the measured reply.
        evidence = FlightEvidence(
            ball,
            events,
            SOFT_TENNIS_STANDARD,
            corroborate=True,
            flight_error_m=0.12,
            interval_timing=True,
        )
        assert evidence.link_hold(bounce, reply) is None
    result = predict_point(
        ball,
        events,
        mode=mode,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        bounded_contacts=bounded_contacts,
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


def test_bounded_auto_uses_a_replay_already_supported_by_the_rule_stream() -> None:
    retry = event(70, "shot", side=1)
    events = [_SERVE, event(36, "bounce"), retry, event(89, "bounce")]
    ball = track(
        {
            20: _START_POS[20],
            36: (-2.0, -7.7, 0.04),
            70: (2.0, 11.0, 2),
            89: (-2.0, -4.0, 0.04),
            139: (-2.0, -8.0, 0.6),
        }
    )
    result = predict_point(
        ball,
        events,
        mode="auto_events",
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        retry_candidates={retry.source_event_id},
        one_point_per_clip=True,
    )
    assert (result.winner_side, result.terminal_cause) == (1, "unreturned")
    assert [
        (a.source_event_id, a.serve_number, a.result) for a in result.serve_attempts
    ] == [
        ("e20", 1, "fault"),
        ("e70", 2, "in"),
    ]
    assert retry.subtype is None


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
