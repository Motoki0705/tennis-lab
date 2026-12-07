"""Timing-window geometry used by the existing point rules."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, floor
from typing import Any

import numpy as np

from src.tennis_scene.analytics.geometry import (
    SERVE_SUBTYPES,
    XYZ,
    BallTrajectory,
    BoolArray,
    FittedRacketContact,
    FlightArc,
    GeometryEvent,
    MatchFormat,
    NetPlaneCrossing,
    _arcs,
    _crossings,
    _landing_event,
    _x_side,
    analysis_xyz,
    diagonal_service_box,
    geometry_coverage,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile


@dataclass(frozen=True, slots=True)
class TimingLanding:
    bounce_event: GeometryEvent | None = None
    position: XYZ | None = None
    missing_reason: str | None = None


@dataclass(frozen=True, slots=True)
class TimingShot:
    shot_event: GeometryEvent
    flight_arc_index: int
    landing: TimingLanding
    quality: dict[str, Any]


@dataclass(frozen=True, slots=True)
class TimingGeometry:
    shots: tuple[TimingShot, ...]
    crossings: tuple[NetPlaneCrossing, ...]


def _adjacent_pair(arc: FlightArc, *, outgoing: bool) -> tuple[int, int] | None:
    if not arc.sample_runs:
        return None
    if outgoing:
        first, last = arc.sample_runs[0]
        if first == arc.sample_bounds[0] and first + 1 <= min(last, arc.shot_end_frame):
            return first, first + 1
    else:
        first, last = arc.sample_runs[-1]
        if last == arc.sample_bounds[1] and first < last:
            return last - 1, last
    return None


def _timing_position(
    track: BallTrajectory, event: GeometryEvent, coverage: BoolArray,
    before: FlightArc, after: FlightArc,
) -> XYZ | None:
    if event.center == event.frame:
        if track.valid[event.frame] and coverage[event.frame]:
            return track.xyz(event.frame)
        return None
    pairs = [
        pair
        for pair in (_adjacent_pair(before, outgoing=False), _adjacent_pair(after, outgoing=True))
        if pair is not None
    ]
    for first, last in sorted(pairs, key=lambda pair: min(abs(f - event.center) for f in pair)):
        if min(abs(first - event.center), abs(last - event.center)) < 1:
            left, right = np.asarray(track.xyz(first)), np.asarray(track.xyz(last))
            x, y, z = left + (event.center - first) * (right - left)
            return float(x), float(y), float(z)
    return None


def _service_side(
    track: BallTrajectory, shot: GeometryEvent, arcs: Sequence[FlightArc],
    index: int, coverage: BoolArray, radius: float,
) -> int:
    if isinstance(shot, FittedRacketContact):
        fit = shot.fit
        return _x_side(fit.position_xyz_m[0] * -shot.court_side, fit.error_xyz_m[0], radius) if shot.court_side else 0
    lo, hi = ceil(shot.lower), floor(shot.upper)
    # The existing service rule requires every frame in the time window.
    if (
        shot.frame_uncertainty is None or shot.lower < 0
        or shot.upper > len(track.valid) - 1 or not shot.court_side
        or not (track.valid[lo : hi + 1] & coverage[lo : hi + 1]).all()
    ):
        return 0
    contact = _timing_position(track, shot, coverage, arcs[index], arcs[index + 1])
    if contact is None:
        return 0
    xs = [track.xyz(frame)[0] * -shot.court_side for frame in range(lo, hi + 1)]
    if shot.center != shot.frame:
        xs.append(contact[0] * -shot.court_side)
    if not xs:
        return 0
    low, high = min(xs), max(xs)
    side = _x_side(low, 0.0, radius)
    return side if side == _x_side(high, 0.0, radius) else 0


def _timing_shot(
    track: BallTrajectory, events: Sequence[GeometryEvent], index: int,
    arcs: Sequence[FlightArc], coverage: BoolArray,
    profile: CourtNetProfile, match_format: MatchFormat,
) -> TimingShot:
    shot = events[index]
    target, reason = _landing_event(track, events, index, coverage, require_event_samples=True)
    quality: dict[str, Any] = {"match_format": match_format}
    landing = TimingLanding(missing_reason=reason)
    if target is not None and reason is None:
        bounce = events[target]
        position = _timing_position(track, bounce, coverage, arcs[target], arcs[target + 1])
        if position is None:
            landing = TimingLanding(missing_reason="tracking_gap")
        else:
            xyz = analysis_xyz(position, shot.court_side)
            if xyz is None:
                landing = TimingLanding(bounce, position)
                quality["landing_context_reason"] = "hitter_side_unknown"
            elif xyz[1] <= 0:
                landing = TimingLanding(missing_reason="self_court_bounce")
            else:
                landing = TimingLanding(bounce, position)
                width = profile.singles_width_m if match_format == "singles" else profile.doubles_width_m
                if shot.subtype in SERVE_SUBTYPES:
                    side = _service_side(track, shot, arcs, index, coverage, profile.ball_radius_m)
                    if side:
                        left, right = diagonal_service_box(profile, side)
                        quality["line_call_bounds_m"] = {
                            "left": left, "right": right, "far": profile.service_line_m,
                        }
                    else:
                        quality["landing_context_reason"] = "service_box_side_unknown"
                else:
                    quality["line_call_bounds_m"] = {
                        "left": -width / 2, "right": width / 2, "far": profile.half_length,
                    }
    return TimingShot(shot, index + 1, landing, quality)


def timing_geometry(
    track: BallTrajectory, events: Sequence[GeometryEvent],
    *, profile: CourtNetProfile, match_format: MatchFormat,
) -> TimingGeometry:
    """Build the original landing-region evidence for the point rule engine."""
    coverage = geometry_coverage(track, events, match_format)
    arcs = _arcs(track, events, coverage)
    shots = tuple(
        _timing_shot(track, events, index, arcs, coverage, profile, match_format)
        for index, event in enumerate(events)
        if event.kind == "shot" and event.in_point
    )
    times = {shot.shot_event.source_event_id: shot.shot_event.center / track.fps for shot in shots}
    return TimingGeometry(shots, _crossings(track, arcs, profile, times))
