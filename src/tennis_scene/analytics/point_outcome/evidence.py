"""Check contact links and fitted landing evidence for the point rules."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from math import ceil, floor

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.geometry import (
    BallTrajectory,
    EventPosition,
    GeometryEvent,
    ShotGeometry,
    _fit_event,
    _position_at_event,
    analysis_xyz,
    diagonal_service_box,
    landing_error_xy,
    landing_position_calls,
)
from src.tennis_scene.analytics.point_outcome.flight_bounds import (
    GAP_BOUNDARY_UNCERTAIN,
    GAP_CONTACT_POSSIBLE,
    GAP_MISSING_ANCHORS,
    FlightGaps,
    continuous_motion,
    measured_frames,
    observed_positions,
)
from src.tennis_scene.analytics.point_outcome.sequence_settings import (
    CONTACT_TIME_GUARD_FRAMES,
    FLIGHT_MEASUREMENT_ERROR_M,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.tennis_scene.ball_events.rules import (
    DEFAULT_THRESHOLDS,
    BallEvent,
    analyze_ball_events,
)

OUT_CALLS = frozenset(("out_long", "out_wide", "out_both"))
OUT_DIRECTION_UNCERTAIN = "out_direction_uncertain"


def landing_error_m(geometry: ShotGeometry) -> float | None:
    """Summarize the fitted interval for the scalar decision evidence."""
    error = geometry.quality.get("line_call_error_xy_m")
    return None if error is None else max(float(error[0]), float(error[1]))


class FlightEvidence:
    def __init__(
        self,
        track: BallTrajectory,
        events: Sequence[GeometryEvent],
        profile: CourtNetProfile,
        *,
        corroborate: bool,
        flight_error_m: float | None = None,
        excluded_contact_windows: Sequence[tuple[float, float]] = (),
        interval_timing: bool = False,
        use_uncovered_motion: bool = False,
        ball_out_of_reach: NDArray[np.bool_] | None = None,
        unadopted_shot_frames: Sequence[int] | None = None,
    ) -> None:
        self.track = track
        self.profile = profile
        self.events = events
        self.interval_timing = interval_timing
        self.use_uncovered_motion = use_uncovered_motion
        self.measured = measured_frames(track)
        self.positions_observed = observed_positions(track)
        self.contact_windows = excluded_contact_windows
        self.unadopted_shot_frames = unadopted_shot_frames
        self.ball_out_of_reach = ball_out_of_reach
        self.gaps = (
            FlightGaps(
                track,
                self.measured,
                events,
                profile,
                flight_error_m,
                excluded_contact_windows=excluded_contact_windows,
            )
            if flight_error_m is not None
            else None
        )
        self.observed: list[BallEvent] = []
        self.matches: dict[str, BallEvent] = {}
        if corroborate:
            self.observed, _ = analyze_ball_events(
                np.asarray(track.positions, dtype=np.float32), self.measured, track.fps
            )
            for event in events:
                if not event.in_point:
                    continue
                matches = [
                    candidate
                    for candidate in self.observed
                    if candidate.kind == event.kind
                    and event.lower <= candidate.frame <= event.upper
                    and "spans_ball_gap" not in candidate.flags
                ]
                if len(matches) == 1:
                    self.matches[event.source_event_id] = matches[0]

    def contact_is_supported(self, event: GeometryEvent) -> bool:
        status: str | None = event.status
        if status == "probable":
            return event.source_event_id in self.matches
        return status != "uncertain"

    def covers(self, first: int, last: int) -> bool:
        return 0 <= first <= last < len(self.measured) and bool(
            self.measured[first : last + 1].all()
        )

    def contact_gap_reason(self) -> str:
        return GAP_CONTACT_POSSIBLE if self.gaps is not None else "tracking_gap"

    def _unadopted_shot_in(
        self, first: float, last: float, frames: Sequence[int] | None
    ) -> bool:
        if frames is not None:
            return any(first <= frame <= last for frame in frames)
        # Callers with only interval evidence cannot tell where in it an
        # unclassified contact occurred.
        return any(low <= last and first <= high for low, high in self.contact_windows)

    def observed_until_last_possible_serve(
        self, serve: GeometryEvent, possible_restarts: Sequence[int] | None
    ) -> bool:
        """Exclude a hidden retry with an observed outcome on the same frame grid."""
        last_frame = len(self.measured) - 1
        # A new shot on the final frame cannot have a later deciding contact.
        frames = (
            self.unadopted_shot_frames if possible_restarts is None else possible_restarts
        )
        return (
            not self._unadopted_shot_in(serve.upper, last_frame - 1, frames)
            and bool(self.positions_observed[last_frame])
            and self.covers(ceil(serve.lower), last_frame - 1)
        )

    def gap_error(self, first: int, last: int) -> float | None:
        if self.gaps is not None and not self.covers(first, last):
            error_m: float = self.gaps.error_m
            return error_m
        return None

    def refinement_hold(self, first: int, last: int) -> str | None:
        return next((
            reason for start, stop, reason in self.track.refinement_gaps
            if first <= start and stop - 1 <= last
        ), None)

    def _motion_hold(
        self, first: int, last: int, *, allow_ground: bool = False
    ) -> str | None:
        if not 0 <= first <= last < len(self.measured):
            return str(GAP_MISSING_ANCHORS)
        if reason := self.refinement_hold(first, last):
            return reason
        window = max(1, round(self.track.fps * DEFAULT_THRESHOLDS.velocity_window_s))
        start, stop = max(0, first - window), min(len(self.measured), last + window + 1)
        if not self.positions_observed[start:stop].all():
            return str(GAP_MISSING_ANCHORS)
        if any(low <= last and first <= high for low, high in self.contact_windows):
            return str(GAP_CONTACT_POSSIBLE)
        if not continuous_motion(
            self.track,
            first,
            last,
            window=window,
            measurement_error_m=FLIGHT_MEASUREMENT_ERROR_M,
            ball_radius_m=self.profile.ball_radius_m,
            allow_ground=allow_ground,
        ):
            return str(GAP_CONTACT_POSSIBLE)
        return None

    def unreturned_tail_hold(self, bounce: GeometryEvent) -> str | None:
        """Check the tail after the observed first legal bounce."""
        first, last = floor(bounce.upper) + 1, len(self.measured) - 1
        if first > last:
            return "no_decisive_contact"
        if reason := self.refinement_hold(first, last):
            return reason
        if self._unadopted_shot_in(bounce.lower, last, self.unadopted_shot_frames):
            return str(GAP_CONTACT_POSSIBLE)
        if not self.positions_observed[first : last + 1].all():
            return str(GAP_MISSING_ANCHORS)
        coverage = self.track.event_coverage
        if coverage is None:
            return self._motion_hold(first, last, allow_ground=True)
        missing = np.flatnonzero(~coverage[first : last + 1]) + first
        if len(missing):
            for group in np.split(missing, np.flatnonzero(np.diff(missing) != 1) + 1):
                low, high = int(group[0]), int(group[-1])
                reach = self.ball_out_of_reach
                if reach is not None and reach[low : high + 1].all():
                    continue
                if reason := self._motion_hold(low, high, allow_ground=True):
                    return reason
        return None

    def tracking_hold(
        self, first: int, last: int, *, y_limit: tuple[int, float] | None = None
    ) -> str | None:
        # A contact at either endpoint may have separate detector evidence.
        # A wholly interior rejected window cannot certify a continuous flight.
        if reason := self.refinement_hold(first + 1, last - 1):
            return reason
        if self.covers(first, last):
            return None
        if not 0 <= first <= last < len(self.measured):
            return GAP_MISSING_ANCHORS if self.gaps is not None else "tracking_gap"
        if self.gaps is None:
            if self.use_uncovered_motion and y_limit is None:
                return self._motion_hold(first, last)
            return "tracking_gap"
        for low, high in self.gaps.runs(first, last):
            coverage = self.track.event_coverage
            if (
                self.use_uncovered_motion
                and coverage is not None
                and not coverage[low : high + 1].all()
            ):
                if reason := self._motion_hold(low, high):
                    return reason
                if y_limit is not None:
                    sign, limit = y_limit
                    y = self.track.positions[low : high + 1, 1]
                    if (sign * y + FLIGHT_MEASUREMENT_ERROR_M >= limit).any():
                        return str(GAP_BOUNDARY_UNCERTAIN)
                continue
            _, gap_reason = self.gaps.certify(low, high, y_limit=y_limit)
            if gap_reason is not None:
                return str(gap_reason)
        return None

    def link_hold(self, start: GeometryEvent, end: GeometryEvent) -> str | None:
        if not (self.contact_is_supported(start) and self.contact_is_supported(end)):
            return "uncertain_contact"
        if start.upper >= end.lower:
            return "ambiguous_event_order"
        return self.tracking_hold(*self.flight_span(start, end))

    def crosses_in_gap(self, shot: GeometryEvent, reply: GeometryEvent) -> bool:
        if self.gaps is None:
            return False
        for first, last in self.gaps.runs(*self.flight_span(shot, reply)):
            envelope, _ = self.gaps.certify(first, last)
            if envelope is not None and self.gaps.crosses_above_net(
                envelope, shot.court_side
            ):
                return True
        return False

    def flight_span(self, start: GeometryEvent, end: GeometryEvent) -> tuple[int, int]:
        if self.interval_timing:
            return ceil(start.lower), floor(end.upper)
        return start.frame, end.frame

    def fitted_bounce(self, bounce: GeometryEvent) -> EventPosition | None:
        """Fit a second bounce or an independently detected let bounce."""
        events = self.events
        if bounce in events:
            index = events.index(bounce)
        else:
            index = bisect_left(events, bounce.center, key=lambda event: event.center)
            events = (*events[:index], bounce, *events[index:])
        fit = _fit_event(self.track, events, index, self.measured, self.profile)
        return _position_at_event(self.track, fit)

    def lands_across_net(
        self, shot: GeometryEvent, bounce: GeometryEvent, *, error_m: float = 0.0
    ) -> bool:
        position = self.fitted_bounce(bounce)
        if position is None:
            return False
        _, dy = landing_error_xy(position)
        return bool(-shot.court_side * position.xyz[1] > dy + error_m)

    def window(self, event: GeometryEvent) -> tuple[int, int]:
        start, end = ceil(event.lower), floor(event.upper)
        match = self.matches.get(event.source_event_id)
        if (
            not self.interval_timing
            and match is not None
            and match.kind in ("bounce", "shot")
        ):
            start = max(start, match.frame - CONTACT_TIME_GUARD_FRAMES)
            end = min(end, match.frame + CONTACT_TIME_GUARD_FRAMES)
        return start, end

    def landing(
        self,
        geometry: ShotGeometry,
        bounce: GeometryEvent,
    ) -> tuple[set[str], str | None]:
        shot = geometry.shot_event
        if reason := self.link_hold(shot, bounce):
            return set(), reason
        xyz = geometry.analysis_landing_xyz
        if geometry.landing.bounce_event != bounce or xyz is None:
            return set(), (
                geometry.landing.missing_reason
                or geometry.quality.get("landing_context_reason")
                or "landing_unavailable"
            )
        extra = self.gap_error(*self.flight_span(shot, bounce)) or 0.0
        dx, dy = geometry.quality["line_call_error_xy_m"]
        error_xy = dx + extra, dy + extra
        context = geometry.quality.get("landing_context_reason")
        if context == "service_box_side_unknown":
            # A ball outside the union misses either diagonal service box.
            half_width = self.profile.singles_width_m / 2
            calls = set(landing_position_calls(
                *xyz[:2], error_xy, -half_width, half_width,
                self.profile.service_line_m, self.profile.ball_radius_m,
            ))
            return (calls, None) if calls and calls <= OUT_CALLS else (set(), context)
        bounds = geometry.quality["line_call_bounds_m"]
        calls = set(landing_position_calls(
            *xyz[:2], error_xy, bounds["left"], bounds["right"], bounds["far"],
            self.profile.ball_radius_m,
        ))
        if calls == {"self_court"}:
            return set(), "self_court_bounce"
        if "self_court" in calls or ("in" in calls and len(calls) > 1):
            return set(), (
                GAP_BOUNDARY_UNCERTAIN if extra
                else "uncertain_landing" if "self_court" in calls
                else "near_line"
            )
        return calls, None

    def own_half_bounce_hold(
        self, shot: GeometryEvent, bounce: GeometryEvent
    ) -> str | None:
        """Find a landing before the ball even reaches the net neighborhood."""
        start, end = self.window(shot)[0], self.window(bounce)[1]
        sign, limit = -shot.court_side, -DEFAULT_THRESHOLDS.net_plane_tolerance_m
        reason = self.link_hold(shot, bounce) or self.tracking_hold(
            start, end, y_limit=(sign, limit)
        )
        if reason:
            return reason if self.gaps is not None else "self_court_bounce"
        covered = self.measured[start : end + 1]
        approach = sign * self.track.positions[start : end + 1, 1][covered]
        return None if (approach < limit).all() else "self_court_bounce"

    def _touches_tape(self, shot: GeometryEvent, contact: GeometryEvent) -> bool:
        first, last = self.window(contact)
        width = max(1, round(self.track.fps * DEFAULT_THRESHOLDS.velocity_window_s))
        if self.interval_timing and not self.covers(first - width, last + width):
            return False
        stretch = self.track.positions
        hits = 0
        for frame in range(first, last + 1):
            if not self.covers(frame - width, frame + width):
                continue
            x, y, z = self.track.xyz(frame)
            if (
                not self.profile.crossing_in_net_span(x)
                or abs(y) > DEFAULT_THRESHOLDS.net_plane_tolerance_m
                or abs(z - self.profile.net_height_at_x(x)) > self.profile.ball_radius_m
            ):
                continue
            entering = shot.court_side * (stretch[frame - width, 1] - y)
            leaving = shot.court_side * (y - stretch[frame + width, 1])
            if (
                entering * self.track.fps / width
                >= DEFAULT_THRESHOLDS.net_min_incoming_y_mps
                and 0
                < leaving
                <= entering * DEFAULT_THRESHOLDS.net_max_tape_speed_retention
            ):
                hits += 1
        if self.interval_timing:
            # Samples away from the tape cannot be the time of a tape contact.
            return hits == 1
        return hits > 0

    def service_let_bounce(
        self,
        geometry: ShotGeometry,
        contact: GeometryEvent,
        replay: GeometryEvent,
    ) -> int | None:
        """Corroborate a probable let with tape contact and a legal first bounce."""
        shot = geometry.shot_event
        if (
            replay.court_side != shot.court_side
            or shot.upper >= contact.lower
            or not self.contact_is_supported(shot)
            or not self._touches_tape(shot, contact)
        ):
            return None
        landing = next(
            (
                event
                for event in self.observed
                if contact.upper < event.frame < replay.lower
                and "spans_ball_gap" not in event.flags
            ),
            None,
        )
        if (
            landing is None
            or landing.kind != "bounce"
            or (
                self.gaps is not None
                and not self.covers(
                    landing.frame - CONTACT_TIME_GUARD_FRAMES,
                    landing.frame + CONTACT_TIME_GUARD_FRAMES,
                )
            )
            or self.tracking_hold(
                self.flight_span(shot, shot)[0],
                landing.frame + CONTACT_TIME_GUARD_FRAMES,
            )
        ):
            return None
        side = geometry.quality["contact_x_side"]
        if not side:
            return None
        left, right = diagonal_service_box(self.profile, side)
        matches = [
            event for event in self.events
            if event.kind == "bounce" and event.lower <= landing.frame <= event.upper
        ]
        if len(matches) > 1:
            return None
        bounce = matches[0] if matches else GeometryEvent(
            f"observed:bounce:{landing.frame}", landing.frame, "bounce",
            frame_uncertainty=CONTACT_TIME_GUARD_FRAMES,
        )
        position = self.fitted_bounce(bounce)
        if position is None or (xyz := analysis_xyz(position.xyz, shot.court_side)) is None:
            return None
        calls = landing_position_calls(
            *xyz[:2], landing_error_xy(position), left, right,
            self.profile.service_line_m, self.profile.ball_radius_m,
        )
        return landing.frame if calls == ["in"] else None

    def net_stop_hold(
        self, shot: GeometryEvent, net: GeometryEvent, bounce: GeometryEvent
    ) -> str | None:
        """Use the net contact and a covered subsequent landing to confirm a stop."""
        if reason := self.link_hold(net, bounce):
            return reason
        first, last = self.window(net)
        if not self.covers(first, last):
            return self.contact_gap_reason()
        contact_samples = []
        for frame in range(first, last + 1):
            x, y, z = self.track.xyz(frame)
            contact_samples.append(
                self.profile.crossing_in_net_span(x)
                and abs(y) <= DEFAULT_THRESHOLDS.net_plane_tolerance_m
                and z <= self.profile.net_height_at_x(x) + self.profile.ball_radius_m
            )
        contact_supported = (
            all(contact_samples) if self.interval_timing else any(contact_samples)
        )
        if not contact_supported:
            return "net_stop_unobserved"
        end = floor(bounce.upper)
        sign, limit = -shot.court_side, DEFAULT_THRESHOLDS.net_plane_tolerance_m
        if reason := self.tracking_hold(first, end, y_limit=(sign, limit)):
            return reason
        start = first if self.interval_timing else net.frame
        covered = self.measured[start : end + 1]
        departure = sign * self.track.positions[start : end + 1, 1][covered]
        return None if (departure <= limit).all() else "net_stop_unobserved"
