"""Apply measured contact and landing guards on the point's original frame grid."""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil, floor

import numpy as np

from src.tennis_scene.analytics.geometry import (
    BallTrajectory,
    GeometryEvent,
    ShotGeometry,
    analysis_xyz,
    diagonal_service_box,
    landing_line_call,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.tennis_scene.ball_events.rules import (
    DEFAULT_THRESHOLDS,
    BallEvent,
    analyze_ball_events,
)

LINE_GUARD_M = 0.15
CONTACT_TIME_GUARD_FRAMES = 1
OUT_CALLS = frozenset(("out_long", "out_wide", "out_both"))
OUT_DIRECTION_UNCERTAIN = "out_direction_uncertain"


class FlightEvidence:
    def __init__(
        self,
        track: BallTrajectory,
        events: Sequence[GeometryEvent],
        profile: CourtNetProfile,
        *,
        corroborate: bool,
        interval_timing: bool = False,
    ) -> None:
        self.track = track
        self.profile = profile
        self.interval_timing = interval_timing
        self.measured = track.valid.copy()
        if track.event_coverage is not None:
            self.measured &= track.event_coverage
        if track.estimated is not None:
            self.measured &= ~track.estimated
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

    def link_hold(self, start: GeometryEvent, end: GeometryEvent) -> str | None:
        if not (self.contact_is_supported(start) and self.contact_is_supported(end)):
            return "uncertain_contact"
        if start.upper >= end.lower:
            return "ambiguous_event_order"
        if not self.covers(*self.flight_span(start, end)):
            return "tracking_gap"
        return None

    def flight_span(self, start: GeometryEvent, end: GeometryEvent) -> tuple[int, int]:
        if self.interval_timing:
            return ceil(start.lower), floor(end.upper)
        return start.frame, end.frame

    def lands_across_net(self, shot: GeometryEvent, bounce: GeometryEvent) -> bool:
        first, last = self.flight_span(bounce, bounce)
        y = self.track.positions[first : last + 1, 1]
        return self.covers(first, last) and bool(
            (shot.court_side * y < -LINE_GUARD_M).all()
        )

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

    def line_calls(
        self,
        shot: GeometryEvent,
        bounce: GeometryEvent,
        *,
        left: float,
        right: float,
        far: float,
    ) -> tuple[set[str], str | None]:
        first, last = self.window(bounce)
        if not self.covers(first, last):
            return set(), "tracking_gap"
        calls = set()
        for frame in range(first, last + 1):
            xyz = analysis_xyz(self.track.xyz(frame), shot.court_side)
            if xyz is None or xyz[1] <= 0:
                return set(), "uncertain_landing"
            margin, label = landing_line_call(
                xyz[0], xyz[1], left, right, far, self.profile.ball_radius_m
            )
            if abs(margin) <= LINE_GUARD_M:
                return set(), "near_line"
            calls.add(label)
        return calls, None

    def landing(
        self, geometry: ShotGeometry, bounce: GeometryEvent
    ) -> tuple[set[str], str | None]:
        shot = geometry.shot_event
        if reason := self.link_hold(shot, bounce):
            return set(), reason
        landing = geometry.landing
        if landing.bounce_event != bounce or landing.position is None:
            return set(), landing.missing_reason or "landing_unavailable"
        bounds = geometry.quality.get("line_call_bounds_m")
        if bounds is not None:
            return self.line_calls(
                shot,
                bounce,
                left=bounds["left"],
                right=bounds["right"],
                far=bounds["far"],
            )

        reason = geometry.quality.get("landing_context_reason") or "uncertain_landing"
        if reason == "service_box_side_unknown":
            # A ball outside the union misses either diagonal service box.
            half_width = self.profile.singles_width_m / 2
            calls, hold = self.line_calls(
                shot,
                bounce,
                left=-half_width,
                right=half_width,
                far=self.profile.service_line_m,
            )
            if calls and calls <= OUT_CALLS:
                return calls, None
            if hold:
                return set(), hold
        return set(), reason

    def own_half_bounce(self, shot: GeometryEvent, bounce: GeometryEvent) -> bool:
        """Find a landing before the ball even reaches the net neighborhood."""
        start, end = self.window(shot)[0], self.window(bounce)[1]
        if self.link_hold(shot, bounce) or not self.covers(start, end):
            return False
        approach = -shot.court_side * self.track.positions[start : end + 1, 1]
        return bool((approach < -DEFAULT_THRESHOLDS.net_plane_tolerance_m).all())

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
        shot: GeometryEvent,
        contact: GeometryEvent,
        replay: GeometryEvent,
    ) -> int | None:
        """Corroborate a probable let with tape contact and a legal first bounce."""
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
            or not self.covers(
                self.flight_span(shot, shot)[0],
                landing.frame + CONTACT_TIME_GUARD_FRAMES,
            )
        ):
            return None
        start, end = self.window(shot)
        if not self.covers(start, end):
            return None
        contact_x = -shot.court_side * self.track.positions[start : end + 1, 0]
        if (contact_x > self.profile.ball_radius_m).all():
            side = 1
        elif (contact_x < -self.profile.ball_radius_m).all():
            side = -1
        else:
            return None
        left, right = diagonal_service_box(self.profile, side)
        bounce = GeometryEvent(
            f"observed:bounce:{landing.frame}",
            landing.frame,
            "bounce",
            frame_uncertainty=CONTACT_TIME_GUARD_FRAMES,
        )
        calls, _ = self.line_calls(
            shot,
            bounce,
            left=left,
            right=right,
            far=self.profile.service_line_m,
        )
        return landing.frame if calls == {"in"} else None

    def stopped_at_net(
        self, shot: GeometryEvent, net: GeometryEvent, bounce: GeometryEvent
    ) -> bool:
        """Use the net contact and a covered subsequent landing to confirm a stop."""
        if self.link_hold(net, bounce) is not None:
            return False
        first, last = self.window(net)
        if not self.covers(first, last):
            return False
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
            return False
        end = floor(bounce.upper)
        if not self.covers(first, end):
            return False
        start = first if self.interval_timing else net.frame
        departure = -shot.court_side * self.track.positions[start : end + 1, 1]
        return bool((departure <= DEFAULT_THRESHOLDS.net_plane_tolerance_m).all())
