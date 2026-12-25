"""Apply measured contact and landing guards on the point's original frame grid."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from math import ceil, floor

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.geometry import (
    SERVE_SUBTYPES,
    BallTrajectory,
    FittedRacketContact,
    GeometryEvent,
    ShotGeometry,
    analysis_xyz,
    diagonal_service_box,
    landing_line_call,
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
from src.tennis_scene.analytics.point_outcome.geometry import TimingShot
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
from src.utils.physics.ball.localization import MAX_SAMPLE_RESIDUAL_M

LINE_GUARD_M = 0.15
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
        last_frame, last_shared = len(self.measured) - 1, self.track.last_shared_frame
        # A new shot on the final frame cannot have a later deciding contact.
        frames = (
            self.unadopted_shot_frames if possible_restarts is None else possible_restarts
        )
        return (
            not self._unadopted_shot_in(serve.upper, last_frame - 1, frames)
            and bool(self.positions_observed[last_shared])
            and self.covers(ceil(serve.lower), last_shared - 1)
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
        last_shared = self.track.last_shared_frame
        if not 0 <= first <= last <= last_shared:
            return str(GAP_MISSING_ANCHORS)
        if reason := self.refinement_hold(first, last):
            return reason
        window = max(1, round(self.track.fps * DEFAULT_THRESHOLDS.velocity_window_s))
        start, stop = max(0, first - window), min(last_shared, last + window) + 1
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
        first, last = floor(bounce.upper) + 1, self.track.last_shared_frame
        if first > last:
            return "no_decisive_contact"
        if reason := self.refinement_hold(first, last):
            return reason
        # One view is enough to annotate a contact, so these count until the last frame.
        if self._unadopted_shot_in(
            bounce.lower, len(self.measured) - 1, self.unadopted_shot_frames
        ):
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

    def lands_across_net(
        self, shot: GeometryEvent, bounce: GeometryEvent, *, error_m: float = 0.0
    ) -> bool:
        limit = -LINE_GUARD_M - error_m
        if not self.interval_timing:
            return bool(shot.court_side * self.track.xyz(bounce.frame)[1] < limit)
        first, last = self.flight_span(bounce, bounce)
        y = self.track.positions[first : last + 1, 1]
        return self.covers(first, last) and bool((shot.court_side * y < limit).all())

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
        guard_m: float = LINE_GUARD_M,
        error_m: float = 0.0,
    ) -> tuple[set[str], str | None]:
        first, last = self.window(bounce)
        if not self.covers(first, last):
            return set(), self.contact_gap_reason()
        calls = set()
        for frame in range(first, last + 1):
            xyz = analysis_xyz(self.track.xyz(frame), shot.court_side)
            if xyz is None or xyz[1] <= 0:
                return set(), "uncertain_landing"
            if xyz[1] <= error_m:
                return set(), GAP_BOUNDARY_UNCERTAIN
            margin, label = landing_line_call(
                xyz[0], xyz[1], left, right, far, self.profile.ball_radius_m
            )
            if abs(margin) <= guard_m:
                return set(), "near_line"
            if abs(margin) <= guard_m + error_m:
                return set(), GAP_BOUNDARY_UNCERTAIN
            calls.add(label)
            if error_m and label in OUT_CALLS:
                # Direction can vary within an otherwise unambiguous out call.
                for x in (xyz[0] - error_m, xyz[0] + error_m):
                    for y in (xyz[1] - error_m, xyz[1] + error_m):
                        _, direction = landing_line_call(
                            x, y, left, right, far, self.profile.ball_radius_m
                        )
                        calls.add(direction)
        return calls, None

    def _service_box(
        self, serve: GeometryEvent, error_m: float
    ) -> tuple[tuple[float, float, float] | None, str | None]:
        """Pick the diagonal box when the ball stays on one side during the contact."""
        first, last = ceil(serve.lower), floor(serve.upper)
        if not self.covers(first, last):
            return None, self.contact_gap_reason()
        x = -serve.court_side * self.track.positions[first : last + 1, 0]
        guard = self.profile.ball_radius_m + error_m
        if (x > guard).all():
            side = 1
        elif (x < -guard).all():
            side = -1
        else:
            return None, "service_box_side_unknown"
        left, right = diagonal_service_box(self.profile, side)
        return (left, right, self.profile.service_line_m), None

    def _recovered_landing_bounds(
        self,
        geometry: TimingShot | ShotGeometry,
        bounce: GeometryEvent,
        error_m: float,
    ) -> tuple[tuple[float, float, float] | None, str | None]:
        shot = geometry.shot_event
        start, end = self.window(bounce)
        if not self.covers(start, end) or not self.measured[bounce.frame]:
            return None, self.contact_gap_reason()
        contacts = [
            event for event in self.events if shot.frame <= event.frame <= bounce.frame
        ]
        if any(a.upper >= b.lower for a, b in pairwise(contacts)):
            return None, "ambiguous_event_order"
        first, last = self.flight_span(bounce, bounce)
        y = -shot.court_side * self.track.positions[first : last + 1, 1].astype(
            np.float64, copy=False
        )
        if (y < -error_m).all():
            return None, "self_court_bounce"
        if not (y > error_m).all():
            return None, GAP_BOUNDARY_UNCERTAIN
        if shot.subtype not in SERVE_SUBTYPES:
            width = (
                self.profile.singles_width_m
                if geometry.quality["match_format"] == "singles"
                else self.profile.doubles_width_m
            )
            return (-width / 2, width / 2, self.profile.half_length), None
        return self._service_box(shot, error_m)

    def landing(
        self,
        geometry: TimingShot | ShotGeometry,
        bounce: GeometryEvent,
        *,
        guard_m: float = LINE_GUARD_M,
    ) -> tuple[set[str], str | None]:
        shot = geometry.shot_event
        if reason := self.link_hold(shot, bounce):
            return set(), reason
        landing = geometry.landing
        error_m = self.gap_error(*self.flight_span(shot, bounce)) or 0.0
        if landing.bounce_event != bounce or landing.position is None:
            if self.gaps is None or landing.missing_reason != "tracking_gap":
                return set(), landing.missing_reason or "landing_unavailable"
            box, reason = self._recovered_landing_bounds(geometry, bounce, error_m)
        elif bounds := geometry.quality.get("line_call_bounds_m"):
            box = bounds["left"], bounds["right"], bounds["far"]
            reason = None
        else:
            box = None
            reason = (
                geometry.quality.get("landing_context_reason") or "uncertain_landing"
            )
            if (
                reason == "service_box_side_unknown"
                and shot.frame_uncertainty is not None
                and not isinstance(shot, FittedRacketContact)
                and geometry.quality.get("contact_analysis_xyz_m") is None
            ):
                # No fit places the contact: the ball leaves a single flight by too much,
                # or the previous ball is in view until then. The frames of the contact
                # can still show the side, at a distance that such an error cannot bridge.
                box, _ = self._service_box(shot, max(error_m, MAX_SAMPLE_RESIDUAL_M))
        if box is not None:
            return self.line_calls(
                shot,
                bounce,
                left=box[0],
                right=box[1],
                far=box[2],
                guard_m=guard_m,
                error_m=error_m,
            )

        if reason == "service_box_side_unknown":
            # A ball outside the union misses either diagonal service box.
            half_width = self.profile.singles_width_m / 2
            calls, hold = self.line_calls(
                shot,
                bounce,
                left=-half_width,
                right=half_width,
                far=self.profile.service_line_m,
                error_m=error_m,
            )
            if calls and calls <= OUT_CALLS:
                return calls, None
            if hold:
                return set(), hold
        return set(), reason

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
