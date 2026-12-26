"""Shot and flight geometry from a masked court-coordinate ball track."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from itertools import islice, pairwise
from math import atan2, ceil, floor, hypot, isfinite
from typing import Any, Literal, TypeAlias, TypeVar

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.tennis_scene.analytics.shot_analysis import (
    CONTACT_ZONE_VERSION,
    LEGACY_CONTACT_ZONE_VERSION,
    TRAJECTORY_VERSION,
    ContactZoneEvidence,
    ContactZoneVersion,
    TrajectoryPoint,
    contact_zone,
    contact_zone_boundary_distance,
)
from src.tennis_scene.ball_event_labels import (
    EVENT_CLASSES_V4,
    EVENT_STATUS,
    EVENT_SUBTYPES_BY_KIND_V4,
    EVENT_SUBTYPES_V4,
)
from src.utils.physics.ball.localization import EventEstimate, EventFit, fit_ball_event

DEFINITION_VERSION = "s4_geometry.v6"
TIMING_COMPARISON = "timing_comparison"
# Rows measured over an event's timing window.
LEGACY_DEFINITION_VERSIONS = ("s4_geometry.v2", "s4_geometry.v3", "s4_geometry.v4")
# Rows with fitted events. v5 ranked each candidate time on its own samples.
FITTED_DEFINITION_VERSIONS = ("s4_geometry.v5", DEFINITION_VERSION)
READABLE_DEFINITION_VERSIONS = (*LEGACY_DEFINITION_VERSIONS, *FITTED_DEFINITION_VERSIONS)
LEGACY_BIN_VERSION = "s4_bins.v2"
BIN_VERSION = "s4_bins.v3"
MIN_LINE_MARGIN_M = 0.15
# Training-split p90 (0.071 m) for the height residual before pinning Z.
LINE_HEIGHT_UNCERTAINTY_M = 0.075
# Quadratic air drag per unit mass. The lighter soft-tennis ball loses
# more speed for the same cross section.
_DRAG_PER_M = {"soft_tennis": 0.035, "tennis": 0.018}
HEIGHT_BIN_WIDTH_M = 0.5
DEPTH_BIN_EDGES_M = (0.0, 2.0, 4.0)
DEPTH_BINS = ("out-long", "0-2m", "2-4m", "4m+")
LANES = ("left", "center", "right")
SERVE_SUBTYPES = ("serve_overhead", "serve_underhand")
STOP_SUBTYPES = ("net_fault", "service_let")

XYZ: TypeAlias = tuple[float, float, float]
GeometrySource = Literal["observed", "estimated"]
CrossingStatus = Literal[
    "crossed", "no_crossing_confirmed", "unknown_gap", "not_applicable"
]
MatchFormat = Literal["singles", "doubles"]
BoolArray: TypeAlias = NDArray[np.bool_]
_GeometryRow = TypeVar("_GeometryRow", bound=Mapping[str, Any])


def readable_geometry(row: Mapping[str, Any]) -> bool:
    """Match each supported definition to the bins it actually supplied."""
    definition = row["definition_version"]
    if definition not in READABLE_DEFINITION_VERSIONS:
        return False
    expected = BIN_VERSION if definition in FITTED_DEFINITION_VERSIONS else LEGACY_BIN_VERSION
    if row["bin_version"] != expected:
        raise ValueError(f"Geometry {definition} requires {expected}, got {row['bin_version']}")
    zone = row.get("quality_json", {}).get("contact_zone")
    if zone is not None and zone["version"] != contact_zone_version(expected):
        raise ValueError(f"Geometry {definition} has an incompatible contact-zone version")
    return True


def _single_geometry_bin_version(rows: Sequence[Mapping[str, Any]]) -> str:
    versions = {str(row["bin_version"]) for row in rows}
    if len(versions) > 1:
        raise ValueError("Geometry uses mixed bin versions; refresh geometry for the whole match")
    if len({row["definition_version"] for row in rows}.intersection(FITTED_DEFINITION_VERSIONS)) > 1:
        raise ValueError("Geometry uses mixed definition versions; refresh geometry for the whole match")
    return next(iter(versions), BIN_VERSION)


def geometry_bin_version(rows: Sequence[Mapping[str, Any]]) -> str:
    return _single_geometry_bin_version([row for row in rows if readable_geometry(row)])


def readable_geometry_by_event(rows: Sequence[_GeometryRow]) -> dict[int, _GeometryRow]:
    """Select one supported row per event, with a consistent bin version."""
    supported = [row for row in rows if readable_geometry(row)]
    _single_geometry_bin_version(supported)
    by_event = {row["ball_event_id"]: row for row in supported}
    if len(by_event) != len(supported):
        raise ValueError("Geometry requires a single current S4 profile per ball event")
    return by_event


def contact_zone_version(bin_version: str) -> ContactZoneVersion:
    if bin_version == LEGACY_BIN_VERSION:
        return LEGACY_CONTACT_ZONE_VERSION
    if bin_version == BIN_VERSION:
        return CONTACT_ZONE_VERSION
    raise ValueError(f"Unsupported geometry bin version: {bin_version}")


@dataclass(frozen=True, slots=True)
class GeometryEvent:
    source_event_id: str
    frame: int
    kind: str
    subtype: str | None = None
    frame_uncertainty: float | None = 0.0
    court_side: int = 0
    status: str | None = None
    fractional_frame: float | None = None
    in_point: bool = True
    point_id: int | None = None
    point_end_frame: int | None = None
    excluded_reason: str | None = None

    def __post_init__(self) -> None:
        if (
            not self.source_event_id.strip()
            or type(self.frame) is not int
            or self.frame < 0
        ):
            raise ValueError(
                "Events require a source ID and non-negative original frame"
            )
        if self.kind not in EVENT_CLASSES_V4:
            raise ValueError(f"Unsupported geometry event kind: {self.kind}")
        allowed = EVENT_SUBTYPES_BY_KIND_V4[EVENT_CLASSES_V4.index(self.kind)]
        if self.subtype is not None and self.subtype not in (
            EVENT_SUBTYPES_V4[value] for value in allowed
        ):
            raise ValueError(
                f"Event subtype {self.subtype!r} does not match {self.kind}"
            )
        if self.court_side not in (-1, 0, 1) or (
            self.kind != "shot" and self.court_side
        ):
            raise ValueError("A shot's court side must be -1, 0 or +1")
        if self.status is not None and self.status not in EVENT_STATUS:
            raise ValueError(f"Invalid event status: {self.status}")
        if self.excluded_reason is not None and (
            not self.excluded_reason.strip() or self.in_point
        ):
            raise ValueError(
                "An excluded event requires a reason and cannot be in point"
            )
        if self.frame_uncertainty is not None and (
            not isfinite(self.frame_uncertainty) or self.frame_uncertainty < 0
        ):
            raise ValueError("Event uncertainty must be finite and non-negative")
        if self.fractional_frame is not None and (
            not isfinite(self.fractional_frame)
            or abs(self.fractional_frame - self.frame) > 0.5
        ):
            raise ValueError("Fractional event time must round to the original frame")

    @property
    def center(self) -> float:
        return (
            float(self.frame)
            if self.fractional_frame is None
            else self.fractional_frame
        )

    @property
    def lower(self) -> float:
        return self.center - (self.frame_uncertainty or 0.0)

    @property
    def upper(self) -> float:
        return self.center + (self.frame_uncertainty or 0.0)


@dataclass(frozen=True, slots=True)
class FittedRacketContact(GeometryEvent):
    """A detector contact with one shared localization for downstream consumers."""

    fit: EventEstimate = field(kw_only=True)

    def __post_init__(self) -> None:
        GeometryEvent.__post_init__(self)
        if self.kind != "shot" or self.fractional_frame != self.fit.fractional_frame:
            raise ValueError("Racket contact must carry the time of its fit")


@dataclass(frozen=True, slots=True)
class BallTrajectory:
    positions: NDArray[np.floating[Any]]
    valid: BoolArray
    fps: float
    event_coverage: BoolArray | None = None
    estimated: BoolArray | None = None
    refinement_gaps: tuple[tuple[int, int, str], ...] = ()
    # Later frames lie after the footage that the views of the ball have in common.
    shared_frames: int | None = None

    def __post_init__(self) -> None:
        if (
            self.positions.ndim != 2
            or self.positions.shape[1] != 3
            or len(self.positions) == 0
            or not np.issubdtype(self.positions.dtype, np.floating)
            or not isfinite(self.fps)
            or self.fps <= 0
        ):
            raise ValueError(
                "Expected a non-empty floating-point (T, 3) track and positive fps"
            )
        for mask in (self.valid, self.event_coverage, self.estimated):
            if mask is not None and (
                mask.shape != (len(self.positions),) or mask.dtype != np.bool_
            ):
                raise ValueError("Trajectory masks must be Boolean and have shape (T,)")
        if not np.isfinite(self.positions[self.valid]).all():
            raise ValueError("Valid ball samples must be finite")
        if self.estimated is not None and (self.estimated & ~self.valid).any():
            raise ValueError("Estimated samples must be valid")
        if any(not 0 <= start < stop <= len(self.valid) or not reason
               for start, stop, reason in self.refinement_gaps):
            raise ValueError("Invalid unconfirmed contact refinement window")
        if self.shared_frames is not None and not 0 < self.shared_frames <= len(self.valid):
            raise ValueError("Shared footage must end within the trajectory")

    @property
    def last_shared_frame(self) -> int:
        """The end of the clip for rules that require the ball in view until the end."""
        return (len(self.valid) if self.shared_frames is None else self.shared_frames) - 1

    def source(self, frames: Sequence[int]) -> GeometrySource:
        if self.estimated is not None and self.estimated[list(frames)].any():
            return "estimated"
        return "observed"

    def xyz(self, frame: int) -> XYZ:
        x, y, z = self.positions[frame]
        return float(x), float(y), float(z)


@dataclass(frozen=True, slots=True)
class FlightArc:
    arc_index: int
    start_event: GeometryEvent | None
    end_event: GeometryEvent | None
    shot_event: GeometryEvent | None
    start_frame: int
    end_frame: int
    valid_frame_count: int
    total_frame_count: int
    source_kind: GeometrySource
    sample_bounds: tuple[int, int]
    sample_runs: tuple[tuple[int, int], ...]
    shot_end_frame: int
    shot_boundary_reason: str | None

    def quality_record(self) -> dict[str, Any]:
        return {
            "sample_bounds_inclusive": list(self.sample_bounds),
            "sample_runs_inclusive": [list(run) for run in self.sample_runs],
            "shot_evidence_end_frame": self.shot_end_frame,
            "shot_boundary_reason": self.shot_boundary_reason,
        }


@dataclass(frozen=True, slots=True)
class EventPosition:
    fit: EventEstimate
    source_kind: GeometrySource

    @property
    def xyz(self) -> XYZ:
        xyz: XYZ = self.fit.position_xyz_m
        return xyz

    @property
    def used_frames(self) -> tuple[int, ...]:
        frames: tuple[int, ...] = self.fit.frames
        return frames


@dataclass(frozen=True, slots=True)
class OneSidedSpeed:
    velocity_mps: XYZ
    frames: tuple[int, ...]
    source_kind: GeometrySource

    @property
    def speed_mps(self) -> float:
        return hypot(*self.velocity_mps)


@dataclass(frozen=True, slots=True)
class NetPlaneCrossing:
    arc_index: int
    crossing_index: int
    status: CrossingStatus
    source_kind: GeometrySource
    is_primary: bool = False
    fractional_frame: float | None = None
    time_s: float | None = None
    time_to_net_s: float | None = None
    x_m: float | None = None
    y_m: float | None = None
    z_center_m: float | None = None
    direction_y: int | None = None
    crossing_in_net_span: bool | None = None
    net_height_m: float | None = None
    net_clearance_center_m: float | None = None
    net_clearance_bottom_m: float | None = None
    used_frames: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class Landing:
    bounce_event: GeometryEvent | None = None
    position: EventPosition | None = None
    depth_m: float | None = None
    lane: str | None = None
    course: str | None = None
    line_margin_m: float | None = None
    result: str = "not_applicable"
    missing_reason: str | None = None
    depth_bin: str | None = None


@dataclass(frozen=True, slots=True)
class ShotGeometry:
    shot_event: GeometryEvent
    flight_arc_index: int
    contact_time_s: float
    contact_position: EventPosition | None
    analysis_contact_xyz: XYZ | None
    incoming: OneSidedSpeed | None
    outgoing: OneSidedSpeed | None
    outgoing_heading_rad: float | None
    landing: Landing
    analysis_landing_xyz: XYZ | None
    bins: dict[str, str]
    quality: dict[str, Any]

    @property
    def contact_height_m(self) -> float | None:
        return None if self.contact_position is None else self.contact_position.xyz[2]


@dataclass(frozen=True, slots=True)
class GeometryResult:
    arcs: tuple[FlightArc, ...]
    shots: tuple[ShotGeometry, ...]
    crossings: tuple[NetPlaneCrossing, ...]
    profile: CourtNetProfile


def analysis_xyz(xyz: XYZ, hitter_side: int) -> XYZ | None:
    """Rotate both horizontal axes so the opponent's court is on +Y."""
    x, y, z = xyz
    if hitter_side == -1:
        return xyz
    if hitter_side == 1:
        return -x, -y, z
    return None


def _runs(mask: BoolArray, start: int, end: int) -> tuple[tuple[int, int], ...]:
    if start > end:
        return ()
    edges = np.flatnonzero(np.diff(mask[start : end + 1], prepend=False, append=False))
    return tuple(
        (start + int(a), start + int(b) - 1)
        for a, b in zip(edges[::2], edges[1::2], strict=True)
    )


def _different_point(shot: GeometryEvent, event: GeometryEvent) -> bool:
    return shot.point_id != event.point_id and event.in_point


def _arcs(
    track: BallTrajectory,
    events: Sequence[GeometryEvent],
    coverage: BoolArray,
) -> tuple[FlightArc, ...]:
    sampled = track.valid & coverage
    for event in events:
        sampled[max(0, ceil(event.lower)) : floor(event.upper) + 1] = False

    final_frame = len(track.valid) - 1
    active: GeometryEvent | None = None
    after_let = False
    arcs: list[FlightArc] = []
    boundaries = (None, *events, None)
    for index, (start, end) in enumerate(pairwise(boundaries)):
        first = 0 if start is None else start.frame
        last = final_frame if end is None else end.frame
        lo = 0 if start is None else floor(start.upper) + 1
        hi = final_frame if end is None else ceil(end.lower) - 1
        runs = _runs(sampled, lo, hi)

        if start is not None:
            if start.kind == "shot":
                active = start if start.in_point else None
                after_let = False
            elif (
                not start.in_point
                or start.kind == "unknown"
                or start.subtype == "net_fault"
                or (after_let and start.kind == "bounce")
                or (active is not None and _different_point(active, start))
            ):
                active = None
            elif start.subtype == "service_let":
                after_let = True

        shot_end, boundary_reason = last, None
        if active is not None:
            if active.point_end_frame is not None and active.point_end_frame < last:
                shot_end = active.point_end_frame
                boundary_reason = "point_boundary"
            if (
                end is not None
                and _different_point(active, end)
                and boundary_reason is None
            ):
                # The interval between known points has no reliable shot attribution.
                shot_end, boundary_reason = first - 1, "point_boundary"
            gaps = np.flatnonzero(~coverage[first : shot_end + 1])
            if gaps.size:
                shot_end, boundary_reason = (
                    first + int(gaps[0]) - 1,
                    "event_coverage_gap",
                )
            if boundary_reason is None and end is not None and end.excluded_reason:
                boundary_reason = "excluded_contact"

        valid = track.valid[first : last + 1]
        arcs.append(
            FlightArc(
                index,
                start,
                end,
                active,
                first,
                last,
                int(valid.sum()),
                len(valid),
                track.source(range(first, last + 1)),
                (lo, hi),
                runs,
                shot_end,
                boundary_reason,
            )
        )
        if boundary_reason is not None:
            active = None
    return tuple(arcs)


def _position_at_event(
    track: BallTrajectory,
    fit: EventFit,
) -> EventPosition | None:
    estimate = fit.estimate
    return None if estimate is None else EventPosition(estimate, track.source(estimate.frames))


def _fit_event(
    track: BallTrajectory,
    events: Sequence[GeometryEvent],
    index: int,
    coverage: BoolArray,
    profile: CourtNetProfile,
) -> EventFit:
    event = events[index]
    if isinstance(event, FittedRacketContact):
        return EventFit(event.fit)
    return fit_ball_event(
        track.positions,
        track.valid,
        fps=track.fps,
        center_frame=event.center,
        frame_uncertainty=event.frame_uncertainty,
        first_frame=0 if index == 0 else floor(events[index - 1].upper) + 1,
        last_frame=(
            len(track.valid) - 1 if index + 1 == len(events)
            else ceil(events[index + 1].lower) - 1
        ),
        drag_per_m=_DRAG_PER_M[profile.sport_type],
        covered=coverage,
        bounce_height_m=profile.ball_radius_m if event.kind == "bounce" else None,
    )


def _crossings_in_run(
    track: BallTrajectory,
    first: int,
    last: int,
) -> list[tuple[float, XYZ, int, tuple[int, ...]]]:
    """Report sign changes once, including exact-zero samples or a zero run."""
    ys = track.positions[first : last + 1, 1]
    nonzero = np.flatnonzero(ys) + first
    hits: list[tuple[float, XYZ, int, tuple[int, ...]]] = []
    for a, b in pairwise(nonzero.tolist()):
        xa, ya, za = track.xyz(a)
        xb, yb, zb = track.xyz(b)
        if (ya < 0) == (yb < 0):
            continue
        direction = 1 if yb > 0 else -1
        if b == a + 1:
            fraction = -ya / (yb - ya)
            xyz = (xa + fraction * (xb - xa), 0.0, za + fraction * (zb - za))
            frame = a + fraction
        else:
            # A zero run brackets a transition but does not resolve the instant
            # of departure. Use its entry time and preserve the whole bracket.
            frame = float(a + 1)
            xyz = track.xyz(a + 1)
        hits.append((frame, xyz, direction, tuple(range(a, b + 1))))
    return hits


def _crossings(
    track: BallTrajectory,
    arcs: Sequence[FlightArc],
    profile: CourtNetProfile,
    contact_times: Mapping[str, float],
) -> tuple[NetPlaneCrossing, ...]:
    rows: list[NetPlaneCrossing] = []
    primaries: set[str] = set()
    for arc in arcs:
        shot = arc.shot_event
        if shot is None:
            rows.append(
                NetPlaneCrossing(arc.arc_index, 0, "not_applicable", arc.source_kind)
            )
            continue

        hits = [
            hit
            for first, last in arc.sample_runs
            for hit in _crossings_in_run(track, first, min(last, arc.shot_end_frame))
        ]
        if not hits:
            # Completeness covers the nominal endpoints as well. A possible
            # transition in an excluded contact window is an unknown crossing.
            y = track.positions[arc.start_frame : arc.end_frame + 1, 1]
            status: CrossingStatus = "unknown_gap"
            if (
                arc.end_event is not None
                and arc.end_event.kind != "unknown"
                and arc.end_event.in_point
                and arc.shot_boundary_reason is None
                and arc.valid_frame_count == arc.total_frame_count
                and any(last > first for first, last in arc.sample_runs)
                and y[0] != 0
                and y[-1] != 0
                and not (np.any(y < 0) and np.any(y > 0))
            ):
                status = "no_crossing_confirmed"
            rows.append(NetPlaneCrossing(arc.arc_index, 0, status, arc.source_kind))
            continue

        for index, (frame, (x, y_pos, z), direction, used_frames) in enumerate(hits):
            primary = (
                direction == -shot.court_side and shot.source_event_id not in primaries
            )
            if primary:
                primaries.add(shot.source_event_id)
            crossing_time = frame / track.fps
            contact_time = contact_times.get(shot.source_event_id)
            height = profile.net_height_at_x(x)
            rows.append(
                NetPlaneCrossing(
                    arc.arc_index,
                    index,
                    "crossed",
                    track.source(used_frames),
                    is_primary=primary,
                    fractional_frame=frame,
                    time_s=crossing_time,
                    time_to_net_s=crossing_time - contact_time
                    if primary and contact_time is not None and contact_time <= crossing_time
                    else None,
                    x_m=x,
                    y_m=y_pos,
                    z_center_m=z,
                    direction_y=direction,
                    crossing_in_net_span=profile.crossing_in_net_span(x),
                    net_height_m=height,
                    net_clearance_center_m=z - height,
                    net_clearance_bottom_m=z - height - profile.ball_radius_m,
                    used_frames=used_frames,
                )
            )
    return tuple(rows)


def _x_side(x: float, error_m: float, radius: float) -> int:
    if x - error_m > radius:
        return 1
    return -1 if x + error_m < -radius else 0


def diagonal_service_box(
    profile: CourtNetProfile, contact_x_side: int
) -> tuple[float, float]:
    """Return the X bounds of the diagonal box in hitter-normalized coordinates."""
    half_width = profile.singles_width_m / 2
    if contact_x_side == 1:
        return -half_width, 0.0
    if contact_x_side == -1:
        return 0.0, half_width
    raise ValueError("A diagonal service box requires a resolved contact X side")


def landing_line_call(
    x: float,
    y: float,
    left: float,
    right: float,
    far: float,
    radius: float,
) -> tuple[float, str]:
    """Return the signed ball-to-line margin and direction for a landing box."""
    wide, long = min(x - left, right - x), min(y, far - y)
    if wide >= 0 and long >= 0:
        return min(wide, long) + radius, "in"
    margin = radius - hypot(min(0.0, wide), min(0.0, long))
    if margin >= -1e-12:
        return max(margin, 0.0), "in"
    if wide < 0 and long < 0:
        return margin, "out_both"
    return margin, "out_wide" if wide < 0 else "out_long"


def _landing_position_calls(
    x: float, y: float, error_xy: tuple[float, float],
    left: float, right: float, far: float, radius: float,
) -> list[str]:
    """Enumerate line calls possible within an axis-aligned position interval."""
    dx, dy = error_xy
    xmin, xmax = x - dx, x + dx
    ymin, ymax = y - dy, y + dy
    calls = ["self_court"] if ymin <= 0 else []
    if ymax <= 0:
        return calls

    # On the receiving half, find the closest point to the rectangle. Then
    # check the farthest possible excursions in each out direction.
    ymin = max(0.0, ymin)
    near_x, near_y = max(0.0, left - xmax, xmin - right), max(0.0, ymin - far)
    far_x, far_y = max(0.0, left - xmin, xmax - right), max(0.0, ymax - far)
    if hypot(near_x, near_y) <= radius:
        calls.append("in")
    if near_y == 0 and far_x > radius:
        calls.append("out_wide")
    if near_x == 0 and far_y > radius:
        calls.append("out_long")
    if far_x > 0 and far_y > 0 and hypot(far_x, far_y) > radius:
        calls.append("out_both")
    return sorted(calls)


def _landing_event(
    track: BallTrajectory,
    events: Sequence[GeometryEvent],
    index: int,
    coverage: BoolArray,
    *,
    require_event_samples: bool = False,
) -> tuple[int | None, str | None]:
    shot = previous = events[index]
    stop = (
        len(track.valid) - 1 if shot.point_end_frame is None else shot.point_end_frame
    )
    let = False
    for target in range(index + 1, len(events)):
        event = events[target]
        if event.frame > stop or _different_point(shot, event):
            break
        if not coverage[previous.frame : event.frame + 1].all():
            return None, "tracking_gap"
        if event.kind == "unknown":
            return None, "unknown_event"
        if event.kind == "shot":
            if let:
                return None, "service_let"
            reason = (
                "point_truncated"
                if event.subtype in SERVE_SUBTYPES or not event.in_point
                else "intercepted_before_bounce"
            )
            return None, reason
        if event.subtype == "net_fault":
            return None, "service_let" if let else "net_stopped"
        if event.subtype == "service_let":
            let = True
        if event.kind == "bounce":
            if let:
                return target, "let_after_bounce"
            if not event.in_point:
                return target, "bounce_outside_point"
            following = events[target + 1] if target + 1 < len(events) else None
            if event.lower <= previous.upper or (
                following is not None
                and following.kind == "shot"
                and not _different_point(shot, following)
                and following.lower <= event.upper
            ):
                return target, "ambiguous_event_order"
            first, last = (
                (shot.frame, event.frame + 1) if require_event_samples
                else (floor(shot.upper) + 1, ceil(event.lower))
            )
            if not track.valid[first:last].all():
                return target, "tracking_gap"
            return target, None
        if not event.in_point:
            return None, "point_truncated"
        previous = event

    if let:
        return None, "service_let"
    if not (coverage[shot.frame : stop + 1] & track.valid[shot.frame : stop + 1]).all():
        return None, "tracking_gap"
    return None, "point_truncated"


def height_bin(z: float) -> str | None:
    if z < 0:
        return None
    lo = HEIGHT_BIN_WIDTH_M * floor(z / HEIGHT_BIN_WIDTH_M)
    return f"{lo:.1f}-{lo + HEIGHT_BIN_WIDTH_M:.1f}m"


def _lane_bin(x: float, half_width: float) -> str:
    if x < -half_width / 3:
        return "left"
    return "right" if x > half_width / 3 else "center"


def _depth_bin(depth: float) -> str:
    return DEPTH_BINS[sum(depth >= edge for edge in DEPTH_BIN_EDGES_M)]


def representative_landing_bins(
    x: float, depth: float, *, half_width: float, contact_x: float | None, radius: float
) -> dict[str, str]:
    """Apply the existing bin edges to a single hitter-normalized landing."""
    bins = {"landing_depth": _depth_bin(depth), "landing_lane": _lane_bin(x, half_width)}
    landing_side = _x_side(x, 0.0, radius)
    contact_side = _x_side(contact_x, 0.0, radius) if contact_x is not None else 0
    if contact_side and landing_side:
        bins["landing_course"] = "crosscourt" if contact_side != landing_side else "down_the_line"
    return bins


def nominal_landing_bins(
    row: Mapping[str, Any] | None, profiles: Mapping[int, CourtNetProfile],
) -> dict[str, str]:
    """Read representative bins from the stored landing, contact and court profile."""
    if row is None or row.get("landing_depth_m") is None:
        return {}
    quality = row["quality_json"]
    landing = quality.get("landing_analysis_xyz_m")
    profile = profiles.get(row["profile_id"]) if "profile_id" in row else None
    match_format = quality.get("match_format")
    if landing is None or profile is None or match_format not in ("singles", "doubles"):
        return {}
    contact = quality.get("contact_analysis_xyz_m")
    width = profile.singles_width_m if match_format == "singles" else profile.doubles_width_m
    return representative_landing_bins(
        landing[0],
        row["landing_depth_m"],
        half_width=width / 2,
        contact_x=contact[0] if contact is not None else None,
        radius=profile.ball_radius_m,
    )


def _resolve_landing_bin(
    candidates: set[str], *, opponent_half: bool, boundary_distance_m: float,
) -> tuple[str | None, dict[str, Any]]:
    reason = (
        "opponent_half_ambiguous" if not opponent_half
        else "boundary_spanned" if len(candidates) > 1 else None
    )
    return (None if reason else next(iter(candidates))), {
        "candidates": sorted(candidates),
        "held_reason": reason,
        "boundary_distance_m": boundary_distance_m,
    }


def _landing(
    profile: CourtNetProfile,
    width: float,
    shot: GeometryEvent,
    bounce: GeometryEvent,
    position: EventPosition,
    contact_x_side: int,
) -> tuple[Landing, XYZ | None, dict[str, Any]]:
    normalized = analysis_xyz(position.xyz, shot.court_side)
    if normalized is None:
        return (
            Landing(bounce, position, result="uncertain"),
            None,
            {"landing_context_reason": "hitter_side_unknown"},
        )
    x, y, _ = normalized
    dx, dy, _ = position.fit.error_xyz_m
    if y + dy <= 0:
        return Landing(missing_reason="self_court_bounce"), None, {}
    half = width / 2
    opponent_half = y - dy > 0
    depth = profile.half_length - y
    lane, lane_evidence = _resolve_landing_bin(
        {_lane_bin(x - dx, half), _lane_bin(x + dx, half)},
        opponent_half=opponent_half,
        boundary_distance_m=min(abs(x - edge) for edge in (-half / 3, half / 3)),
    )
    depth_bin, depth_evidence = _resolve_landing_bin(
        {_depth_bin(depth - dy), _depth_bin(depth + dy)},
        opponent_half=opponent_half,
        boundary_distance_m=min(abs(depth - edge) for edge in DEPTH_BIN_EDGES_M),
    )
    radius = profile.ball_radius_m
    landing_x_side = _x_side(x, dx, radius)
    course = None
    if opponent_half and contact_x_side and landing_x_side:
        course = "crosscourt" if contact_x_side != landing_x_side else "down_the_line"
    course_reason = (
        "opponent_half_ambiguous" if not opponent_half
        else "contact_x_side_unresolved" if not contact_x_side
        else "landing_x_side_unresolved" if not landing_x_side
        else None
    )
    bin_evidence = {
        "landing_lane": lane_evidence,
        "landing_depth": depth_evidence,
        "landing_course": {"candidates": [course] if course else [], "held_reason": course_reason},
    }
    fit = position.fit
    assert fit.ground_height_error_m is not None
    # A shallow flight can cross a line over the time it takes to move
    # through the height error. Carry the larger sensitivity of the two
    # flights, even when an individual ground root is outside the search.
    height_error = abs(fit.ground_height_error_m) + LINE_HEIGHT_UNCERTAINTY_M
    slope_x, slope_y = fit.bounce_horizontal_slope()
    error_xy = (
        max(MIN_LINE_MARGIN_M, dx, height_error * slope_x),
        max(MIN_LINE_MARGIN_M, dy, height_error * slope_y),
    )
    quality: dict[str, Any] = {
        "line_call_error_xy_m": list(error_xy),
        "line_call_margin_floor_m": MIN_LINE_MARGIN_M,
        "line_call_height_error_m": height_error,
        "landing_bin_evidence": bin_evidence,
    }
    left, right, far = -half, half, profile.half_length
    if shot.subtype in SERVE_SUBTYPES:
        far = profile.service_line_m
        quality["service_box_line_call_candidates"] = {
            court: _landing_position_calls(
                x, y, error_xy, *diagonal_service_box(profile, side), far, radius
            )
            for court, side in (("right", 1), ("left", -1))
        }
        if not contact_x_side:
            quality["landing_context_reason"] = "service_box_side_unknown"
            return (
                Landing(bounce, position, depth, lane, course, result="uncertain", depth_bin=depth_bin),
                normalized, quality,
            )
        left, right = diagonal_service_box(profile, contact_x_side)
    margin, nominal = landing_line_call(x, y, left, right, far, radius)
    candidates = _landing_position_calls(x, y, error_xy, left, right, far, radius)
    result = nominal if candidates == [nominal] else "uncertain"
    quality.update(
        line_call_nominal=nominal,
        line_call_candidates=candidates,
        line_call_bounds_m={"left": left, "right": right, "near": 0.0, "far": far},
        line_call_held_reason=(
            None if result != "uncertain"
            else "opponent_half_ambiguous" if "self_court" in candidates
            else "line_boundary_spanned"
        ),
    )
    return (
        Landing(bounce, position, depth, lane, course, margin, result, depth_bin=depth_bin),
        normalized,
        quality,
    )


def _event_quality(
    event: GeometryEvent, fps: float, fit: EventFit, position: EventPosition | None,
) -> dict[str, Any]:
    estimate = fit.candidate
    fit_record = None if estimate is None else asdict(estimate)
    if fit_record is not None and estimate is not None:
        fit_record["time_s"] = estimate.fractional_frame / fps
        # JSON reads arrays as lists. Normalize tuples before the idempotent DB write.
        for key in ("position_xyz_m", "error_xyz_m"):
            fit_record[key] = list(fit_record[key])
        for side in ("before", "after"):
            flight = fit_record[side]
            for key in ("frames", "position_xyz_m", "velocity_xyz_mps", "ground_xy_m"):
                if flight[key] is not None:
                    flight[key] = list(flight[key])
    frame = None if position is None else position.fit.fractional_frame
    return {
        "source_event_id": event.source_event_id,
        "original_frame": event.frame,
        "annotation_fractional_frame": event.center,
        "annotation_time_s": event.center / fps,
        "fractional_frame": frame,
        "time_s": None if frame is None else frame / fps,
        "frame_uncertainty": event.frame_uncertainty,
        "annotation_time_uncertainty_s": None
        if event.frame_uncertainty is None
        else event.frame_uncertainty / fps,
        "time_uncertainty_s": None if position is None else position.fit.time_error_s,
        "annotation_status": event.status,
        "position_xyz_m": None if position is None else list(position.xyz),
        "position_source_kind": None if position is None else position.source_kind,
        "used_frames": [] if position is None else list(position.used_frames),
        "fit": fit_record,
        "fit_missing_reason": fit.missing_reason,
        **(
            {TIMING_COMPARISON: asdict(fit.timing_comparison)}
            if fit.timing_comparison is not None else {}
        ),
    }


def _flight_end(
    shot: GeometryEvent, arcs: Sequence[FlightArc], start: int, landing: Landing,
) -> float:
    end = shot.center
    for arc in islice(arcs, start, None):
        if arc.shot_event != shot:
            break
        event = arc.end_event
        if arc.shot_boundary_reason in ("point_boundary", "event_coverage_gap") or event is None:
            return float(arc.shot_end_frame)
        if not event.in_point or event.kind in ("shot", "unknown"):
            return float(min(arc.shot_end_frame, ceil(event.lower) - 1))
        if event == landing.bounce_event and landing.position is not None:
            return float(landing.position.fit.fractional_frame)
        end = event.center
        if event.kind == "bounce" or event.subtype in STOP_SUBTYPES:
            break
    return end


def _shot_trajectory(
    track: BallTrajectory,
    coverage: BoolArray,
    shot: GeometryEvent,
    contact: EventPosition | None,
    arcs: Sequence[FlightArc],
    outgoing_index: int,
    landing: Landing,
) -> tuple[dict[str, Any] | None, str | None]:
    if contact is None:
        return None, "contact_coordinates_missing"
    center = contact.fit.fractional_frame
    first = floor(center) + 1
    last = floor(_flight_end(shot, arcs, outgoing_index, landing))
    runs = _runs(track.valid & coverage, first, last)
    stride = ceil(track.fps / 15)
    segments: list[list[TrajectoryPoint]] = [[(0.0, *contact.xyz)]]
    used_frames = []
    for start, stop in runs:
        frames = [*range(start, stop, stride), stop]
        points = [((frame - center) / track.fps, *track.xyz(frame)) for frame in frames]
        used_frames.extend(frames)
        if start == first:
            segments[0].extend(points)
        else:
            segments.append(points)
    if not any(len(segment) > 1 for segment in segments):
        return None, "trajectory_no_contiguous_samples"
    source = "estimated" if contact.source_kind == "estimated" else track.source(used_frames)
    return {
        "version": TRAJECTORY_VERSION,
        "source_kind": source,
        "segments": [[list(point) for point in segment] for segment in segments],
    }, None


def _event_support(
    track: BallTrajectory, events: Sequence[GeometryEvent], index: int,
    reason: str | None, profile: CourtNetProfile,
) -> dict[str, Any]:
    """Keep the original samples needed when the fitted trajectory is absent."""
    event = events[index]
    first = events[index - 1].frame + 1 if index else 0
    stop = events[index + 1].frame if index + 1 < len(events) else len(track.valid)
    # A terminal bounce still has a rebound. Like the two-flight fit, use
    # its post-impact samples up to the next event.
    if event.kind == "shot" and event.point_end_frame is not None:
        stop = min(stop, event.point_end_frame + 1)
    before = np.flatnonzero(track.valid[first:event.frame]) + first
    after = np.flatnonzero(track.valid[event.frame + 1:stop]) + event.frame + 1
    support: dict[str, Any] = {"frame": event.frame, "fps": track.fps}
    if track.valid[event.frame]:
        support["anchor"] = list(track.xyz(event.frame))
    if before.size and after.size:
        support["neighbors"] = [[int(f), *track.xyz(int(f))] for f in (before[-1], after[0])]
    if reason == "trajectory_coverage_gap":
        # Only lift the annotation coverage cut. Keep the 3D mask and the
        # adjacent-event limits of the paired flight fit.
        refit = _fit_event(track, events, index, np.ones_like(track.valid), profile)
        if refit.estimate is not None and refit.estimate.frames[-1] < stop:
            support["refit"] = {
                "frame": refit.estimate.fractional_frame,
                "xyz": list(refit.estimate.position_xyz_m),
                "outgoing_velocity_mps": list(refit.estimate.after.velocity_xyz_mps),
                "frames": list(refit.estimate.frames),
            }
    return support


def _estimation_support(
    track: BallTrajectory, events: Sequence[GeometryEvent], index: int,
    arcs: Sequence[FlightArc], profile: CourtNetProfile, contact_fit: EventFit,
    landing: Landing, bounce_index: int | None,
) -> dict[str, Any]:
    """Save sparse, pinned evidence without changing the S4 decision or its trajectory."""
    support: dict[str, Any] = {}
    if contact_fit.estimate is None or contact_fit.estimate.position_xyz_m[2] < 0:
        support["contact"] = _event_support(track, events, index, contact_fit.missing_reason, profile)
    reason = landing.missing_reason
    shot = events[index]
    stop = len(track.valid) if shot.point_end_frame is None else shot.point_end_frame + 1
    if index + 1 < len(events):
        stop = min(stop, events[index + 1].frame)
    if reason == "tracking_gap":
        # Coverage may hide a volley or net stop, with no bounce to interpolate.
        # Keep the actual validity mask so an unobserved tail cannot turn into
        # a truncated point merely because the annotation cut was removed.
        bounce_index, reason = _landing_event(track, events, index, np.ones_like(track.valid))
        if reason and reason != "tracking_gap":
            support["after_gap"] = reason
        # A pair of endpoints describes a linear interpolant for the entire
        # missing run. Do not bridge across a second contact or a point end.
        gaps = [
            [[f, *track.xyz(f)] for f in (lo - 1, hi + 1)]
            for lo, hi in _runs(~track.valid, shot.frame, stop - 1)
            if lo > shot.frame and hi + 1 < stop
        ]
        if gaps:
            support["flight_gaps"] = gaps
    if bounce_index is not None and landing.missing_reason in (
        "tracking_gap", "ambiguous_event_order", "trajectory_time_unresolved",
        "trajectory_ground_contact_unresolved", "trajectory_coverage_gap",
    ):
        support["bounce"] = _event_support(track, events, bounce_index, reason, profile)
    if reason == "point_truncated":
        # Recover the same flight boundaries as S4, lifting only the annotation
        # cut if it was what hid the end. A net touch starts a new velocity.
        if landing.missing_reason == "tracking_gap":
            arcs = _arcs(track, events, np.ones_like(track.valid))
        tail = arcs[index + 1]
        for arc in islice(arcs, index + 2, None):
            if arc.shot_event != shot:
                break
            tail = arc
        start = tail.start_frame + 1
        stop = tail.shot_end_frame + 1
        if tail.end_event is not None:
            stop = min(stop, tail.end_frame)
        frames = np.flatnonzero(track.valid[start:stop]) + start
        if len(frames) >= 2:
            support["tail"] = [[int(f), *track.xyz(int(f))] for f in frames[-2:]]
            support["fps"] = track.fps
    return support


def _shot(
    track: BallTrajectory,
    events: Sequence[GeometryEvent],
    index: int,
    arcs: Sequence[FlightArc],
    coverage: BoolArray,
    profile: CourtNetProfile,
    match_format: MatchFormat,
) -> ShotGeometry:
    shot = events[index]
    before, after = arcs[index], arcs[index + 1]
    contact_fit = _fit_event(track, events, index, coverage, profile)
    contact = _position_at_event(track, contact_fit)
    contact_xyz = analysis_xyz(contact.xyz, shot.court_side) if contact else None
    zone = ContactZoneEvidence(None, contact_fit.missing_reason, CONTACT_ZONE_VERSION)
    contact_x_side = 0
    height_range = None
    height_bins: set[str | None] = set()
    incoming_applicable = shot.subtype not in SERVE_SUBTYPES and (
        before.start_event is None
        or (
            before.start_event.in_point
            and before.start_event.subtype not in STOP_SUBTYPES
            and not _different_point(shot, before.start_event)
        )
    )
    incoming = outgoing = None
    contact_center = shot.center
    if contact is not None:
        dx, dy, dz = contact.fit.error_xyz_m
        _, y, z = contact.xyz
        zone = contact_zone(y, dy)
        contact_center = contact.fit.fractional_frame
        height_range = [z - dz, z + dz]
        height_bins = {height_bin(value) for value in height_range}
        if contact_xyz is not None:
            contact_x_side = _x_side(contact_xyz[0], dx, profile.ball_radius_m)
        if incoming_applicable:
            flight = contact.fit.before
            incoming = OneSidedSpeed(flight.velocity_xyz_mps, flight.frames, track.source(flight.frames))
        flight = contact.fit.after
        outgoing = OneSidedSpeed(flight.velocity_xyz_mps, flight.frames, track.source(flight.frames))
    height_ambiguous = len(height_bins) > 1 if height_range else None
    velocity = (
        analysis_xyz(outgoing.velocity_mps, shot.court_side) if outgoing else None
    )
    heading = (
        atan2(velocity[0], velocity[1])
        if velocity is not None and any(velocity[:2])
        else None
    )

    bounce_index, missing_reason = _landing_event(track, events, index, coverage)
    landing = Landing(missing_reason=missing_reason)
    landing_xyz: XYZ | None = None
    quality: dict[str, Any] = {
        "contact": _event_quality(shot, track.fps, contact_fit, contact),
        "hitter_court_side": shot.court_side,
        "contact_analysis_xyz_m": None if contact_xyz is None else list(contact_xyz),
        "contact_height_bin_ambiguous": height_ambiguous,
        "contact_height_bin_candidates": sorted(
            bin_id for bin_id in height_bins if bin_id is not None
        ),
        "contact_height_range_m": height_range,
        "contact_x_side": contact_x_side,
        "contact_zone": {
            **asdict(zone),
            "candidates": list(zone.candidates),
            "boundary_distance_m": None if contact is None else contact_zone_boundary_distance(contact.xyz[1]),
        },
        "incoming_speed_applicable": incoming_applicable,
        "speed_source_kind": {
            "incoming": None if incoming is None else incoming.source_kind,
            "outgoing": None if outgoing is None else outgoing.source_kind,
        },
        "match_format": match_format,
        "landing_region": "service_box"
        if shot.subtype in SERVE_SUBTYPES
        else "opponent_half",
        "line_rule": "projected_ball_disk_overlaps_landing_region",
    }
    width = (
        profile.singles_width_m
        if match_format == "singles"
        else profile.doubles_width_m
    )
    if bounce_index is not None:
        bounce = events[bounce_index]
        if missing_reason is not None:
            quality["first_bounce_evidence"] = _event_quality(
                bounce, track.fps, EventFit(None), None,
            )
        else:
            bounce_fit = _fit_event(track, events, bounce_index, coverage, profile)
            bounce_position = _position_at_event(track, bounce_fit)
            quality["first_bounce_evidence"] = _event_quality(
                bounce, track.fps, bounce_fit, bounce_position,
            )
            if bounce_position is None:
                landing = Landing(missing_reason=bounce_fit.missing_reason)
            else:
                landing, landing_xyz, landing_quality = _landing(
                    profile, width, shot, bounce, bounce_position, contact_x_side,
                )
                quality.update(landing_quality)
    if landing_xyz is not None:
        quality["landing_analysis_xyz_m"] = list(landing_xyz)
    trajectory, trajectory_missing = _shot_trajectory(
        track, coverage, shot, contact, arcs, after.arc_index, landing,
    )
    quality.update(trajectory=trajectory, trajectory_missing_reason=trajectory_missing)
    if support := _estimation_support(track, events, index, arcs, profile, contact_fit, landing, bounce_index):
        quality["estimation_support"] = support

    bins: dict[str, str] = {}
    if contact is not None and height_ambiguous is False:
        height_id = height_bin(contact.xyz[2])
        if height_id is not None:
            bins["contact_height"] = height_id
    if landing.depth_bin is not None:
        bins["landing_depth"] = landing.depth_bin
    if landing.lane is not None:
        bins["landing_lane"] = landing.lane
    if landing.course is not None:
        bins["landing_course"] = landing.course
    return ShotGeometry(
        shot,
        after.arc_index,
        contact_center / track.fps,
        contact,
        contact_xyz,
        incoming,
        outgoing,
        heading,
        landing,
        landing_xyz,
        bins,
        quality,
    )


def geometry_coverage(
    track: BallTrajectory,
    events: Sequence[GeometryEvent],
    match_format: MatchFormat,
) -> BoolArray:
    if match_format not in ("singles", "doubles"):
        raise ValueError("Geometry requires a singles or doubles match format")
    if (
        len({e.source_event_id for e in events}) != len(events)
        or any(a.frame > b.frame or a.center > b.center for a, b in pairwise(events))
        or any(
            not 0 <= event.center <= len(track.valid) - 1
            or event.frame >= len(track.valid)
            or (
                event.point_end_frame is not None
                and not event.frame <= event.point_end_frame < len(track.valid)
            )
            for event in events
        )
    ):
        raise ValueError("Event IDs, ordering or bounds disagree with the trajectory")
    if track.event_coverage is None:
        return np.ones(track.valid.shape, dtype=np.bool_)
    return track.event_coverage


def extract_geometry(
    track: BallTrajectory,
    events: Sequence[GeometryEvent],
    *,
    profile: CourtNetProfile,
    match_format: MatchFormat,
) -> GeometryResult:
    """Extract geometry with all event and tracking guards applied before fitting."""
    coverage = geometry_coverage(track, events, match_format)
    arcs = _arcs(track, events, coverage)
    shots = tuple(
        _shot(track, events, index, arcs, coverage, profile, match_format)
        for index, event in enumerate(events)
        if event.kind == "shot" and event.in_point
    )
    contact_times = {
        shot.shot_event.source_event_id: shot.contact_time_s
        for shot in shots if shot.contact_position is not None
    }
    return GeometryResult(arcs, shots, _crossings(track, arcs, profile, contact_times), profile)
