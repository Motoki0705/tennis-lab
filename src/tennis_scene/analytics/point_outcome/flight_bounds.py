"""Soft-tennis free-flight bounds for gaps in covered contact annotations."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.geometry import BallTrajectory, GeometryEvent
from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS as HITTER_THRESHOLDS
from src.tennis_scene.analytics.point_outcome.sequence_settings import (
    CONTACT_TIME_GUARD_FRAMES,
    FLIGHT_MEASUREMENT_ERROR_M,
    SOFT_TENNIS_RESIDUAL_ACCELERATION_MPS2,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile

GRAVITY_MPS2 = 9.81
GAP_CONTACT_POSSIBLE = "flight_gap_contact_possible"
GAP_BOUNDARY_UNCERTAIN = "flight_gap_boundary_uncertain"
GAP_MISSING_ANCHORS = "flight_gap_missing_measured_anchors"
FLIGHT_GAP_HOLDS = frozenset(
    (GAP_CONTACT_POSSIBLE, GAP_BOUNDARY_UNCERTAIN, GAP_MISSING_ANCHORS)
)


def measured_frames(track: BallTrajectory) -> NDArray[np.bool_]:
    measured = observed_positions(track)
    if track.event_coverage is not None:
        measured &= track.event_coverage
    return measured


def observed_positions(track: BallTrajectory) -> NDArray[np.bool_]:
    """3D measurements, independently of the event annotation coverage."""
    return (
        track.valid.copy()
        if track.estimated is None
        else track.valid & ~track.estimated
    )


def ball_out_of_player_reach(
    track: BallTrajectory,
    roots: NDArray[np.floating[Any]],
    valid: NDArray[np.bool_],
    player_count: int,
) -> NDArray[np.bool_]:
    """A distant tail cannot conceal another shot while all players are visible."""
    # Use horizontal distance, then expand the racket reach for localization
    # error and one frame of movement between the measured samples.
    distances = np.where(
        valid,
        np.linalg.norm(roots[..., :2] - track.positions[np.newaxis, :, :2], axis=-1),
        np.inf,
    ).min(axis=0, initial=np.inf)
    measured = observed_positions(track) & (valid.sum(axis=0) == player_count)
    allowance = HITTER_THRESHOLDS.root_reach_m + 2 * FLIGHT_MEASUREMENT_ERROR_M
    ball_step = np.linalg.norm(np.diff(track.positions[:, :2], axis=0), axis=1)
    player_step = np.where(
        valid[:, :-1] & valid[:, 1:],
        np.linalg.norm(np.diff(roots[..., :2], axis=1), axis=-1),
        0.0,
    ).max(axis=0, initial=0.0)
    swept = (
        measured[:-1]
        & measured[1:]
        & (valid[:, :-1] == valid[:, 1:]).all(axis=0)
        & (np.minimum(distances[:-1], distances[1:]) > allowance + ball_step + player_step)
    )
    # Interior samples need clearance on both adjoining frame intervals.
    return measured & np.r_[True, swept] & np.r_[swept, True]


def continuous_motion(
    track: BallTrajectory,
    first: int,
    last: int,
    *,
    window: int,
    measurement_error_m: float,
    ball_radius_m: float,
    allow_ground: bool,
) -> bool:
    """Check for a velocity break between observed samples around a coverage gap.

    Compare the two window-average velocities after gravity correction. The
    equivalent midpoint displacement permits an error of twice the position
    uncertainty. Ground motion can change vertical speed at a low bounce, but
    a horizontal direction or speed break still requires an explanation.
    """
    centers = np.arange(max(1, first), min(last + 1, len(track.valid) - 1))
    if not len(centers):
        return False
    spans = np.minimum(window, np.minimum(centers, len(track.valid) - 1 - centers))
    positions = track.positions.astype(np.float64, copy=False)
    before, middle, after = (
        positions[centers - spans],
        positions[centers],
        positions[centers + spans],
    )
    # Direction reversal is independent evidence of a possible impulse.
    # In a short window, displacement from the chord can be within position
    # error even when the incoming and outgoing horizontal velocities oppose.
    incoming, outgoing = middle[:, :2] - before[:, :2], after[:, :2] - middle[:, :2]
    if (np.sum(incoming * outgoing, axis=1) < 0).any():
        return False
    offset = middle - (before + after) / 2
    offset[:, 2] -= GRAVITY_MPS2 * (spans / track.fps) ** 2 / 2
    if allow_ground:
        near_ground = np.minimum.reduce((before[:, 2], middle[:, 2], after[:, 2]))
        offset[near_ground <= ball_radius_m + measurement_error_m, 2] = 0
    return bool((np.linalg.norm(offset, axis=1) <= 2 * measurement_error_m).all())


def contact_time_bounds(event: GeometryEvent) -> tuple[float, float]:
    return (
        event.lower - CONTACT_TIME_GUARD_FRAMES,
        event.upper + CONTACT_TIME_GUARD_FRAMES,
    )


@dataclass(frozen=True, slots=True)
class FlightEnvelope:
    """Bound ball centers given two measured positions on the same free flight."""

    first: int
    last: int
    start: NDArray[np.floating[Any]]
    stop: NDArray[np.floating[Any]]
    fps: float
    measurement_error_m: float

    def __post_init__(self) -> None:
        if (
            self.first >= self.last
            or not isfinite(self.fps)
            or self.fps <= 0
            or not isfinite(self.measurement_error_m)
            or self.measurement_error_m < 0
        ):
            raise ValueError(
                "Flight bounds require ordered anchors, fps and finite error"
            )

    def positions(
        self, frames: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the gravity-corrected secant and the Euclidean error radius."""
        weight = (frames - self.first) / (self.last - self.first)
        duration = (self.last - self.first) / self.fps
        curvature = duration**2 * weight * (weight - 1) / 2
        centers = (1 - weight[:, None]) * self.start + weight[:, None] * self.stop
        centers[:, 2] -= GRAVITY_MPS2 * curvature
        radius = (
            abs(1 - weight) + abs(weight)
        ) * self.measurement_error_m + SOFT_TENNIS_RESIDUAL_ACCELERATION_MPS2 * abs(
            curvature
        )
        return centers, radius

    def sweep(
        self, first: int, last: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Enclose the continuous trajectory over each consecutive frame interval."""
        frames: NDArray[np.float64] = np.arange(first, last + 1, dtype=np.float64)
        centers, radii = self.positions(frames)
        # Each radius polynomial peaks at an endpoint or the anchor midpoint.
        midpoint = (self.first + self.last) / 2
        peaks = np.clip(midpoint, frames[:-1], frames[1:])
        _, peak_radii = self.positions(peaks)
        radii = np.maximum(np.maximum(radii[:-1], radii[1:]), peak_radii)
        # The remaining curvature of the center over a one-frame chord is Z-only.
        padding = radii[:, None] + np.array([0, 0, GRAVITY_MPS2 / (8 * self.fps**2)])
        return (
            np.minimum(centers[:-1], centers[1:]) - padding,
            np.maximum(centers[:-1], centers[1:]) + padding,
        )


class FlightGaps:
    """Use the envelope only where the input can support free flight."""

    def __init__(
        self,
        track: BallTrajectory,
        measured: NDArray[np.bool_],
        events: Sequence[GeometryEvent],
        profile: CourtNetProfile,
        measurement_error_m: float,
        *,
        excluded_contact_windows: Sequence[tuple[float, float]] = (),
    ) -> None:
        if profile.sport_type != "soft_tennis":
            raise ValueError("Flight bounds are calibrated for soft tennis")
        if not isfinite(measurement_error_m) or measurement_error_m < 0:
            raise ValueError(
                "Flight bounds need a finite non-negative measurement error"
            )
        self.track = track
        self.measured = measured
        self.measurements = np.flatnonzero(measured)
        self.contacts = (
            *(contact_time_bounds(event) for event in events),
            *excluded_contact_windows,
        )
        self.error_m = measurement_error_m
        self.ball_radius = profile.ball_radius_m
        self.net_extent = profile.half_net_span + self.ball_radius
        self.net_top = (
            max(
                profile.net_height_center_m,
                profile.net_height_post_m,
                *(height for _, height in profile.net_samples_x_height_m),
            )
            + self.ball_radius
        )

    def runs(self, first: int, last: int) -> Iterator[tuple[int, int]]:
        missing = np.flatnonzero(~self.measured[first : last + 1]) + first
        if len(missing):
            for run in np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1):
                yield int(run[0]), int(run[-1])

    def _anchors(self, first: int, last: int) -> tuple[int, int] | None:
        split = int(self.measurements.searchsorted(first))
        right = int(self.measurements.searchsorted(last, side="right"))
        if split != right:
            raise ValueError("Flight gap must contain only unmeasured frames")
        if 0 < split < len(self.measurements):
            candidates = self.measurements[split - 1 : split + 1]
        else:
            # Extrapolate from the two nearest measured frames on the available side.
            candidates = self.measurements[:2] if split == 0 else self.measurements[-2:]
        return (
            (int(candidates[0]), int(candidates[1])) if len(candidates) == 2 else None
        )

    def certify(
        self, first: int, last: int, *, y_limit: tuple[int, float] | None = None
    ) -> tuple[FlightEnvelope | None, str | None]:
        """Enclose an unmeasured run, including possible events between frames."""
        anchors = self._anchors(first, last)
        if anchors is None:
            return None, GAP_MISSING_ANCHORS
        before, after = anchors
        start, end = min(first, before), max(last, after)
        coverage = self.track.event_coverage
        if (
            coverage is None
            or not coverage[start : end + 1].all()
            or any(lo <= end and start <= hi for lo, hi in self.contacts)
        ):
            return None, GAP_CONTACT_POSSIBLE
        envelope = FlightEnvelope(
            before,
            after,
            self.track.positions[before],
            self.track.positions[after],
            self.track.fps,
            self.error_m,
        )
        lower, upper = envelope.sweep(start, end)
        if (lower[:, 2] <= self.ball_radius).any():
            return None, GAP_CONTACT_POSSIBLE
        near_net = (
            (lower[:, 0] <= self.net_extent)
            & (upper[:, 0] >= -self.net_extent)
            & (lower[:, 1] <= self.ball_radius)
            & (upper[:, 1] >= -self.ball_radius)
        )
        if (near_net & (lower[:, 2] <= self.net_top)).any():
            return None, GAP_CONTACT_POSSIBLE
        if y_limit is not None:
            sign, limit = y_limit
            extreme = upper[:, 1] if sign == 1 else -lower[:, 1]
            if (extreme >= limit).any():
                return None, GAP_BOUNDARY_UNCERTAIN
        return envelope, None

    def crosses_above_net(self, envelope: FlightEnvelope, hitter_side: int) -> bool:
        """Confirm an in-span crossing from measured anchors on opposite halves."""
        radius = self.ball_radius
        if (
            hitter_side * envelope.start[1] <= radius + self.error_m
            or hitter_side * envelope.stop[1] >= -radius - self.error_m
        ):
            return False
        lower, upper = envelope.sweep(envelope.first, envelope.last)
        near_net = (lower[:, 1] <= radius) & (upper[:, 1] >= -radius)
        inside_span = self.net_extent - 2 * radius
        return bool(
            (
                (lower[near_net, 0] > -inside_span)
                & (upper[near_net, 0] < inside_span)
                & (lower[near_net, 2] > self.net_top)
            ).all()
        )
