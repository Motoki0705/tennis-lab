"""Localize a known racket or ground contact from two short flights."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import ceil, floor, isfinite
from typing import Any, Literal, TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray

from src.utils.physics.ball.dynamics import BallField, acceleration

XYZ: TypeAlias = tuple[float, float, float]
Vector: TypeAlias = NDArray[np.float64]
FitFailure = Literal[
    "trajectory_insufficient_samples",
    "trajectory_missing_3d",
    "trajectory_coverage_gap",
    "trajectory_residual_too_large",
    "trajectory_flights_disagree",
    "trajectory_time_unresolved",
    "trajectory_ground_contact_unresolved",
]

# Fit about 0.1 s per side. At high frame rates the physical duration, not
# the count of observations, controls the accuracy of the local expansion.
_FLIGHT_DURATION_S = 0.10
_MINIMUM_SAMPLES = 3
# A contact inside a longer run of missing samples cannot be measured.
_MAXIMUM_MISSING = 2
_SAMPLE_NOISE_M = 0.012
_GROUND_WEIGHT = 0.30
MAX_SAMPLE_RESIDUAL_M = 0.30
MAX_FLIGHT_DISAGREEMENT_M = 0.35
MAX_EVENT_TIME_SIGMA_S = 0.070
MIN_NORMALIZED_VELOCITY_CHANGE = 3.0
MAX_GROUND_HEIGHT_ERROR_M = 0.20


def _xyz(vector: Vector) -> XYZ:
    return float(vector[0]), float(vector[1]), float(vector[2])


@dataclass(frozen=True, slots=True)
class FlightEvidence:
    frames: tuple[int, ...]
    position_xyz_m: XYZ
    velocity_xyz_mps: XYZ
    residual_rms_m: float
    max_residual_m: float
    extrapolation_s: float
    ground_fractional_frame: float | None
    ground_xy_m: tuple[float, float] | None


@dataclass(frozen=True, slots=True)
class EventEstimate:
    fractional_frame: float
    position_xyz_m: XYZ
    error_xyz_m: XYZ
    time_error_s: float
    before: FlightEvidence
    after: FlightEvidence
    flight_disagreement_m: float
    ground_disagreement_m: float | None
    ground_height_error_m: float | None
    at_search_limit: bool

    @property
    def frames(self) -> tuple[int, ...]:
        return self.before.frames + self.after.frames

    def bounce_horizontal_slope(self) -> tuple[float, float]:
        """Return the larger horizontal travel per metre of height on each axis."""
        pre, post = self.before.velocity_xyz_mps, self.after.velocity_xyz_mps
        assert self.ground_height_error_m is not None and pre[2] < 0 < post[2]
        return (
            max(abs(pre[0] / pre[2]), abs(post[0] / post[2])),
            max(abs(pre[1] / pre[2]), abs(post[1] / post[2])),
        )


@dataclass(frozen=True, slots=True)
class EventTimingComparison:
    precision_per_s: float
    time_sigma_s: float | None
    normalized_velocity_change: float | None

    @property
    def failed_checks(self) -> tuple[str, ...]:
        if self.precision_per_s == 0:
            return ("zero_precision",)
        assert self.time_sigma_s is not None and self.normalized_velocity_change is not None
        checks = []
        if self.time_sigma_s > MAX_EVENT_TIME_SIGMA_S:
            checks.append("time_sigma_above_limit")
        if self.normalized_velocity_change < MIN_NORMALIZED_VELOCITY_CHANGE:
            checks.append("velocity_change_below_limit")
        return tuple(checks)


@dataclass(frozen=True, slots=True)
class EventFit:
    """Rejected candidates carry diagnostics without supplying a position."""

    candidate: EventEstimate | None
    missing_reason: FitFailure | None = None
    timing_comparison: EventTimingComparison | None = None

    @property
    def estimate(self) -> EventEstimate | None:
        return self.candidate if self.missing_reason is None else None


@dataclass(frozen=True, slots=True)
class _Flight:
    frames: tuple[int, ...]
    mean_frame: float
    position: Vector
    velocity: Vector
    acceleration: Vector
    residual_sigma: Vector
    spread_s2: float
    residual_rms_m: float
    max_residual_m: float

    def state(self, frame: float, fps: float) -> tuple[Vector, Vector, Vector]:
        t = (frame - self.mean_frame) / fps
        position = self.position + t * self.velocity + 0.5 * t**2 * self.acceleration
        velocity = self.velocity + t * self.acceleration
        # Uncertainty of the extrapolated regression mean at this time.
        sigma = self.residual_sigma * (1 / len(self.frames) + t**2 / self.spread_s2)**0.5
        return position, velocity, sigma

    def ground_crossing(
        self, height: float, direction: int, bounds: tuple[float, float], fps: float
    ) -> tuple[float, tuple[float, float]] | None:
        roots = np.roots(
            [0.5 * self.acceleration[2], self.velocity[2], self.position[2] - height]
        )
        for root in roots:
            if np.isreal(root):
                frame = self.mean_frame + fps * float(np.real(root))
                if bounds[0] <= frame <= bounds[1]:
                    position, velocity, _ = self.state(frame, fps)
                    if direction * velocity[2] > 0:
                        return frame, (float(position[0]), float(position[1]))
        return None


def _fit_flight(
    positions: NDArray[np.floating[Any]], frames: tuple[int, ...], fps: float,
    field: BallField,
) -> _Flight:
    mean_frame = sum(frames) / len(frames)
    times = (np.asarray(frames, dtype=np.float64) - mean_frame) / fps
    spread = float(times @ times)
    samples = np.asarray(positions[list(frames)], dtype=np.float64)
    speed = times @ samples / spread
    # The velocity at the middle of the observations sets the second-order
    # term of the shared drag law. Regress again after removing that curvature.
    squared_times = 0.5 * times[:, None] ** 2
    zero_spin = torch.zeros(3, dtype=torch.float64)
    for _ in range(2):
        accel = np.asarray(acceleration(torch.from_numpy(speed), zero_spin, field))
        linear_samples = samples - squared_times * accel
        position = linear_samples.mean(axis=0)
        speed = times @ linear_samples / spread
    residuals = position + times[:, None] * speed + squared_times * accel - samples
    squared_residual = residuals**2
    sample_errors = squared_residual.sum(axis=1) ** 0.5
    return _Flight(
        frames, mean_frame, position, speed, accel,
        np.maximum(_SAMPLE_NOISE_M, (squared_residual.sum(axis=0) / (len(frames) - 2))**0.5),
        spread, float(np.mean(sample_errors**2)**0.5), float(sample_errors.max()),
    )


def _flight_samples(
    first: int,
    last: int,
    valid: NDArray[np.bool_],
    covered: NDArray[np.bool_] | None,
    *,
    before: bool,
) -> tuple[tuple[int, ...], FitFailure | None]:
    if last - first + 1 < _MINIMUM_SAMPLES:
        return (), "trajectory_insufficient_samples"
    indices = np.arange(first, last + 1)
    if covered is not None:
        gaps = np.flatnonzero(~covered[indices])
        if gaps.size:
            indices = indices[gaps[-1] + 1 :] if before else indices[: gaps[0]]
            if len(indices) < _MINIMUM_SAMPLES:
                return (), "trajectory_coverage_gap"
    usable = tuple(map(int, indices[valid[indices]]))
    return (usable, None) if len(usable) >= _MINIMUM_SAMPLES else ((), "trajectory_missing_3d")


def _intersection(
    before: _Flight, after: _Flight, fps: float,
    bounds: tuple[float, float], ground: float | None,
) -> tuple[float, float, float]:
    """Minimize separation in one frame interval, with a soft ground constraint."""
    midpoint = sum(bounds) / 2
    pre, v_pre, _ = before.state(midpoint, fps)
    post, v_post, _ = after.state(midpoint, fps)
    delta, v_delta = pre - post, v_pre - v_post
    v_z = (v_pre[2] + v_post[2]) / 2
    height_error = 0.0 if ground is None else float((pre[2] + post[2]) / 2 - ground)
    weight = 0.0 if ground is None else _GROUND_WEIGHT
    shift_s = -(delta @ v_delta + weight * height_error * v_z) / (
        v_delta @ v_delta + weight * v_z**2 + 1e-12
    )
    unconstrained_frame = float(midpoint + shift_s * fps)
    frame = float(np.clip(unconstrained_frame, *bounds))
    pre, _, _ = before.state(frame, fps)
    post, _, _ = after.state(frame, fps)
    distance2 = float((pre - post) @ (pre - post))
    ground_error = 0.0 if ground is None else float((pre[2] + post[2]) / 2 - ground)
    # Weight every sample equally, whichever flight explains it.
    counts = len(before.frames), len(after.frames)
    residual2 = (
        counts[0] * before.residual_rms_m**2 + counts[1] * after.residual_rms_m**2
    ) / sum(counts)
    score = residual2 + 0.30 * distance2 + weight * ground_error**2
    return frame, score, unconstrained_frame


def _flight_evidence(
    flight: _Flight, frame: float, fps: float, position: Vector, velocity: Vector,
    ground: tuple[float, tuple[float, float]] | None,
) -> FlightEvidence:
    return FlightEvidence(
        flight.frames, _xyz(position), _xyz(velocity), flight.residual_rms_m,
        flight.max_residual_m, min(abs(frame - f) for f in flight.frames) / fps,
        None if ground is None else ground[0], None if ground is None else ground[1],
    )


def _estimate(
    before: _Flight, after: _Flight, frame: float, fps: float,
    search: tuple[float, float], bounce_height_m: float | None, edge_shift_s: float,
) -> EventFit:
    pre, v_pre, sigma_pre = before.state(frame, fps)
    post, v_post, sigma_post = after.state(frame, fps)
    velocity_delta, velocity_mean = v_pre - v_post, (v_pre + v_post) / 2
    pair_sigma = np.hypot(sigma_pre, sigma_post)
    # Timing is constrained most by the components whose velocities differ.
    precision = float(np.linalg.norm(velocity_delta / pair_sigma))
    if precision == 0:
        return EventFit(
            None, "trajectory_time_unresolved", EventTimingComparison(0.0, None, None)
        )
    time_sigma = 1 / precision
    discrepancy = pre - post
    # A search boundary limits the representative time. Any shift required
    # by that limit adds uncertainty to the position reported at the edge.
    time_error = min(2 * time_sigma, max(abs(frame - bound) for bound in search) / fps)
    time_error += edge_shift_s
    mean_acceleration = (before.acceleration + after.acceleration) / 2
    time_motion = abs(velocity_mean) * time_error + 0.5 * abs(mean_acceleration) * time_error**2
    error = np.hypot(pair_sigma, time_motion) + abs(discrepancy) / 2
    point = (pre + post) / 2
    gap = float(np.linalg.norm(discrepancy))
    velocity_sigma = np.hypot(
        before.residual_sigma / before.spread_s2**0.5,
        after.residual_sigma / after.spread_s2**0.5,
    )
    velocity_change = float(np.linalg.norm(velocity_delta / velocity_sigma))
    timing = EventTimingComparison(precision, time_sigma, velocity_change)
    height_error = ground_gap = None
    ground_before = ground_after = None
    if bounce_height_m is not None:
        height_error = float(point[2] - bounce_height_m)
        error[2] += abs(height_error)
        point[2] = bounce_height_m
        ground_before = before.ground_crossing(bounce_height_m, -1, search, fps)
        ground_after = after.ground_crossing(bounce_height_m, 1, search, fps)
        # A shared vertical calibration bias shifts the projected landing along
        # each flight. Account for that sensitivity even when the two flights
        # nearly coincide at the best common time.
        for crossing in (ground_before, ground_after):
            if crossing is not None:
                error[:2] = np.maximum(error[:2], abs(np.subtract(crossing[1], point[:2])))
        if ground_before is not None and ground_after is not None:
            ground_gap = float(np.linalg.norm(np.subtract(ground_before[1], ground_after[1])))

    reason: FitFailure | None = None
    if max(before.max_residual_m, after.max_residual_m) > MAX_SAMPLE_RESIDUAL_M:
        reason = "trajectory_residual_too_large"
    elif gap > MAX_FLIGHT_DISAGREEMENT_M:
        reason = "trajectory_flights_disagree"
    elif timing.failed_checks:
        reason = "trajectory_time_unresolved"
    elif height_error is not None and (
        abs(height_error) > MAX_GROUND_HEIGHT_ERROR_M or not v_pre[2] < 0 < v_post[2]
    ):
        reason = "trajectory_ground_contact_unresolved"
    return EventFit(
        EventEstimate(
            frame, _xyz(point), _xyz(error), time_error,
            _flight_evidence(before, frame, fps, pre, v_pre, ground_before),
            _flight_evidence(after, frame, fps, post, v_post, ground_after),
            gap, ground_gap, height_error, frame in search,
        ),
        reason,
        timing if reason == "trajectory_time_unresolved" else None,
    )


def fit_ball_event(
    positions: NDArray[np.floating[Any]],
    valid: NDArray[np.bool_],
    *,
    fps: float,
    center_frame: float,
    frame_uncertainty: float | None,
    first_frame: int,
    last_frame: int,
    drag_per_m: float,
    covered: NDArray[np.bool_] | None = None,
    bounce_height_m: float | None = None,
) -> EventFit:
    """Fit around a known event, with inclusive sample limits set by its neighbors.

    Inputs and results use original clip frames and metres. A bounce uses the
    ball-centre height at contact. A racket contact has no height constraint.
    The search partitions the annotated time interval between observations,
    allowing clean ones within the interval to support the appropriate flight.
    All the partitions are compared on the same samples, and the best one is the
    answer even when it cannot be measured or its fit is rejected.

    Two situations escape that comparison. A break in ``covered`` inside the
    interval leaves different samples on its two sides. A smooth flight on one
    side can then outrank the contact on the other, which holds the event. A
    contact with fewer than three samples up to such a break, an adjacent event
    or the end of the clip has no partition, so its neighbour can be returned.
    """
    if (
        positions.ndim != 2 or positions.shape[1:] != (3,)
        or valid.shape != (len(positions),) or valid.dtype != np.bool_
        or (
            covered is not None and (covered.shape != valid.shape or covered.dtype != np.bool_)
        )
        or not (isfinite(fps) and fps > 0 and 0 <= center_frame <= len(valid) - 1)
        or (frame_uncertainty is not None and not (isfinite(frame_uncertainty) and frame_uncertainty >= 0))
        or not (isfinite(drag_per_m) and drag_per_m >= 0)
        or (bounce_height_m is not None and not (isfinite(bounce_height_m) and bounce_height_m > 0))
    ):
        raise ValueError("Invalid ball event fit inputs")
    first_frame, last_frame = max(0, first_frame), min(len(valid) - 1, last_frame)
    if first_frame > last_frame:
        return EventFit(None, "trajectory_insufficient_samples")
    half_width = max(1.25, (frame_uncertainty or 0.0) + 0.75)
    search = max(center_frame - half_width, float(first_frame)), min(
        center_frame + half_width, float(last_frame)
    )
    if search[0] >= search[1]:
        return EventFit(None, "trajectory_insufficient_samples")

    field = BallField(
        gravity=9.81,
        k_drag=torch.tensor(drag_per_m, dtype=torch.float64),
        k_magnus=torch.zeros((), dtype=torch.float64),
        wind=torch.zeros(3, dtype=torch.float64),
    )
    support = max(_MINIMUM_SAMPLES, round(_FLIGHT_DURATION_S * fps))

    # Rank every split on the same samples. Windows that move with the split
    # favour a smooth stretch before or after the contact, because the samples
    # that contradict it fall outside. A split across missing samples takes part
    # at any length. Otherwise a contact hidden there would pass to a neighbour.
    splits = range(floor(search[0]), ceil(search[1]))
    window = max(first_frame, splits[0] - support + 1), min(last_frame, splits[-1] + support)
    failures: Counter[FitFailure] = Counter()
    ranked: list[tuple[float, float, tuple[int, ...], tuple[int, ...]]] = []
    for left in splits:
        before, pre_reason = _flight_samples(window[0], left, valid, covered, before=True)
        after, post_reason = _flight_samples(left + 1, window[1], valid, covered, before=False)
        reason = pre_reason or post_reason
        if reason is None and not np.isfinite(positions[list(before + after)]).all():
            reason = "trajectory_missing_3d"
        if reason is not None:
            failures[reason] += 1
            continue
        # The contact falls between the two samples, also where the search ends sooner.
        frame, score, _ = _intersection(
            _fit_flight(positions, before, fps, field), _fit_flight(positions, after, fps, field),
            fps, (before[-1], after[0]), bounce_height_m,
        )
        if isfinite(score):
            ranked.append((score, abs(frame - center_frame), before, after))
    if not ranked:
        reason = failures.most_common(1)[0][0] if failures else "trajectory_residual_too_large"
        return EventFit(None, reason)

    # The nearest samples measure the contact at the best split. Another split
    # explains the same observations less well, so passing the checks there
    # would not locate the contact.
    _, _, before, after = min(ranked)
    earlier, later = before[-1], after[0]
    before = tuple(frame for frame in before if frame > earlier - support)
    after = tuple(frame for frame in after if frame < later + support)
    if later - earlier - 1 > _MAXIMUM_MISSING or min(len(before), len(after)) < _MINIMUM_SAMPLES:
        return EventFit(None, "trajectory_missing_3d")
    pre, post = (_fit_flight(positions, frames, fps, field) for frames in (before, after))
    frame, _, unconstrained = _intersection(
        pre, post, fps, (max(earlier, search[0]), min(later, search[1])), bounce_height_m,
    )
    edge_shift_s = abs(unconstrained - frame) / fps if frame in search else 0.0
    return _estimate(pre, post, frame, fps, search, bounce_height_m, edge_shift_s)
