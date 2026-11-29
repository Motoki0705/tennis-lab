"""Bounded local quadratic tracklets joined by dynamic programming on a DAG."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, isfinite, radians

import numpy as np
from numpy.typing import NDArray

from .contracts import (
    BallCandidateSet,
    CandidateSelection,
    SelectionReason,
    TrackletSearchCounts,
    missing_reasons,
    validate_timestamps,
)

_MIN_TRACKLET_POINTS = 4  # A three-point quadratic has no residual to validate.


@dataclass(frozen=True)
class TrackletDPConfig:
    max_tracklet_points: int
    max_tracklet_seconds: float
    beam_width: int
    max_tracklets_per_span: int
    max_transitions_per_tracklet: int
    max_gap_frames: int
    max_gap_seconds: float
    max_speed_diagonal_per_second: float
    fit_tolerance_diagonal: float
    link_tolerance_diagonal: float
    velocity_tolerance_diagonal_per_second: float
    fit_cost_weight: float
    link_cost_weight: float
    missing_cost: float
    start_cost: float
    end_cost: float
    enable_turns: bool
    turn_tolerance_diagonal: float
    turn_min_degrees: float
    turn_cost: float

    def __post_init__(self) -> None:
        for name in ("max_tracklet_points", "beam_width", "max_tracklets_per_span", "max_transitions_per_tracklet", "max_gap_frames"):
            value = getattr(self, name)
            minimum = _MIN_TRACKLET_POINTS if name == "max_tracklet_points" else int(name != "max_gap_frames")
            if type(value) is not int or value < minimum:
                raise ValueError(f"tracklet_dp.{name} must be an integer >= {minimum}")
        if self.max_tracklets_per_span > self.beam_width:
            raise ValueError("tracklet_dp.max_tracklets_per_span must not exceed beam_width")
        for name in ("max_tracklet_seconds", "max_gap_seconds", "max_speed_diagonal_per_second", "fit_tolerance_diagonal",
                     "link_tolerance_diagonal", "velocity_tolerance_diagonal_per_second", "turn_tolerance_diagonal"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"tracklet_dp.{name} must be finite and positive")
        for name in ("fit_cost_weight", "link_cost_weight", "missing_cost", "start_cost", "end_cost", "turn_cost"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"tracklet_dp.{name} must be finite and nonnegative")
        if type(self.enable_turns) is not bool or not 0 < self.turn_min_degrees <= 180:
            raise ValueError("tracklet_dp requires a boolean turn switch and a turn angle in (0,180]")


@dataclass(frozen=True)
class _Tracklet:
    first: int
    last: int
    indices: NDArray[np.int64]
    coefficients: NDArray[np.float64]  # constant, velocity, quadratic; relative to first PTS
    reward: float


@dataclass(frozen=True)
class _Path:
    tracklet: _Tracklet
    score: float
    previous: _Path | None
    reason: SelectionReason


def _tracklets_by_end(
    points: NDArray[np.float64], scores: NDArray[np.float32], eligible: NDArray[np.bool_],
    times: NDArray[np.float64], config: TrackletDPConfig, search: TrackletSearchCounts,
) -> list[list[_Tracklet]]:
    tracklets: list[list[_Tracklet]] = [[] for _ in times]
    choices = [np.flatnonzero(mask) for mask in eligible]
    for first in range(len(times) - _MIN_TRACKLET_POINTS + 1):
        paths: NDArray[np.int64] = np.empty((1, 0), np.int64)
        for last in range(first, min(first + config.max_tracklet_points, len(times))):
            elapsed = times[last] - times[first]
            step = times[last] - times[last - 1] if last > first else 0.
            if not len(choices[last]) or elapsed > config.max_tracklet_seconds or step > config.max_gap_seconds:
                break
            paths = np.column_stack((np.repeat(paths, len(choices[last]), axis=0), np.tile(choices[last], len(paths))))
            search.local_proposals += len(paths)
            frames = np.arange(first, last + 1)
            samples = points[frames, paths]
            if step > 0:
                speed = np.linalg.norm(samples[:, -1] - samples[:, -2], axis=1) / step
                valid = speed <= config.max_speed_diagonal_per_second
                search.local_motion_rejected += int((~valid).sum())
                paths, samples = paths[valid], samples[valid]
            if not len(paths):
                break

            reward = scores[frames, paths].sum(axis=1, dtype=np.float64)
            priority = reward
            coeff = None
            if len(frames) == 3:
                # Any triple defines a perfect quadratic. Prefer small changes from
                # the linear seed before ranking on the first supported quadratic fit.
                linear = samples[:, 1] + (samples[:, 1] - samples[:, 0]) * (step / (times[first + 1] - times[first]))
                error = np.linalg.norm(samples[:, 2] - linear, axis=1) / config.fit_tolerance_diagonal
                priority = reward - config.fit_cost_weight * error
            elif len(frames) >= _MIN_TRACKLET_POINTS:
                dt = (times[frames] - times[first]) / elapsed
                basis = np.column_stack((np.ones(len(dt)), dt, dt * dt))
                coeff = np.linalg.pinv(basis) @ samples
                error = np.linalg.norm(basis @ coeff - samples, axis=2) / config.fit_tolerance_diagonal
                valid = (error <= 1).all(axis=1)
                search.local_motion_rejected += int((~valid).sum())
                paths, coeff = paths[valid], coeff[valid] / np.array([1., elapsed, elapsed**2])[:, None]
                reward = reward[valid] - config.fit_cost_weight * np.square(error[valid]).sum(axis=1)
                priority = reward
            if not len(paths):
                break

            order = np.argsort(-priority, kind="stable")[:config.beam_width]
            search.beam_pruned += len(paths) - len(order)
            if coeff is not None:
                retained = order[:config.max_tracklets_per_span]
                search.tracklets_pruned += len(order) - len(retained)
                tracklets[last].extend(
                    _Tracklet(first, last, paths[i].copy(), coeff[i].copy(), float(reward[i])) for i in retained
                )
            paths = paths[order]
    search.tracklets_retained = sum(map(len, tracklets))
    search.max_tracklets_at_end = max(map(len, tracklets), default=0)
    return tracklets


def _position(coeff: NDArray[np.float64], dt: NDArray[np.float64]) -> NDArray[np.float64]:
    t = dt[..., None]
    return coeff[..., 0, :] + t * (coeff[..., 1, :] + t * coeff[..., 2, :])


def _velocity(coeff: NDArray[np.float64], dt: NDArray[np.float64]) -> NDArray[np.float64]:
    return coeff[..., 1, :] + 2 * dt[..., None] * coeff[..., 2, :]


def _links(
    previous: list[_Path], current: _Tracklet, times: NDArray[np.float64], config: TrackletDPConfig,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Return finite costs for supported continuation and direction-change edges."""
    left_first = times[[path.tracklet.first for path in previous]]
    left_last = times[[path.tracklet.last for path in previous]]
    left_fit = np.stack([path.tracklet.coefficients for path in previous])
    right_first = times[current.first]
    right_fit = current.coefficients
    middle_left = (right_first + left_last) / 2 - left_first
    middle_right = (left_last - right_first) / 2
    left_velocity = _velocity(left_fit, middle_left)
    right_velocity = _velocity(right_fit, middle_right)
    velocity_error = np.linalg.norm(left_velocity - right_velocity, axis=1) / config.velocity_tolerance_diagonal_per_second

    # Check both ends of the boundary to discourage a switch between paths
    # that cross in the gap but predict different positions and velocities.
    left_error = np.linalg.norm(_position(left_fit, left_last - left_first)
                                - _position(right_fit, left_last - right_first), axis=1)
    right_error = np.linalg.norm(_position(left_fit, right_first - left_first) - right_fit[0], axis=1)
    position_error = np.maximum(left_error, right_error) / config.link_tolerance_diagonal
    cost = np.full(len(previous), np.inf)
    continuation = (position_error <= 1) & (velocity_error <= 1)
    cost[continuation] = config.link_cost_weight * (position_error[continuation] + velocity_error[continuation])

    turn: NDArray[np.bool_] = np.zeros(len(previous), bool)
    if config.enable_turns:
        midpoint_error = np.linalg.norm(_position(left_fit, middle_left) - _position(right_fit, middle_right), axis=1)
        contact_error = np.minimum(np.minimum(left_error, right_error), midpoint_error) / config.turn_tolerance_diagonal
        product = np.linalg.norm(left_velocity, axis=1) * np.linalg.norm(right_velocity, axis=1)
        dot = np.sum(left_velocity * right_velocity, axis=1)
        adjacent = np.array([path.tracklet.last == current.first - 1 for path in previous])
        turn_cost = config.turn_cost + config.link_cost_weight * contact_error
        turn = (adjacent & (contact_error <= 1) & (product > 0)
                & (dot <= cos(radians(config.turn_min_degrees)) * product) & (turn_cost < cost))
        cost[turn] = turn_cost[turn]
    return cost, turn


def _trace_paths(
    tracklets: list[list[_Tracklet]], times: NDArray[np.float64], config: TrackletDPConfig, search: TrackletSearchCounts,
) -> _Path | None:
    # At boundary i, idle_score[i] ends with a null at frame i - 1.
    # A track can restart independently after null, paying both endpoint costs.
    idle_score = np.zeros(len(times) + 1)
    idle_tail: list[_Path | None] = [None] * (len(times) + 1)
    paths_by_end: list[list[_Path]] = []
    best_end: _Path | None = None
    for end, ending_here in enumerate(tracklets):
        idle_score[end + 1] = idle_score[end] - config.missing_cost
        idle_tail[end + 1] = idle_tail[end]
        if best_end is not None:
            to_idle = best_end.score - config.end_cost - config.missing_cost
            if to_idle > idle_score[end + 1]:
                idle_score[end + 1], idle_tail[end + 1] = to_idle, best_end

        paths: list[_Path] = []
        for piece in ending_here:
            start = piece.first
            best = idle_score[start] - config.start_cost
            predecessor = idle_tail[start]
            reason = SelectionReason.TRACKLET_START if predecessor is None else SelectionReason.TRACKLET_REACQUIRED
            first = max(0, start - config.max_gap_frames - 1)
            previous = [
                path for frame in range(start - 1, first - 1, -1)
                if times[start] - times[frame] <= config.max_gap_seconds
                for path in paths_by_end[frame]
            ]
            if previous:
                costs, turns = _links(previous, piece, times, config)
                valid = np.flatnonzero(np.isfinite(costs))
                retained = valid[np.argsort(costs[valid], kind="stable")[:config.max_transitions_per_tracklet]]
                search.transition_pairs += len(previous)
                search.transition_motion_rejected += len(previous) - len(valid)
                search.transitions_pruned += len(valid) - len(retained)
                search.transitions_retained += len(retained)
                search.max_transitions_at_tracklet = max(search.max_transitions_at_tracklet, len(retained))
                for i in retained:
                    path = previous[i]
                    gap = start - path.tracklet.last - 1
                    linked = path.score - gap * config.missing_cost - costs[i]
                    if linked > best:
                        best, predecessor = linked, path
                        if turns[i]:
                            reason = SelectionReason.TRACKLET_TURN
                        else:
                            reason = SelectionReason.TRACKLET_GAP if gap else SelectionReason.TRACKLET_CONTINUATION
            paths.append(_Path(piece, best + piece.reward, predecessor, reason))
        paths_by_end.append(paths)
        best_end = max(paths, key=lambda path: path.score, default=None)
    if best_end is not None and best_end.score - config.end_cost > idle_score[-1]:
        return best_end
    return idle_tail[-1]


def select_tracklet_dp(
    candidates: BallCandidateSet, timestamps_s: NDArray[np.float64], image_size_wh: tuple[int, int], config: TrackletDPConfig,
) -> CandidateSelection:
    """Select at most one real candidate per frame; null states carry no positions."""
    count = len(candidates.scores)
    validate_timestamps(timestamps_s, count)
    points = candidates.uv_px.astype(np.float64) / hypot(*image_size_wh)
    search = TrackletSearchCounts()
    tracklets = _tracklets_by_end(points, candidates.scores, candidates.eligible, timestamps_s, config, search)
    path = _trace_paths(tracklets, timestamps_s, config, search)
    reason = missing_reasons(candidates)
    reason[candidates.eligible.any(axis=1)] = SelectionReason.TRACKLET_NULL
    indices: NDArray[np.int64] = np.full(count, -1, np.int64)
    track_start: NDArray[np.bool_] = np.zeros(count, bool)
    while path is not None:
        piece = path.tracklet
        indices[piece.first:piece.last + 1] = piece.indices
        reason[piece.first:piece.last + 1] = SelectionReason.TRACKLET_SUPPORT
        reason[piece.first] = path.reason
        track_start[piece.first] = path.reason in (SelectionReason.TRACKLET_START, SelectionReason.TRACKLET_REACQUIRED)
        path = path.previous
    return CandidateSelection(indices, reason, search, track_start=track_start)
