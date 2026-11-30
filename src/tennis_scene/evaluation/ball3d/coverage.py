"""Align detector-supported and estimated 3D ball samples to a reference clock."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray

_FRAME_ROUNDOFF = 1e-9


@dataclass(frozen=True, slots=True)
class BallSamples:
    positions: NDArray[np.float32]
    observed: NDArray[np.bool_]
    available: NDArray[np.bool_]

    def __post_init__(self) -> None:
        frames = self.available.size
        if (
            self.positions.shape != (frames, 3)
            or self.positions.dtype != np.float32
            or self.observed.shape != (frames,)
            or self.available.shape != (frames,)
            or self.observed.dtype != np.bool_
            or self.available.dtype != np.bool_
        ):
            raise ValueError(
                "Ball samples require float32 XYZ and aligned boolean masks"
            )
        if (
            np.any(self.observed & ~self.available)
            or not np.isfinite(self.positions[self.available]).all()
        ):
            raise ValueError(
                "Observed samples must be available with finite coordinates"
            )


@dataclass(frozen=True, slots=True)
class FrameInterval:
    """A half-open time interval with a uniform source frame grid."""

    start_sec: float
    end_sec: float
    fps: float
    frames: int

    def __post_init__(self) -> None:
        if (
            not all(isfinite(x) for x in (self.start_sec, self.end_sec, self.fps))
            or self.start_sec >= self.end_sec
            or self.fps <= 0
            or not isinstance(self.frames, int)
            or self.frames < 1
            or abs((self.end_sec - self.start_sec) * self.fps - self.frames) >= 1
        ):
            raise ValueError(
                "Ball samples must follow the declared half-open interval and FPS"
            )


@dataclass(frozen=True, slots=True)
class TimedBall:
    start_sec: float
    end_sec: float
    fps: float
    samples: BallSamples

    def __post_init__(self) -> None:
        FrameInterval(self.start_sec, self.end_sec, self.fps, len(self.samples.available))

    @property
    def interval(self) -> FrameInterval:
        return FrameInterval(
            self.start_sec, self.end_sec, self.fps, len(self.samples.available)
        )


def match_donor_frames(
    sources: Sequence[FrameInterval], times: NDArray[np.float64]
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Return source and local frame indices in input order, or -1 for a miss."""
    if (
        times.ndim != 1
        or times.dtype.type is not np.float64
        or not np.isfinite(times).all()
        or np.any(times[1:] <= times[:-1])
    ):
        raise ValueError("Target times must be a finite, strictly increasing float64 vector")
    order = sorted(range(len(sources)), key=lambda index: sources[index].start_sec)
    donors = [sources[index] for index in order]
    starts = np.array([source.start_sec for source in donors], dtype=np.float64)
    ends = np.array([source.end_sec for source in donors], dtype=np.float64)
    rates = np.array([source.fps for source in donors], dtype=np.float64)
    gaps = starts[1:] - ends[:-1]
    boundary_roundoff_sec = _FRAME_ROUNDOFF / np.maximum(rates[1:], rates[:-1])
    latest_previous_end = np.maximum.accumulate(ends)[:-1]
    # The adjacent check applies each earlier donor's tolerance to its closest
    # successor. The prefix maximum checks all earlier ends at the new donor's FPS.
    if (
        np.any(gaps < -boundary_roundoff_sec)
        or np.any(latest_previous_end - starts[1:] > _FRAME_ROUNDOFF / rates[1:])
        or np.any(starts[1:] == starts[:-1])
    ):
        raise ValueError("Ball donor intervals overlap")

    touching = np.flatnonzero(gaps <= boundary_roundoff_sec)
    shared = starts[touching + 1] - boundary_roundoff_sec[touching]
    ends[touching] = shared
    starts[touching + 1] = shared
    if np.any(starts >= ends) or np.any(ends[:-1] > starts[1:]):
        raise ValueError("Ball donor boundaries must form ordered, disjoint intervals")

    # A shared boundary belongs to the later donor. Searching the ordered bounds
    # on the same reference axis keeps the resulting frame slices disjoint.
    first_frames = np.asarray(np.searchsorted(times, starts))
    end_frames = np.asarray(np.searchsorted(times, ends))
    source_indices: NDArray[np.intp] = np.full(len(times), -1, np.intp)
    frame_indices: NDArray[np.intp] = np.full(len(times), -1, np.intp)
    half_frame = 0.5 + _FRAME_ROUNDOFF
    for index, source, first, end in zip(order, donors, first_frames, end_frames, strict=True):
        relative = (times[first:end] - np.float64(source.start_sec)) * source.fps
        earlier = np.floor(relative).astype(np.intp)
        nearest = np.where(relative - earlier <= half_frame, earlier, earlier + 1)
        donor_frames = nearest.clip(0, source.frames - 1)
        close = np.abs(relative - donor_frames) <= half_frame
        target_frames = np.flatnonzero(close) + first
        source_indices[target_frames] = index
        frame_indices[target_frames] = donor_frames[close]
    return source_indices, frame_indices


def sample_ball(
    sources: Sequence[TimedBall], times: NDArray[np.float64]
) -> BallSamples:
    """Sample each half-open interval, breaking ties toward the earlier frame."""
    source_indices, frame_indices = match_donor_frames(
        [source.interval for source in sources], times
    )
    positions: NDArray[np.float32] = np.zeros((len(times), 3), np.float32)
    observed: NDArray[np.bool_] = np.zeros(len(times), np.bool_)
    available: NDArray[np.bool_] = np.zeros(len(times), np.bool_)
    for index in np.unique(source_indices[source_indices >= 0]):
        target_frames = np.flatnonzero(source_indices == index)
        donor_frames = frame_indices[target_frames]
        samples = sources[index].samples
        available[target_frames] = samples.available[donor_frames]
        observed[target_frames] = samples.observed[donor_frames]
        valid = samples.available[donor_frames]
        positions[target_frames[valid]] = samples.positions[donor_frames[valid]]
    return BallSamples(positions, observed, available)


@dataclass(frozen=True, slots=True)
class BallCoverage:
    frames: int
    reference_frames: int
    observed_frames: int
    available_frames: int
    observed_errors_m: NDArray[np.float64]
    available_errors_m: NDArray[np.float64]


def compare_ball(samples: BallSamples, reference: BallSamples) -> BallCoverage:
    if samples.positions.shape != reference.positions.shape:
        raise ValueError("Ball samples and reference must share a frame axis")
    overlap = samples.available & reference.available
    delta = samples.positions[overlap].astype(np.float64) - reference.positions[overlap]
    errors = np.linalg.norm(delta, axis=1)
    return BallCoverage(
        len(overlap),
        int(reference.available.sum()),
        int(samples.observed.sum()),
        int(samples.available.sum()),
        errors[samples.observed[overlap]],
        errors,
    )


def summarize_ball_coverage(rows: Sequence[BallCoverage]) -> dict[str, object]:
    reference = sum(row.reference_frames for row in rows)

    def result(parts: Sequence[NDArray[np.float64]], frames: int) -> dict[str, object]:
        errors = np.concatenate(parts) if parts else np.empty(0, np.float64)
        return {
            "frames": frames,
            "recalled_frames": len(errors),
            "recall": len(errors) / reference if reference else None,
            "position_error_median_m": float(np.median(errors))
            if len(errors)
            else None,
            "position_error_p90_m": float(np.quantile(errors, 0.90))
            if len(errors)
            else None,
        }

    return {
        "frames": sum(row.frames for row in rows),
        "reference_frames": reference,
        "observed": result(
            [row.observed_errors_m for row in rows],
            sum(row.observed_frames for row in rows),
        ),
        "available": result(
            [row.available_errors_m for row in rows],
            sum(row.available_frames for row in rows),
        ),
    }


@dataclass(frozen=True, slots=True)
class SpanCoverage:
    frames: int
    observed: int
    longest_gap: int


def span_coverage(mask: NDArray[np.bool_], start: int, end: int) -> SpanCoverage:
    """Count observed frames and the longest missing run in a half-open span."""
    if mask.ndim != 1 or mask.dtype != np.bool_ or not 0 <= start < end <= len(mask):
        raise ValueError(
            "Continuity requires a nonempty frame span within the observation mask"
        )
    selected = mask[start:end]
    edges = np.flatnonzero(np.diff(~selected, prepend=False, append=False))
    gaps = edges[1::2] - edges[::2]
    return SpanCoverage(end - start, int(selected.sum()), int(gaps.max(initial=0)))


def summarize_span_coverage(
    rows: Sequence[SpanCoverage],
) -> dict[str, int | float | None]:
    frames = sum(row.frames for row in rows)
    observed = sum(row.observed for row in rows)
    complete = sum(row.longest_gap == 0 for row in rows)
    return {
        "spans": len(rows),
        "frames": frames,
        "observed_frames": observed,
        "observed_rate": observed / frames if frames else None,
        "continuous_spans": complete,
        "continuous_rate": complete / len(rows) if rows else None,
        "longest_gap_frames": max((row.longest_gap for row in rows), default=None),
    }
