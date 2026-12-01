"""Controlled omissions and position errors on an annotated ball trajectory."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from math import floor, isfinite
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .coverage import BallSamples

FrameSpan = tuple[int, int]
GapSide = Literal["before", "after"]


def _check_frame(frame: int, frames: int) -> None:
    if not 0 <= frame < frames:
        raise ValueError(f"Frame {frame} is outside the clip of length {frames}")


def event_windows(
    frames: int, anchors: Iterable[int], radius: int
) -> tuple[FrameSpan, ...]:
    """Return the inclusive event windows as half-open spans clipped to the clip."""
    if frames < 1 or radius < 0:
        raise ValueError("Event windows require a nonempty clip and nonnegative radius")
    spans = []
    for frame in anchors:
        _check_frame(frame, frames)
        spans.append((max(0, frame - radius), min(frames, frame + radius + 1)))
    return tuple(spans)


def span_mask(frames: int, spans: Iterable[FrameSpan]) -> NDArray[np.bool_]:
    mask: NDArray[np.bool_] = np.zeros(frames, dtype=np.bool_)
    for start, stop in spans:
        if not 0 <= start < stop <= frames:
            raise ValueError(
                f"Invalid half-open span [{start}, {stop}) for {frames} frames"
            )
        mask[start:stop] = True
    return mask


def valid_block_starts(valid: NDArray[np.bool_], length: int) -> NDArray[np.intp]:
    """Find every start of a contiguous all-valid block of the exact length."""
    if valid.ndim != 1 or valid.dtype != np.bool_ or length < 1:
        raise ValueError("Blocks require a boolean frame vector and positive length")
    prefix = np.cumsum(np.concatenate(([0], valid)), dtype=np.intp)
    return np.flatnonzero(prefix[length:] - prefix[:-length] == length)


def eligible_gap_anchors(
    valid: NDArray[np.bool_], anchors: Sequence[int], length: int
) -> tuple[int, ...]:
    """Keep distinct anchors with an observed center and a full block on both sides."""
    if length < 1:
        raise ValueError("A gap must have positive length")
    eligible = set(valid_block_starts(valid, 2 * length + 1) + length)
    for frame in anchors:
        _check_frame(frame, len(valid))
    return tuple(sorted(eligible.intersection(anchors)))


def event_gap(frame: int, length: int, side: GapSide) -> FrameSpan:
    """Locate a gap adjacent to the event and leave the event frame intact."""
    if length < 1:
        raise ValueError("A gap must have positive length")
    if side == "before":
        return frame - length, frame
    if side == "after":
        return frame + 1, frame + 1 + length
    raise ValueError(f"Unsupported gap side: {side}")


def retain_annotations(reference: BallSamples, keep: NDArray[np.bool_]) -> BallSamples:
    """Keep only valid reference observations inside the supplied frame mask."""
    if keep.shape != reference.observed.shape or keep.dtype != np.bool_:
        raise ValueError("Retention must use a boolean mask on the reference clock")
    valid = reference.observed & keep
    positions = np.zeros_like(reference.positions)
    positions[valid] = reference.positions[valid]
    return BallSamples(positions, valid, valid)


def _random_frames(
    valid: NDArray[np.bool_], fraction: float, rng: np.random.Generator
) -> NDArray[np.intp]:
    if not 0 <= fraction <= 1:
        raise ValueError("Frame fractions must lie in [0, 1]")
    frames = np.flatnonzero(valid)
    count = floor(len(frames) * fraction + 0.5)
    selected: NDArray[np.intp] = rng.permutation(frames)[:count]
    return selected


def uniform_missing(
    reference: BallSamples, fraction: float, rng: np.random.Generator
) -> BallSamples:
    """Remove a rounded fraction of the observed points without replacement."""
    keep = reference.observed.copy()
    keep[_random_frames(keep, fraction, rng)] = False
    return retain_annotations(reference, keep)


def _perturb(
    reference: BallSamples,
    frames: NDArray[np.intp],
    offsets: NDArray[np.float64],
) -> BallSamples:
    positions = reference.positions.copy()
    positions[frames] = positions[frames].astype(np.float64) + offsets
    return BallSamples(positions, reference.observed, reference.available)


def gaussian_error(
    reference: BallSamples, sigma_m: float, rng: np.random.Generator
) -> BallSamples:
    """Add independent per-frame and per-axis Gaussian errors in meters."""
    if not isfinite(sigma_m) or sigma_m < 0:
        raise ValueError("Gaussian sigma must be finite and nonnegative")
    frames = np.flatnonzero(reference.observed)
    return _perturb(reference, frames, rng.standard_normal((len(frames), 3)) * sigma_m)


def outlier_error(
    reference: BallSamples,
    fraction: float,
    displacement_m: float,
    rng: np.random.Generator,
) -> BallSamples:
    """Displace a rounded fraction of the observations in uniform 3D directions."""
    if not isfinite(displacement_m) or displacement_m <= 0:
        raise ValueError("Outlier displacement must be finite and positive")
    frames = _random_frames(reference.observed, fraction, rng)
    directions = rng.standard_normal((len(frames), 3))
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("An outlier direction has zero length")
    return _perturb(reference, frames, directions / norms * displacement_m)
