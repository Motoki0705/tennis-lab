"""Common native-frame intervals, paired training packs and evaluation owners."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.data.windows.intervals import mask_intervals

LABEL_KINDS = ("masked", "observed", "reviewed_empty", "out_of_frame", "estimated_positive")
EDGE_BINS = ("0", "1-7", "8-15", "16-31", "32-63", "64+")


@dataclass(frozen=True)
class AllFrameWindowConfig:
    window_length: int
    max_window_length: int = 128
    pack_length: int = 128
    pack_stride: int = 16
    frame_step: int = 1
    timestamp_gap_factor: float = 2.5

    def __post_init__(self) -> None:
        values = (self.window_length, self.max_window_length, self.pack_length, self.pack_stride, self.frame_step)
        if any(type(v) is not int for v in values):
            raise ValueError("All-frame lengths and strides must be integers")
        if (self.window_length < 2 or self.window_length % 2 or self.window_length > self.max_window_length
                or self.pack_length != self.max_window_length or self.pack_length % self.window_length):
            raise ValueError("Even T must divide the pack length, which equals the common maximum T")
        if self.frame_step != 1 or not 1 <= self.pack_stride <= self.pack_length:
            raise ValueError("All-frame windows require native frame_step=1 and 1 <= pack stride <= pack length")
        if not math.isfinite(self.timestamp_gap_factor) or self.timestamp_gap_factor <= 1:
            raise ValueError("Timestamp gap factor must exceed one")


def window_starts(start: int, stop: int, length: int, stride: int) -> list[int]:
    """Left-anchored grid plus a single real-frame tail; never pad or repeat."""
    if (any(type(v) is not int for v in (start, stop, length, stride))
            or start < 0 or stop < start or length < 1 or not 1 <= stride <= length):
        raise ValueError("Invalid interval, window length or stride")
    last = stop - length
    if last < start:
        return []
    starts = list(range(start, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


@dataclass(frozen=True)
class FrameAxis:
    target: NDArray[np.bool_]
    times: NDArray[np.float64]


def _eligible_spans(states: FrameAxis, timestamp_gap_factor: float) -> list[tuple[int, int]]:
    """Split target frames at reference-only frames and native PTS gaps."""
    differences = np.diff(states.times)
    cuts = np.flatnonzero(differences > timestamp_gap_factor * np.median(differences)) + 1 if len(differences) else []
    spans: list[tuple[int, int]] = []
    for start, stop in mask_intervals(states.target):
        bounds = [start, *(int(c) for c in cuts if start < c < stop), stop]
        spans.extend(zip(bounds[:-1], bounds[1:], strict=True))
    return spans


def common_intervals(states: FrameAxis, config: AllFrameWindowConfig) -> list[tuple[int, int]]:
    # Use the existing native-PTS/reference barriers without a play-density gate.
    spans = _eligible_spans(states, config.timestamp_gap_factor)
    return [(a, b) for a, b in spans if b - a >= config.max_window_length]


def training_packs(
    intervals: list[tuple[int, int]], codes: NDArray[np.uint8], config: AllFrameWindowConfig,
    *, require_position: bool = True,
) -> list[dict[str, int]]:
    prefix = np.r_[0, np.cumsum(((codes == 1) | (codes == 4)) if require_position else codes != 0)]
    return [dict(start=start, interval_index=i) for i, (a, b) in enumerate(intervals)
            for start in window_starts(a, b, config.pack_length, config.pack_stride)
            if prefix[start + config.pack_length] > prefix[start]]


def child_starts(pack_start: int, config: AllFrameWindowConfig) -> list[int]:
    return list(range(pack_start, pack_start + config.pack_length, config.window_length))


def owner_starts(start: int, stop: int, length: int) -> NDArray[np.int64]:
    """Nearest input center, then earliest start; independent of labels/scores."""
    if length < 2 or length % 2:
        raise ValueError("Evaluation requires an even window length >= 2")
    owners: NDArray[np.int64] = np.full(stop - start, -1, dtype=np.int64)
    best: NDArray[np.int64] = np.full(stop - start, np.iinfo(np.int64).max, dtype=np.int64)
    for first in window_starts(start, stop, length, length // 2):
        distance = np.abs(2 * np.arange(first, first + length) - (2 * first + length - 1))
        section = slice(first - start, first - start + length)
        better = distance < best[section]
        best[section][better] = distance[better]
        owners[section][better] = first
    if (owners < 0).any():
        raise ValueError("Uncovered common evaluation frame")
    return owners


def evaluation_windows(intervals: list[tuple[int, int]], length: int) -> list[dict[str, Any]]:
    windows = []
    for i, (a, b) in enumerate(intervals):
        owners = owner_starts(a, b, length)
        # Centers are ordered, so each window owns one contiguous, nonempty range.
        boundaries = np.r_[0, np.flatnonzero(np.diff(owners)) + 1, len(owners)]
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
            windows.append(dict(start=int(owners[left]), interval_index=i,
                                owner_range=[a + int(left), a + int(right)]))
    return windows
