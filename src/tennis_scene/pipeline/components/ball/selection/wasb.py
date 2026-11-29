"""Camera-local gate based on WASB §3.3, Eq. 4."""

from collections import deque
from dataclasses import dataclass
from math import hypot, isfinite

import numpy as np
from numpy.typing import NDArray

from .contracts import (
    BallCandidateSet,
    CandidateSelection,
    SelectionReason,
    missing_reasons,
    validate_timestamps,
)


@dataclass(frozen=True)
class WasbConfig:
    radius_diagonal: float
    max_gap_frames: int
    max_gap_seconds: float

    def __post_init__(self) -> None:
        if any(not isfinite(value) or value <= 0 for value in (self.radius_diagonal, self.max_gap_seconds)):
            raise ValueError("WASB radius and link time must be finite and positive")
        if type(self.max_gap_frames) is not int or self.max_gap_frames < 0:
            raise ValueError("WASB max_gap_frames must be a nonnegative integer")


def _predict(points: NDArray[np.float64], times: NDArray[np.float64], next_time: float) -> NDArray[np.float64]:
    first, last = np.diff(times)
    earlier_velocity, last_velocity = np.diff(points, axis=0) / np.array([first, last])[:, None]
    acceleration = 2 * (last_velocity - earlier_velocity) / (first + last)
    # Equal PTS spacing reduces to WASB's last displacement plus 1.5 second differences.
    horizon = next_time - times[-1]
    return points[-1] + (last_velocity + acceleration * last) * horizon + acceleration * horizon**2 / 2


def select_wasb(
    candidates: BallCandidateSet, timestamps_s: NDArray[np.float64], image_size_wh: tuple[int, int], config: WasbConfig,
) -> CandidateSelection:
    """Gate on three consecutive anchors, using actual time across a bounded hole."""
    count = len(candidates.scores)
    validate_timestamps(timestamps_s, count)
    indices: NDArray[np.int64] = np.full(count, -1, np.int64)
    reason = missing_reasons(candidates)
    track_start: NDArray[np.bool_] = np.zeros(count, bool)
    history: deque[int] = deque(maxlen=3)
    had_track = False
    radius = config.radius_diagonal * hypot(*image_size_wh)
    for frame in range(count):
        if history and (frame - history[-1] - 1 > config.max_gap_frames
                        or timestamps_s[frame] - timestamps_s[history[-1]] > config.max_gap_seconds):
            history.clear()
        eligible = np.flatnonzero(candidates.eligible[frame])
        if not len(eligible):
            continue
        if len(history) == 3:
            anchors = np.asarray(history)
            points = candidates.uv_px[anchors, indices[anchors]].astype(np.float64)
            predicted = _predict(points, timestamps_s[anchors], timestamps_s[frame])
            error = np.linalg.norm(candidates.uv_px[frame, eligible] - predicted, axis=1)
            eligible = eligible[error <= radius]
            if not len(eligible):
                reason[frame] = SelectionReason.WASB_GATE_REJECTED
                continue
            reason[frame] = SelectionReason.WASB_GATE_ACCEPTED
        else:
            reason[frame] = (SelectionReason.WASB_REACQUIRED if had_track and not history
                             else SelectionReason.WASB_INITIALIZED)
        track_start[frame] = not history
        if history and frame != history[-1] + 1:
            # A bounded gap keeps the track, but breaks the consecutive prediction anchors.
            history.clear()
        indices[frame] = eligible[0]  # Descending scores with a stable raw-first tie break.
        history.append(frame)
        had_track = True
    return CandidateSelection(indices, reason, track_start=track_start)
