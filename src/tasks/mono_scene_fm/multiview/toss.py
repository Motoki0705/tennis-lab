"""Where to look for the release of a toss, from the free flight before the serve.

The hand also moves the ball upwards, so the end of the parabola is not the release.
The time at which it rises through a usual release height is closer to the frames that
a person confirmed on match_001 (E028).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .events import FPS, GRAVITY, Array, Contact, Mask, flight, spikes

RELEASE_M = 1.7
FLIGHT_M = (0.08, 0.2)  # distance from the parabola; the second for noisy clips
MIN_FRAMES = 30
LOST_FRAMES = 4
SEED_FRAMES = 10
STARTS = (2, 5, 8, 11)  # seen frames to leave out before the racket
REACH_FRAMES = 110


@dataclass(frozen=True)
class Toss:
    """``release`` is an estimate in cam0 clip frames, and may be before the clip."""

    release: float
    first: int  # first and number of frames that follow the parabola
    frames: int
    residual: float
    lowest: float  # height of the parabola at ``first`` (m)


def _trace(
    points: Array, frames: NDArray[np.int64], start: int, tolerance: float
) -> tuple[Array, float, list[int]]:
    """Grow one parabola backwards from ``frames[start]``. Its time 0 is frame 0."""
    used = frames[start : start + SEED_FRAMES].tolist()
    state, residual = flight(points[used], np.array(used, float))
    lost = 0
    for i in frames[start + SEED_FRAMES :].tolist():
        if np.linalg.norm(at(state, i) - points[i]) < tolerance:
            used.append(i)
            state, residual = flight(points[used], np.array(used, float))
            lost = 0
        else:
            lost += 1
            if lost == LOST_FRAMES:
                break
    return state, residual, used


def at(state: Array, frame: float) -> Array:
    t = frame / FPS
    position: Array = state[0] + t * state[1] + 0.5 * t**2 * GRAVITY
    return position


def find_toss(points: Array, valid: Mask, serve: Contact) -> Toss | None:
    """None if no long flight before the serve passes the release height upwards."""
    valid = valid & ~spikes(points, valid)
    frames: NDArray[np.int64] = np.flatnonzero(valid[: serve.low])[::-1]
    frames = frames[frames > serve.frame - REACH_FRAMES]
    for tolerance in FLIGHT_M:
        # The last frames can already be off the flight, next to the racket.
        starts = [s for s in STARTS if s + SEED_FRAMES <= len(frames)]
        traces = [_trace(points, frames, s, tolerance) for s in starts]
        if not traces:
            return None
        state, residual, used = max(traces, key=lambda t: len(t[2]))
        if len(used) >= MIN_FRAMES:
            break
    else:
        return None
    g, z, up = -GRAVITY[2], state[0, 2], state[1, 2]
    square = up**2 + 2 * g * (z - RELEASE_M)
    if square < 0:
        return None
    release = (up - np.sqrt(square)) / g * FPS
    lowest = float(at(state, used[-1])[2])
    return Toss(float(release), used[-1], len(used), residual, lowest)
