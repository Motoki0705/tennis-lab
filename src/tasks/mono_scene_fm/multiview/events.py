"""Contact candidates from the ball path alone. No player positions are available.

A rally ball changes its direction along the court only at a racket (or the net), so
shots are the turns between two crossings. Bounces and net contacts come from the
existing rule detector. The time of every contact is where two free flights meet.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.ball_events.rules import RuleThresholds, detect_ball_events
from src.utils.schema.court import HALF_LENGTH, NET_HEIGHT_CENTER

from .lens import Array
from .source import FPS

Mask: TypeAlias = NDArray[np.bool_]
Kind: TypeAlias = Literal["serve", "shot", "bounce", "net"]
GRAVITY = np.array([0.0, 0.0, -9.81])
SPIKE_M = 0.3
CROSSING_MPS = 3.0  # along the court; a rolling or dribbled ball stays below
CROSSING_FRAMES = 4
FLIGHT_FRAMES = 6  # valid frames of one side that describe the flight at a contact
FLIGHT_REACH = 12
SERVE_HEIGHT = (2.1, 3.2)  # an overhead serve; a high groundstroke stays below
BLOCK_MPS = 8.0
BOUNCE_M = 0.15  # a turn above this is a low shot and not a bounce
NET_CLEAR_M = 0.1
SAME_NET_FRAMES = 15
# Lower than the defaults of the detector: a player's position is not available.
RULES = RuleThresholds(
    shot_near_delta_mps=5, shot_ball_only_delta_mps=5, shot_min_outgoing_mps=3
)
SERVE_DEPTH = (HALF_LENGTH - 2.5, HALF_LENGTH + 1.5)
SHARP_FRAMES = 4  # a contact is timed when both sides are seen this close to it


@dataclass(frozen=True)
class Contact:
    """``frame`` is a cam0 clip frame. The contact lies in ``[low, high]``."""

    kind: Kind
    frame: int
    low: int
    high: int
    position: tuple[float, float, float]
    before: tuple[float, float, float]  # velocity, m/s
    after: tuple[float, float, float]  # both NaN if no two flights explain it

    @property
    def sharp(self) -> bool:
        return self.high - self.low <= SHARP_FRAMES


@dataclass(frozen=True)
class Crossing:
    """The ball travels towards +Y (``sign`` 1) or -Y between two turns."""

    sign: int
    first: int
    last: int


def spikes(points: Array, valid: Mask) -> Mask:
    """Up to three frames off the lines that both neighbouring sides extend to them.

    A real kink lies on at least one of the two lines and is kept.
    """
    bad: Mask = np.zeros(len(valid), bool)
    for run in (1, 2, 3):
        good = np.flatnonzero(valid & ~bad)
        for i in range(2, len(good) - run - 1):
            a, b = good[i - 2 : i]
            first, last = good[i], good[i + run - 1]
            c, d = good[i + run : i + run + 2]
            if last - first >= run or first - a > 4 or d - last > 4:
                continue
            left = points[b] + (points[b] - points[a]) * (first - b) / (b - a)
            right = points[c] - (points[d] - points[c]) * (c - last) / (d - c)
            off = min(
                np.linalg.norm(left - points[first]),
                np.linalg.norm(right - points[last]),
            )
            if off > SPIKE_M:
                bad[good[i : i + run]] = True
    return bad


def velocity(points: Array, valid: Mask, half: int = 3) -> Array:
    """Regression slope over the valid frames within ``half`` frames, else NaN."""
    result: Array = np.full_like(points, np.nan)
    for i in range(len(points)):
        near = np.arange(max(0, i - half), min(len(points), i + half + 1))
        near = near[valid[near]]
        if len(near) >= 3 and near[0] <= i <= near[-1]:
            t = (near - near.mean()) / FPS
            result[i] = t @ points[near] / (t @ t)
    return result


def crossings(points: Array, valid: Mask) -> list[Crossing]:
    """Maximal spans of one travel direction. Gaps inside a span are bridged."""
    speed = np.nan_to_num(velocity(points, valid)[:, 1])
    sign = np.sign(speed) * (np.abs(speed) > CROSSING_MPS)
    spans: list[list[int]] = []  # sign, first, last, frames
    for i in np.flatnonzero(sign):
        if spans and spans[-1][0] == sign[i]:
            spans[-1][2:] = [int(i), spans[-1][3] + 1]
        else:
            spans.append([int(sign[i]), int(i), int(i), 1])
    result: list[Crossing] = []
    for s, first, last, count in spans:
        if count < CROSSING_FRAMES:
            continue
        if result and result[-1].sign == s:
            result[-1] = replace(result[-1], last=last)
        else:
            result.append(Crossing(s, first, last))
    return result


def flight(points: Array, frames: Array) -> tuple[Array, float]:
    """Position and velocity at frame 0 of a free flight, and its residual (m, rms)."""
    t = frames / FPS
    fall = 0.5 * np.outer(t**2, GRAVITY)
    design = np.c_[np.ones_like(t), t]
    state = np.linalg.lstsq(design, points - fall, rcond=None)[0]
    error = design @ state + fall - points
    return state, float(np.sqrt((error**2).sum(1).mean()))


def meet(
    points: Array,
    valid: Mask,
    low: int,
    high: int,
    kind: Kind,
    fits: Callable[[Array, Array], bool],
) -> Contact | None:
    """Split the valid frames around ``[low, high]`` into the two best free flights.

    ``fits`` accepts the velocities before and after: without it, two halves of one
    flight would fit best. The contact is the time of the closest approach. None if no
    accepted pair is seen.
    """
    seen = np.flatnonzero(valid)
    best: tuple[float, NDArray[np.int64], NDArray[np.int64], Array, Array] | None = None
    for k in range(np.searchsorted(seen, low), np.searchsorted(seen, high + 1) + 1):
        left, right = seen[max(0, k - FLIGHT_FRAMES) : k], seen[k : k + FLIGHT_FRAMES]
        if not len(left) or not len(right):
            continue
        left = left[left >= left[-1] - FLIGHT_REACH]
        right = right[right <= right[0] + FLIGHT_REACH]
        if len(left) < 3 or len(right) < 3:
            continue
        origin = left[-1]
        a, ea = flight(points[left], (left - origin).astype(float))
        b, eb = flight(points[right], (right - origin).astype(float))
        cost = float(np.hypot(ea, eb))
        if not fits(a[1], b[1]):
            continue
        if best is None or cost < best[0]:
            best = cost, left, right, a, b
    if best is None:
        return None
    _, left, right, a, b = best
    change = b[1] - a[1]
    if not change @ change > 0:
        return None
    end = (right[0] - left[-1]) / FPS
    t = float(np.clip((a[0] - b[0]) @ change / (change @ change), 0, end))
    drop = GRAVITY * t
    position = (a[0] + b[0] + t * (a[1] + b[1]) + t * drop) / 2
    x, y, z = position.tolist()
    ax, ay, az = (a[1] + drop).tolist()
    bx, by, bz = (b[1] + drop).tolist()
    return Contact(
        kind,
        round(left[-1] + t * FPS),
        int(left[-1]),
        int(right[0]),
        (x, y, z),
        (ax, ay, az),
        (bx, by, bz),
    )


def serves(points: Array, valid: Mask) -> list[Contact]:
    """A high, slow ball near a baseline that suddenly flies at the net."""
    seen = np.flatnonzero(valid)
    result: list[Contact] = []
    speed = np.linalg.norm(np.diff(points[seen], axis=0), axis=1)
    speed *= FPS / np.diff(seen)
    for k in range(5, len(seen) - 3):
        i = int(seen[k])
        y = points[i, 1]
        ahead = seen[k : k + 5]
        if (
            points[i, 2] < 1.7
            or ahead[-1] - i > FLIGHT_REACH
            or i - seen[k - 5] > 2 * FLIGHT_REACH
        ):
            continue
        toss = np.median(speed[k - 5 : k - 1])
        away = (points[ahead[-1]] - points[i]) * FPS / (ahead[-1] - i)
        if toss > 8 or -np.sign(y) * away[1] < 15:
            continue

        def launched(before: Array, after: Array, y: float = y) -> bool:
            return bool(np.hypot(*before[:2]) < 5 and -np.sign(y) * after[1] > 15)

        low, high = int(seen[k - 2]), int(ahead[2])
        contact = meet(points, valid, low, high, "serve", launched)
        if (
            contact is None
            or not SERVE_HEIGHT[0] < contact.position[2] < SERVE_HEIGHT[1]
            or not SERVE_DEPTH[0] < abs(contact.position[1]) < SERVE_DEPTH[1]
        ):
            continue
        if not result or contact.frame - result[-1].frame > FPS:
            result.append(contact)
    return result


def _unfitted(points: Array, last: int, first: int, kind: Kind) -> Contact:
    """A contact without two clear flights, halfway between the frames around it."""
    x, y, z = ((points[last] + points[first]) / 2).tolist()
    unknown = (float("nan"),) * 3
    middle = (last + first) // 2
    return Contact(kind, middle, last, first, (x, y, z), unknown, unknown)


def _rebound(before: Array, after: Array) -> bool:
    return bool(before[2] < 0 < after[2])


def _stopped(before: Array, after: Array) -> bool:
    return bool(abs(after[1]) < 0.7 * abs(before[1]))


def _blocked(before: Array, after: Array) -> bool:
    """A mishit: the ball goes up or drops instead of returning over the net."""
    slower = abs(after[1]) < 0.5 * abs(before[1])
    return bool(slower and np.linalg.norm(after - before) > BLOCK_MPS)


def under_net(points: Array, valid: Mask) -> list[tuple[int, int]]:
    """Seen frames before and after the ball passes the net plane below the tape."""
    seen = np.flatnonzero(valid)
    y, z = points[seen, 1], points[seen, 2]
    result = []
    for k in np.flatnonzero((y[:-1] * y[1:] < 0) & (np.diff(seen) <= SHARP_FRAMES)):
        height = z[k] + (z[k + 1] - z[k]) * y[k] / (y[k] - y[k + 1])
        if height < NET_HEIGHT_CENTER - NET_CLEAR_M:
            result.append((int(seen[k]), int(seen[k + 1])))
    return result


def _apart(found: list[Contact], contact: Contact, frames: int) -> bool:
    return all(
        contact.high < c.low - frames or c.high + frames < contact.low for c in found
    )


def contacts(points: Array, valid: Mask) -> list[Contact]:
    """All candidates in time order. ``points`` must be finite where ``valid``."""
    points = np.where(valid[:, None], points, np.nan).astype(np.float64)
    valid = valid & ~spikes(points, valid)
    found = serves(points, valid)
    for a, b in pairwise(crossings(points, valid)):

        def turned(before: Array, after: Array, a: int = a.sign) -> bool:
            return bool(a * before[1] > -1 and a * after[1] < -2)

        low, high = a.last - 3, b.first + 3
        if any(low - 6 <= c.frame <= high + 6 for c in found if c.kind == "serve"):
            continue
        turn = meet(points, valid, low, high, "shot", turned)
        found.append(turn or _unfitted(points, a.last, b.first, "shot"))

    clean = np.where(valid[:, None], points, 0).astype(np.float32)
    events = detect_ball_events(clean, valid, FPS, thresholds=RULES)

    def fitted(kind: Kind, fits: Callable[[Array, Array], bool]) -> list[Contact]:
        frames = [e.frame for e in events if e.kind == kind]
        tried = [meet(points, valid, f - 2, f + 2, kind, fits) for f in frames]
        return [c for c in tried if c is not None]

    nets = fitted("net", _stopped)
    nets += [_unfitted(points, a, b, "net") for a, b in under_net(points, valid)]
    for net in sorted(nets, key=lambda c: c.low):
        others = [c for c in found if c.kind == "net"]
        if _apart(others, net, SAME_NET_FRAMES):
            # The ball may also turn round here: one contact, and not a racket.
            shots = [c for c in found if c.kind == "shot"]
            found = [c for c in found if c not in shots or _apart([c], net, 0)]
            found.append(net)
    for bounce in fitted("bounce", _rebound):
        shots = [c for c in found if c.kind == "shot"]
        if _apart(shots, bounce, 0) or bounce.position[2] < BOUNCE_M:
            found.append(bounce)
    for shot in fitted("shot", _blocked):
        if abs(shot.position[1]) > 1 and _apart(found, shot, SHARP_FRAMES):
            found.append(shot)
    return sorted(found, key=lambda c: (c.frame, c.kind))
