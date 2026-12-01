"""Find candidate rally windows on reconstructed detector-ball observations."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.utils.schema.court import HALF_DOUBLES_WIDTH, HALF_LENGTH


@dataclass(frozen=True)
class BallTrack:
    times: NDArray[np.float64]
    positions: NDArray[np.float32]
    valid: NDArray[np.bool_]
    fps: float
    chunk_starts: tuple[int, ...] = (0,)

    def __post_init__(self) -> None:
        n = len(self.times)
        if (
            not n
            or self.times.shape != (n,)
            or self.positions.shape != (n, 3)
            or self.valid.shape != (n,)
            or self.valid.dtype != np.bool_
            or not np.isfinite(self.times).all()
            or np.any(np.diff(self.times) <= 0)
            or not np.isfinite(self.positions[self.valid]).all()
            or not math.isfinite(self.fps)
            or self.fps <= 0
        ):
            raise ValueError("Invalid detector-ball timeline, 3D positions or validity")
        if (
            not self.chunk_starts
            or self.chunk_starts[0] != 0
            or any(not 0 <= i < n for i in self.chunk_starts)
            or tuple(sorted(set(self.chunk_starts))) != self.chunk_starts
        ):
            raise ValueError("Chunk starts must identify distinct ordered frames")


@dataclass(frozen=True)
class WindowConfig:
    flight_speed_mps: float = 5.0
    flight_min_frames: int = 6
    flight_bridge_frames: int = 3
    merge_gap_s: float = 3.0
    lead_s: float = 1.0
    tail_s: float = 1.0
    max_window_s: float = 68.0
    anchor_speed_mps: float = 0.0
    edge_support_s: float = 0.0

    def __post_init__(self) -> None:
        for value in (
            self.flight_speed_mps,
            self.merge_gap_s,
            self.lead_s,
            self.tail_s,
            self.max_window_s,
            self.anchor_speed_mps,
            self.edge_support_s,
        ):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(
                    "Window speeds and times must be finite and nonnegative"
                )
        if (
            self.flight_speed_mps == 0
            or not 0 < self.max_window_s <= 68
            or type(self.flight_min_frames) is not int
            or self.flight_min_frames < 2
            or type(self.flight_bridge_frames) is not int
            or self.flight_bridge_frames < 0
            or 0 < self.anchor_speed_mps < self.flight_speed_mps
        ):
            raise ValueError("Invalid flight support or window length")


@dataclass(frozen=True)
class Flight:
    start_sec: float
    end_sec: float
    anchored: bool


@dataclass(frozen=True)
class Window:
    start_sec: float
    end_sec: float


def speeds(track: BallTrack) -> NDArray[np.float64]:
    """Average the available adjacent velocities without differencing across gaps."""
    dt = np.diff(track.times)
    adjacent = track.valid[:-1] & track.valid[1:] & (dt <= 1.5 / track.fps)
    adjacent[np.asarray(track.chunk_starts[1:], dtype=np.intp) - 1] = False
    step = np.linalg.norm(np.diff(track.positions.astype(np.float64), axis=0), axis=1)
    step = np.where(adjacent, step / dt, 0.0)
    counts = np.r_[0, adjacent] + np.r_[adjacent, 0]
    speed = np.full(len(track.times), np.nan)
    np.divide(np.r_[0.0, step] + np.r_[step, 0.0], counts, where=counts > 0, out=speed)
    return speed


def flight_spans(track: BallTrack, config: WindowConfig) -> list[Flight]:
    """Detect sustained motion and mark fast, near-court flight as rally support."""
    speed = speeds(track)
    near_court = (
        (np.abs(track.positions[:, 0]) <= HALF_DOUBLES_WIDTH + 2.0)
        & (np.abs(track.positions[:, 1]) <= HALF_LENGTH + 3.0)
        & (track.positions[:, 2] >= 0.25)
    )
    flying = np.flatnonzero(speed >= config.flight_speed_mps)
    if not len(flying):
        return []
    gaps = (
        (np.diff(flying) > config.flight_bridge_frames + 1)
        | (
            np.diff(track.times[flying])
            > (config.flight_bridge_frames + 1.5) / track.fps
        )
    ).nonzero()[0] + 1
    strong = speed >= config.anchor_speed_mps
    return [
        Flight(
            float(track.times[run[0]]),
            float(track.times[run[-1]]) + 1 / track.fps,
            config.anchor_speed_mps == 0
            or int(np.count_nonzero((near_court & strong)[run])) >= 3,
        )
        for run in np.split(flying, gaps)
        if len(run) >= config.flight_min_frames
    ]


def _bounded(
    start: float, end: float, flights: list[Flight], limit: float
) -> list[Window]:
    if end - start <= limit + 1e-9:
        return [Window(start, end)]
    gaps = [
        (
            following.start_sec - previous.end_sec,
            (previous.end_sec + following.start_sec) / 2,
        )
        for previous, following in zip(flights, flights[1:], strict=False)
    ]
    gaps = [(gap, time) for gap, time in gaps if start < time < end and gap > 0]
    if not gaps:
        count = math.ceil((end - start) / limit)
        cuts = np.linspace(start, end, count + 1).tolist()
        return [
            Window(left, right) for left, right in zip(cuts, cuts[1:], strict=False)
        ]
    _, cut = max(gaps)
    before = [flight for flight in flights if flight.end_sec <= cut]
    after = [flight for flight in flights if flight.start_sec >= cut]
    return _bounded(start, cut, before, limit) + _bounded(cut, end, after, limit)


def cut_windows(
    flights: list[Flight], start: float, end: float, config: WindowConfig
) -> list[Window]:
    """Join nearby evidence, then trim outside play anchors and pad the edges."""
    if not math.isfinite(start) or not math.isfinite(end) or start >= end:
        raise ValueError("Windows require a finite nonempty source range")
    groups: list[list[Flight]] = []
    for flight in flights:
        if groups and flight.start_sec - groups[-1][-1].end_sec <= config.merge_gap_s:
            groups[-1].append(flight)
        else:
            groups.append([flight])

    supported: list[list[Flight]] = []
    for group in groups:
        anchors = [flight for flight in group if flight.anchored]
        if anchors:
            first = anchors[0].start_sec - config.edge_support_s
            last = anchors[-1].end_sec + config.edge_support_s
            supported.append(
                [f for f in group if f.end_sec >= first and f.start_sec <= last]
            )

    result: list[Window] = []
    for index, group in enumerate(supported):
        left = max(start, group[0].start_sec - config.lead_s)
        right = min(end, group[-1].end_sec + config.tail_s)
        if index:
            previous = supported[index - 1][-1].end_sec
            if group[0].start_sec - config.lead_s < previous + config.tail_s:
                left = max(left, (previous + group[0].start_sec) / 2)
        if index + 1 < len(supported):
            following = supported[index + 1][0].start_sec
            if group[-1].end_sec + config.tail_s > following - config.lead_s:
                right = min(right, (group[-1].end_sec + following) / 2)
        if left < right:
            result.extend(_bounded(left, right, group, config.max_window_s))
    return result
