"""Time differences between the cameras, from satellite time and from sound."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.human_annotation.audio_sync import (
    CLEAR_DISTINCTNESS,
    SoundTrack,
    estimate_lag,
)
from src.utils.video.gopro import GpsTimes

_MIN_GPS_POINTS = 20
# A shorter recording does not show how fast the camera's clock runs.
_MIN_DRIFT_SPAN_SEC = 300.0
# Sound needs up to about 70 ms to cross the court.
_MAX_SOUND_LOOP_SEC = 0.100
_MAX_SOUND_GPS_SEC = 0.150


@dataclass(frozen=True)
class CameraClock:
    """``utc = utc0 + local * (1 + drift)`` for one recording."""

    utc0: float
    drift: float

    def utc(self, local: float) -> float:
        return self.utc0 + local * (1 + self.drift)

    def local(self, utc: float) -> float:
        return (utc - self.utc0) / (1 + self.drift)


@dataclass(frozen=True)
class SyncDecision:
    """``local = global + offset`` per camera; the last camera to start has 0."""

    offsets_sec: tuple[float, ...]
    drift_ppm: tuple[float, ...] | None  # Clock speed relative to the first camera.
    method: str
    ok: bool
    note: str


def _median(values: NDArray[np.float64]) -> float:
    return float(np.sort(values)[values.size // 2])


def fit_clock(times: GpsTimes) -> CameraClock | None:
    """Fit a line that ignores outliers, or None without enough good points."""
    x = times.local_sec
    if x.size < _MIN_GPS_POINTS:
        return None
    # Differences keep the precision that whole UTC seconds would cost.
    y = (times.utc_sec - times.utc_sec[0]) - (x - x[0])
    elapsed = x - x[0]
    intercept, slope = _median(y), 0.0
    kept = np.ones(x.size, dtype=bool)
    for _ in range(8):
        error = y - intercept - slope * elapsed
        middle = _median(error)
        spread = 1.4826 * _median(np.abs(error - middle))
        kept = np.abs(error - middle) < 3 * spread + 0.001
        centre_x, centre_y = float(elapsed[kept].mean()), float(y[kept].mean())
        slope = 0.0
        if elapsed[-1] > _MIN_DRIFT_SPAN_SEC:
            dx = elapsed[kept] - centre_x
            slope = float(dx @ (y[kept] - centre_y) / (dx @ dx))
        intercept = centre_y - slope * centre_x
    if kept.sum() < max(_MIN_GPS_POINTS, x.size / 2):
        return None
    return CameraClock(
        float(times.utc_sec[0]) + intercept - float(x[0]) * (1 + slope), slope
    )


def decide_sync(
    sounds: Sequence[SoundTrack | None],
    clocks: Sequence[CameraClock | None],
    durations_sec: Sequence[float],
) -> SyncDecision:
    """Prefer satellite time, and trust it only as far as the sound agrees."""
    count = len(sounds)
    if count < 2 or not count == len(clocks) == len(durations_sec):
        raise ValueError("two or more cameras with sound, clock and duration expected")
    heard = [sound for sound in sounds if sound is not None]
    if len(heard) == count:
        lags = {
            (a, b): estimate_lag(heard[b], heard[a])
            for a, b in combinations(range(count), 2)
        }
        weakest = min(lags[0, b].distinctness for b in range(1, count))
        audio = [0.0, *(lags[0, b].seconds for b in range(1, count))]
        loop = max(
            abs(lag.seconds - (audio[b] - audio[a])) for (a, b), lag in lags.items()
        )
        clear = weakest >= CLEAR_DISTINCTNESS
        audio_ok = clear and loop < _MAX_SOUND_LOOP_SEC
        note = f"音: 最も弱い組の鮮明さ{weakest:.1f}・組どうしのずれ{loop * 1000:.0f}ms"
    else:
        audio, clear, audio_ok = [0.0] * count, False, False
        note = "音: 使えない録画あり"

    offsets, method, ok = audio, "audio", audio_ok
    drift = None
    known = [clock for clock in clocks if clock is not None]
    if len(known) == count:
        begin = max(clock.utc(0.0) for clock in known)
        end = min(c.utc(d) for c, d in zip(known, durations_sec, strict=True))
        at = [clock.local((begin + end) / 2) for clock in known]
        gps = [local - at[0] for local in at]
        drift = tuple((known[0].drift - clock.drift) * 1e6 for clock in known)
        difference = max(abs(a - g) for a, g in zip(audio, gps, strict=True))
        if len(heard) == count:
            note += f"・衛星時刻との差{difference * 1000:.0f}ms"
        if not clear:
            offsets, method, ok = gps, "gps", True
        elif audio_ok and difference < _MAX_SOUND_GPS_SEC:
            offsets, method, ok = gps, "gps+audio", True
        else:
            ok = False
    else:
        note += "・衛星時刻なし"
    earliest = min(offsets)
    return SyncDecision(
        tuple(offset - earliest for offset in offsets), drift, method, ok, note
    )


__all__ = ["CameraClock", "SyncDecision", "decide_sync", "fit_clock"]
