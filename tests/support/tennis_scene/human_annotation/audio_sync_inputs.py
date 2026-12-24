"""One rally sequence as different cameras record it."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

SAMPLE_RATE = 8000
# Irregular like real play, so only one alignment matches all of them.
HITS_SEC = (3.1, 4.3, 5.8, 6.9, 11.4, 12.8, 13.9, 21.2, 22.7, 23.6, 31.5, 32.4)


def record_hits(
    rng: np.random.Generator,
    *,
    start_sec: float,
    hits_sec: Sequence[float] = HITS_SEC,
    duration_sec: float = 36.0,
    gain: float = 1.0,
    wind: float = 0.0,
    knocks: int = 0,
) -> np.ndarray:
    """Sound of a camera started at shared time ``start_sec``.

    Every hit is a short 2 kHz burst. Only this recording has its ``wind``, a
    slow rumble that may be far louder than the hits, and its ``knocks``,
    sounds right beside the camera and six times as loud as a hit.
    """
    size = round(duration_sec * SAMPLE_RATE)
    time = np.arange(size) / SAMPLE_RATE
    samples = rng.normal(0.0, 0.002, size)
    burst_time = np.arange(round(0.03 * SAMPLE_RATE)) / SAMPLE_RATE
    burst = 0.2 * np.sin(2 * np.pi * 2000.0 * burst_time) * np.exp(-burst_time / 0.006)
    beside = start_sec + rng.uniform(0, duration_sec, knocks)
    for moment, loudness in [(h, 1.0) for h in hits_sec] + [(k, 6.0) for k in beside]:
        first = round((moment - start_sec) * SAMPLE_RATE)
        if 0 <= first <= size - burst.size:
            samples[first : first + burst.size] += loudness * burst
    gusts = np.interp(time, np.linspace(0, duration_sec, 13), rng.uniform(0, 1, 13))
    samples += wind * gusts * np.sin(2 * np.pi * 70.0 * time + rng.uniform(0, 6))
    recorded: np.ndarray = (gain * samples).astype(np.float32)
    return recorded
