"""Camera offsets from the sound that every camera recorded.

All cameras hear the same hits, but each recording also has its own wind,
voices and automatic gain. A :class:`SoundTrack` therefore keeps only how far
the band of ball impacts rises above the recent level of that recording. Two
such tracks match sharply at the true lag over a whole match, so no initial
estimate is needed. Lags become the project convention
``local = global + offset_sec`` relative to a reference camera.

Sound takes up to about 70 ms to cross a court, so a proposal can be a few
frames off. The final check on the picture stays with the annotator.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt

from src.utils.video.audio import audio_envelope

IMPACT_BAND_HZ = (1000.0, 3800.0)
RECENT_LEVEL_SEC = 10.0
# Alignments this close to the best one describe the same match.
SAME_LAG_SEC = 1.0
# How many times better the best alignment is than any other one. Measured on
# three four-camera matches: 5.6 and more for the same match, 1.4 at most for
# recordings of different matches.
CLEAR_DISTINCTNESS = 3.0
WEAK_DISTINCTNESS = 1.6

MatchQuality = Literal["reference", "clear", "weak", "none", "silent"]


@dataclass(frozen=True, slots=True)
class SoundTrack:
    """Rise of the impact band above its recent level, ``rate`` times a second."""

    rate: float
    rise_db: NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class LagEstimate:
    """``signal(t) ~ reference(t - seconds)`` and how much it stands out."""

    seconds: float
    distinctness: float


@dataclass(frozen=True, slots=True)
class AudioSyncProposal:
    """A complete set of offsets; unmatched cameras keep their current one."""

    offsets_sec: list[float]
    qualities: list[MatchQuality]
    reference_index: int


def build_sound_track(
    samples: NDArray[np.float32], *, sample_rate: int, envelope_rate: float
) -> SoundTrack:
    """Reduce one recording to the moments that stand out from its background."""
    if sample_rate <= 2 * IMPACT_BAND_HZ[1]:
        raise ValueError(
            f"sample_rate must exceed {2 * IMPACT_BAND_HZ[1]:.0f} Hz, got {sample_rate}"
        )
    band = butter(4, IMPACT_BAND_HZ, "bandpass", fs=sample_rate, output="sos")
    envelope = audio_envelope(
        sosfiltfilt(band, samples).astype(np.float32),
        sample_rate=sample_rate,
        envelope_rate=envelope_rate,
    )
    level_db = 20.0 * np.log10(envelope + 1e-5)
    window = 2 * round(RECENT_LEVEL_SEC * envelope_rate / 2) + 1
    recent = median_filter(level_db, size=window, mode="nearest")
    rise_db = np.asarray(level_db - recent, dtype=np.float32)
    if not np.any(rise_db):
        raise ValueError("the recording contains no audible change")
    return SoundTrack(envelope_rate, rise_db)


def estimate_lag(signal: SoundTrack, reference: SoundTrack) -> LagEstimate:
    """Find how much later the same sounds occur in ``signal``."""
    if signal.rate != reference.rate:
        raise ValueError("sound tracks must share one rate")
    rate = signal.rate
    a = signal.rise_db.astype(np.float64) - float(np.mean(signal.rise_db))
    b = reference.rise_db.astype(np.float64) - float(np.mean(reference.rise_db))
    if a.size < 3 or b.size < 3:
        raise ValueError("sound tracks must contain at least 3 samples")

    full_length = a.size + b.size - 1
    nfft = 1 << (full_length - 1).bit_length()
    spectrum = np.fft.rfft(a, nfft) * np.conj(np.fft.rfft(b, nfft))
    circular = np.fft.irfft(spectrum, nfft)
    # Rearrange the circular correlation into lags -(len(b)-1) .. len(a)-1.
    correlation = np.concatenate([circular[nfft - (b.size - 1) :], circular[: a.size]])
    peak = int(np.argmax(correlation))
    position = float(peak)
    if 0 < peak < correlation.size - 1:
        before, best, after = correlation[peak - 1 : peak + 2]
        curvature = before - 2 * best + after
        if curvature < 0:
            position += 0.5 * (before - after) / curvature
    margin = round(SAME_LAG_SEC * rate)
    others = np.concatenate(
        [correlation[: max(0, peak - margin)], correlation[peak + margin + 1 :]]
    )
    runner_up = float(np.max(others)) if others.size else float(correlation[peak])
    distinctness = (
        float(correlation[peak]) / runner_up if runner_up > 0 else float("inf")
    )
    return LagEstimate((position - (b.size - 1)) / rate, distinctness)


def propose_offsets(
    tracks: Sequence[SoundTrack | None],
    current_offsets_sec: Sequence[float],
    *,
    reference_index: int,
    rebase: bool,
) -> AudioSyncProposal:
    """Align every camera with the reference camera by sound.

    Args:
        tracks: One track per camera, ``None`` for a recording without sound.
        current_offsets_sec: Offsets kept by the reference camera and by every
            camera whose sound cannot be matched.
        rebase: Move the shared clock so that time zero is the moment the last
            camera starts. Only valid while nothing refers to the old clock.
    """
    if len(tracks) != len(current_offsets_sec):
        raise ValueError("tracks and offsets must describe the same cameras")
    if not 0 <= reference_index < len(tracks):
        raise ValueError(
            f"reference_index {reference_index} out of range [0, {len(tracks)})"
        )
    reference = tracks[reference_index]
    if reference is None:
        raise ValueError(
            "基準カメラの録画に音声がありません。音声のあるカメラを基準にしてください。"
        )
    offsets = [float(offset) for offset in current_offsets_sec]
    qualities: list[MatchQuality] = []
    for index, track in enumerate(tracks):
        if index == reference_index:
            qualities.append("reference")
        elif track is None:
            qualities.append("silent")
        else:
            lag = estimate_lag(track, reference)
            if lag.distinctness < WEAK_DISTINCTNESS:
                qualities.append("none")
                continue
            # A sound at local t in the reference is at t + lag in this camera.
            offsets[index] = offsets[reference_index] + lag.seconds
            qualities.append(
                "clear" if lag.distinctness >= CLEAR_DISTINCTNESS else "weak"
            )
    if rebase:
        earliest = min(offsets)
        offsets = [offset - earliest for offset in offsets]
    return AudioSyncProposal(offsets, qualities, reference_index)


__all__ = [
    "AudioSyncProposal",
    "LagEstimate",
    "MatchQuality",
    "SoundTrack",
    "build_sound_track",
    "estimate_lag",
    "propose_offsets",
]
