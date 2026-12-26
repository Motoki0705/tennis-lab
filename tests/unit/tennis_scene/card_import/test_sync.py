"""Offsets come from satellite time, and only agreement with the sound makes them sure."""

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.card_import.sync import CameraClock, decide_sync, fit_clock
from src.tennis_scene.human_annotation.audio_sync import SoundTrack
from src.utils.video.gopro import GpsTimes

RATE = 100.0
STARTS = (0.0, -3.0, 5.0)  # When each camera started, on a shared clock.


def sound(start, seed=0, seconds=120):
    """Hits at the same shared times, heard by a camera that started at ``start``."""
    hits = np.random.default_rng(seed).uniform(8, seconds - 8, 40)
    rise: NDArray[np.float32] = np.zeros(int(seconds * RATE), dtype=np.float32)
    rise[np.round((hits - start) * RATE).astype(int)] = 20.0
    return SoundTrack(RATE, rise)


def clock(start, drift=0.0):
    return CameraClock(1_797_902_000.0 + start, drift)


def test_offsets_and_drift_have_the_documented_sign():
    decision = decide_sync(
        [sound(start) for start in STARTS],
        [clock(0.0), clock(-3.0, 20e-6), clock(5.0)],
        [120.0] * 3,
    )
    # A camera that started earlier is further into its video at the same moment.
    assert decision.offsets_sec == pytest.approx((5.0, 8.0, 0.0), abs=2e-3)
    assert decision.drift_ppm == pytest.approx((0.0, -20.0, 0.0))
    assert (decision.method, decision.ok) == ("gps+audio", True)


def test_sound_alone_is_enough_without_satellite_time():
    decision = decide_sync(
        [sound(s) for s in STARTS], [clock(0.0), None, clock(5.0)], [120.0] * 3
    )
    assert (decision.method, decision.ok, decision.drift_ppm) == ("audio", True, None)
    assert decision.offsets_sec == pytest.approx((5.0, 8.0, 0.0), abs=0.02)


@pytest.mark.parametrize("missing", [False, True])
def test_satellite_time_is_used_when_the_sound_is_useless(missing):
    other = None if missing else sound(0.0, seed=9)
    decision = decide_sync([sound(0.0), other], [clock(0.0), clock(-3.0)], [120.0] * 2)
    assert (decision.method, decision.ok) == ("gps", True)
    assert decision.offsets_sec == pytest.approx((0.0, 3.0))


def test_disagreement_and_missing_evidence_are_not_trusted():
    tracks = [sound(0.0), sound(-3.0)]
    apart = decide_sync(tracks, [clock(0.0), clock(-3.4)], [120.0] * 2)
    assert not apart.ok and "400ms" in apart.note
    nothing = decide_sync([sound(0.0), None], [None, None], [120.0] * 2)
    assert not nothing.ok and nothing.offsets_sec == (0.0, 0.0)


def test_clock_line_ignores_wrong_seconds():
    local = np.arange(0, 1500, 1.001)
    utc = 1_797_902_000.0 + local * (1 + 30e-6)
    utc[::50] += 1.0
    fitted = fit_clock(GpsTimes(local, utc))
    assert fitted is not None
    assert fitted.drift == pytest.approx(30e-6, abs=1e-8)
    assert fitted.utc(100.0) == pytest.approx(1_797_902_100.003, abs=1e-4)
    assert fitted.local(fitted.utc(700.0)) == pytest.approx(700.0, abs=1e-6)


def test_clock_needs_enough_points_and_time():
    local = np.arange(19.0)
    assert fit_clock(GpsTimes(local, local)) is None
    short = np.arange(100.0)  # Too short to tell how fast the clock runs.
    fitted = fit_clock(GpsTimes(short, 1e9 + short * 1.01))
    assert fitted is not None and fitted.drift == 0.0
