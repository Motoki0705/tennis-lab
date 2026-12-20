"""Tests for src/tennis_scene/human_annotation/audio_sync.py."""

from pathlib import Path

import numpy as np
import pytest

from src.tennis_scene.human_annotation.audio_sync import (
    estimate_audio_offsets,
    estimate_lag_seconds,
)
from tests.support.tennis_scene.human_annotation.audio_sync_inputs import (
    make_impulse_train,
)


class TestEstimateLagSeconds:
    def test_positive_lag(self, rng: np.random.Generator) -> None:
        rate = 100.0
        reference = make_impulse_train(1000, [100, 380, 730], rng)
        delay = 57  # samples -> events appear later in `signal`
        signal = np.concatenate(
            [np.zeros(delay, dtype=np.float32), reference]
        )[:1000]
        lag, confidence = estimate_lag_seconds(signal, reference, rate=rate)
        assert lag == pytest.approx(delay / rate, abs=1.0 / rate)
        assert confidence > 0.5

    def test_negative_lag(self, rng: np.random.Generator) -> None:
        rate = 100.0
        reference = make_impulse_train(1000, [200, 500, 800], rng)
        advance = 40
        signal = np.concatenate(
            [reference[advance:], np.zeros(advance, dtype=np.float32)]
        )
        lag, _ = estimate_lag_seconds(signal, reference, rate=rate)
        assert lag == pytest.approx(-advance / rate, abs=1.0 / rate)

    def test_different_lengths(self, rng: np.random.Generator) -> None:
        rate = 100.0
        reference = make_impulse_train(1200, [150, 600, 900], rng)
        signal = np.concatenate(
            [np.zeros(30, dtype=np.float32), reference[:700]]
        )
        lag, _ = estimate_lag_seconds(signal, reference, rate=rate)
        assert lag == pytest.approx(0.3, abs=1.0 / rate)

    def test_constant_signal_raises(self) -> None:
        with pytest.raises(ValueError, match="constant"):
            estimate_lag_seconds(
                np.ones(100, dtype=np.float32),
                np.ones(100, dtype=np.float32),
                rate=100.0,
            )

    def test_invalid_rate_raises(self) -> None:
        with pytest.raises(ValueError, match="rate"):
            estimate_lag_seconds(
                np.zeros(10, dtype=np.float32),
                np.zeros(10, dtype=np.float32),
                rate=0.0,
            )


class TestEstimateAudioOffsets:
    def test_invalid_reference_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="reference_index"):
            estimate_audio_offsets([tmp_path / "a.wav"], reference_index=1)

    def test_empty_paths_raise(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            estimate_audio_offsets([])
