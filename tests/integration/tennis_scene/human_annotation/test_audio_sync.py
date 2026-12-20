from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from src.tennis_scene.human_annotation.audio_sync import (
    estimate_audio_offsets,
)
from tests.support.tennis_scene.human_annotation.audio_sync_inputs import (
    make_impulse_train,
)


class TestEstimateAudioOffsets:
    def test_offsets_from_wav_files(
        self,
        tmp_path: Path,
        rng: np.random.Generator,
        wav_writer: Callable[..., None],
    ) -> None:
        sample_rate = 8000
        duration = 4 * sample_rate
        base = make_impulse_train(
            duration, [sample_rate, 2 * sample_rate, 3 * sample_rate], rng
        ) * 0.5

        # cam1 recording started 0.5s earlier: its events occur 0.5s later
        # in local time -> expected offset_sec = +0.5 (local = global + offset).
        delay_samples = sample_rate // 2
        delayed = np.concatenate(
            [np.zeros(delay_samples, dtype=np.float32), base]
        )

        ref_path = tmp_path / "cam0.wav"
        delayed_path = tmp_path / "cam1.wav"
        wav_writer(ref_path, base, sample_rate)
        wav_writer(delayed_path, delayed, sample_rate)

        result = estimate_audio_offsets(
            [ref_path, delayed_path],
            reference_index=0,
            sample_rate=sample_rate,
            envelope_rate=100.0,
        )
        assert result.offsets_sec[0] == 0.0
        assert result.offsets_sec[1] == pytest.approx(0.5, abs=0.02)
        assert result.confidences[0] == 1.0
        assert result.confidences[1] > 0.5

    def test_reference_offset_is_added(
        self,
        tmp_path: Path,
        rng: np.random.Generator,
        wav_writer: Callable[..., None],
    ) -> None:
        sample_rate = 8000
        base = make_impulse_train(2 * sample_rate, [sample_rate], rng) * 0.5
        path = tmp_path / "cam.wav"
        wav_writer(path, base, sample_rate)
        result = estimate_audio_offsets(
            [path, path],
            reference_index=0,
            reference_offset_sec=1.25,
            sample_rate=sample_rate,
        )
        assert result.offsets_sec[0] == 1.25
        assert result.offsets_sec[1] == pytest.approx(1.25, abs=0.02)
