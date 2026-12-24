from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from src.utils.video.audio import read_audio_mono
from src.utils.video.writer import save_video_rgb


class TestReadAudioMono:
    def test_round_trip_sine(
        self, tmp_path: Path, wav_writer: Callable[..., None]
    ) -> None:
        sample_rate = 8000
        t = np.arange(sample_rate * 2) / sample_rate
        sine = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        wav = tmp_path / "sine.wav"
        wav_writer(wav, sine, sample_rate)

        decoded = read_audio_mono(wav, sample_rate=sample_rate)
        assert decoded.dtype == np.float32
        assert abs(decoded.size - sine.size) < sample_rate * 0.01
        overlap = min(decoded.size, sine.size)
        rms_error = float(np.sqrt(np.mean((decoded[:overlap] - sine[:overlap]) ** 2)))
        assert rms_error < 0.01

    def test_max_seconds_caps_length(
        self, tmp_path: Path, wav_writer: Callable[..., None]
    ) -> None:
        sample_rate = 8000
        wav = tmp_path / "long.wav"
        wav_writer(wav, np.ones(sample_rate * 3, dtype=np.float32) * 0.1, sample_rate)
        decoded = read_audio_mono(wav, sample_rate=sample_rate, max_seconds=1.0)
        assert decoded.size == sample_rate

    def test_resampling_changes_rate(
        self, tmp_path: Path, wav_writer: Callable[..., None]
    ) -> None:
        wav = tmp_path / "rate.wav"
        wav_writer(wav, np.ones(16000, dtype=np.float32) * 0.1, 16000)
        decoded = read_audio_mono(wav, sample_rate=4000)
        assert abs(decoded.size - 4000) < 100

    def test_container_time_counts_the_silence_before_late_audio(
        self, tmp_path: Path
    ) -> None:
        # The audio track begins 0.5 s into the file; its burst is 0.2 s later.
        sample_rate, late = 8000, tmp_path / "late.mkv"
        samples: np.ndarray = np.zeros((1, sample_rate), dtype=np.int16)
        samples[0, 1600:1680] = 20000
        with av.open(str(late), mode="w") as container:
            stream = container.add_stream("pcm_s16le", rate=sample_rate, layout="mono")
            frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
            frame.sample_rate, frame.time_base = sample_rate, Fraction(1, sample_rate)
            frame.pts = sample_rate // 2
            for packet in [*stream.encode(frame), *stream.encode(None)]:
                container.mux(packet)
        placed = read_audio_mono(late, sample_rate=sample_rate, container_time=True)
        assert np.flatnonzero(np.abs(placed) > 0.1)[0] == pytest.approx(5600, abs=8)
        assert not placed[:4000].any()
        assert placed.size == pytest.approx(12000, abs=8)
        plain = read_audio_mono(late, sample_rate=sample_rate)
        assert np.flatnonzero(np.abs(plain) > 0.1)[0] == pytest.approx(1600, abs=8)
        capped = read_audio_mono(
            late, sample_rate=sample_rate, container_time=True, max_seconds=0.75
        )
        assert capped.size == 6000

    def test_progress_is_reported_and_can_stop_the_reading(
        self, tmp_path: Path, wav_writer: Callable[..., None]
    ) -> None:
        wav = tmp_path / "long.wav"
        wav_writer(wav, np.full(8000 * 5, 0.1, dtype=np.float32), 8000)
        reported: list[float] = []
        read_audio_mono(wav, sample_rate=8000, on_progress=reported.append)
        assert reported == sorted(set(reported))
        assert 1 <= len(reported) <= 5 and reported[-1] > 3.9

        def stop(seconds: float) -> None:
            raise InterruptedError(seconds)

        with pytest.raises(InterruptedError):
            read_audio_mono(wav, sample_rate=8000, on_progress=stop)

    def test_no_audio_stream_raises(self, tmp_path: Path) -> None:
        video = tmp_path / "silent.mp4"
        save_video_rgb(np.zeros((4, 32, 48, 3), dtype=np.uint8), video, fps=10.0)
        with pytest.raises(ValueError, match="No audio stream"):
            read_audio_mono(video)
