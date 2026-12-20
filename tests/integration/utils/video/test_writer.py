from pathlib import Path

import numpy as np
import pytest

from src.utils.video.reader import probe_video_info, read_video_rgb
from src.utils.video.writer import save_video_rgb
from tests.support.utils.video.writer_fixtures import make_frames


class TestVideoWriter:
    def test_write_and_read_back(self, tmp_path: Path) -> None:
        frames = make_frames()
        out = tmp_path / "out.mp4"
        save_video_rgb(frames, out, fps=10.0, crf=10)

        info = probe_video_info(out)
        assert (info.width, info.height) == (48, 32)
        assert info.frame_count == len(frames)
        assert info.fps == pytest.approx(10.0, abs=0.1)

        decoded = read_video_rgb(out)
        assert decoded.shape == frames.shape
        # Lossy codec: solid-color frames should still be close.
        assert np.abs(decoded.astype(int) - frames.astype(int)).mean() < 8


class TestReadVideoRgb:
    def test_scale_and_max_frames(self, tmp_path: Path) -> None:
        frames = make_frames(n=6, height=32, width=48)
        out = tmp_path / "scaled.mp4"
        save_video_rgb(frames, out, fps=10.0)

        decoded = read_video_rgb(out, max_frames=3, scale=0.5)
        assert decoded.shape == (3, 16, 24, 3)
