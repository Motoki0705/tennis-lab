"""Tests for src/utils/video/writer.py (and read_video_rgb round-trip)."""

from pathlib import Path

import numpy as np
import pytest

from src.utils.video.reader import read_video_rgb
from src.utils.video.writer import VideoWriter, save_video_rgb


class TestVideoWriter:
    def test_odd_dimensions_rejected(self, tmp_path: Path) -> None:
        writer = VideoWriter(tmp_path / "odd.mp4", fps=5.0)
        frame: np.ndarray = np.zeros((31, 48, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="even frame dimensions"):
            writer.write_frame(frame)

    def test_invalid_frames_rejected(self, tmp_path: Path) -> None:
        writer = VideoWriter(tmp_path / "bad.mp4", fps=5.0)
        with pytest.raises(ValueError, match="shape"):
            writer.write_frame(np.zeros((32, 48), dtype=np.uint8))
        with pytest.raises(ValueError, match="uint8"):
            writer.write_frame(np.zeros((32, 48, 3), dtype=np.float32))

    def test_save_video_rgb_validates_shape(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="N, H, W, 3"):
            save_video_rgb(np.zeros((32, 48, 3), dtype=np.uint8), tmp_path / "v.mp4")


class TestReadVideoRgb:
    def test_invalid_scale(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="scale must be positive"):
            read_video_rgb(tmp_path / "none.mp4", scale=0.0)

    def test_missing_video_raises(self, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError):
            read_video_rgb(tmp_path / "missing.mp4")
