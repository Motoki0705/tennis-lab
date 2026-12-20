"""Tests for src/utils/video/reader.py (RandomAccessVideoReader)."""

from pathlib import Path

import pytest

from src.utils.video.reader import (
    OpenCVVideoFrameReader,
    RandomAccessVideoReader,
    VideoReadError,
    probe_video_decoder,
    probe_video_info,
    read_video_frame,
    read_video_rgb,
)


class TestRandomAccessVideoReader:
    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with (
            RandomAccessVideoReader(tmp_path / "missing.mp4") as reader,
            pytest.raises(VideoReadError, match="Failed to open"),
        ):
            reader.read(0)

    def test_invalid_threshold_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="seek_grab_threshold"):
            RandomAccessVideoReader(tmp_path / "x.mp4", seek_grab_threshold=-1)

@pytest.mark.parametrize("read", [probe_video_info, probe_video_decoder, lambda path: read_video_frame(path, 0),
    lambda path: next(iter(OpenCVVideoFrameReader(path))), read_video_rgb], ids=["probe", "decoder", "frame", "stream", "rgb"])
def test_unreadable_media_has_a_distinct_error_type(tmp_path: Path, read) -> None:
    with pytest.raises(VideoReadError, match="Failed to open"):
        read(tmp_path / "missing.mp4")
