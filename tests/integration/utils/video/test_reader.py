from pathlib import Path

import numpy as np
import pytest

from src.utils.video.reader import (
    RandomAccessVideoReader,
    VideoReadError,
    read_video_timestamps,
)
from src.utils.video.writer import save_video_rgb


def make_indexed_video(path: Path, n: int = 24) -> None:
    """Write a video whose frame i is solid red intensity ``i * 10``."""
    frames: np.ndarray = np.zeros((n, 32, 48, 3), dtype=np.uint8)
    for i in range(n):
        frames[i, :, :, 0] = i * 10
    save_video_rgb(frames, path, fps=10.0, crf=10)


def decode_index(frame_bgr: np.ndarray) -> int:
    """Recover the frame index from a frame written by make_indexed_video."""
    return int(round(float(frame_bgr[:, :, 2].mean()) / 10))


def test_read_video_timestamps_preserves_variable_frame_durations(tmp_path: Path) -> None:
    from fractions import Fraction

    import av

    path = tmp_path / "vfr.mp4"
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 24, 16, "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for pts in (0, 20, 90, 130):
            frame = av.VideoFrame.from_ndarray(np.zeros((16, 24, 3), np.uint8), format="rgb24")
            frame.pts, frame.time_base = pts, stream.time_base
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    timestamps = read_video_timestamps(path, num_frames=3, size_wh=(24, 16))
    np.testing.assert_allclose(timestamps, [0., .020, .090], atol=1e-9, rtol=0)
    with pytest.raises(VideoReadError, match="did not cover"):
        read_video_timestamps(path, num_frames=5, size_wh=(24, 16))


class TestRandomAccessVideoReader:
    def test_sequential_reads(self, tmp_path: Path) -> None:
        video = tmp_path / "seq.mp4"
        make_indexed_video(video)
        with RandomAccessVideoReader(video) as reader:
            for i in range(5):
                assert decode_index(reader.read(i)) == i

    def test_scattered_reads(self, tmp_path: Path) -> None:
        video = tmp_path / "scatter.mp4"
        make_indexed_video(video)
        with RandomAccessVideoReader(video, seek_grab_threshold=4) as reader:
            # forward grab, backward seek, long forward seek, repeat frame
            for index in [0, 3, 1, 20, 20, 7]:
                assert decode_index(reader.read(index)) == index

    def test_read_same_frame_twice(self, tmp_path: Path) -> None:
        video = tmp_path / "same.mp4"
        make_indexed_video(video)
        with RandomAccessVideoReader(video) as reader:
            assert decode_index(reader.read(5)) == 5
            assert decode_index(reader.read(5)) == 5

    def test_negative_index_raises(self, tmp_path: Path) -> None:
        video = tmp_path / "neg.mp4"
        make_indexed_video(video)
        with (
            RandomAccessVideoReader(video) as reader,
            pytest.raises(ValueError, match="non-negative"),
        ):
            reader.read(-1)

    def test_out_of_range_read_raises(self, tmp_path: Path) -> None:
        video = tmp_path / "oob.mp4"
        make_indexed_video(video, n=6)
        with (
            RandomAccessVideoReader(video) as reader,
            pytest.raises(VideoReadError, match="Failed to read frame"),
        ):
            reader.read(1000)


    def test_close_idempotent(self, tmp_path: Path) -> None:
        video = tmp_path / "close.mp4"
        make_indexed_video(video, n=4)
        reader = RandomAccessVideoReader(video)
        reader.read(0)
        reader.close()
        reader.close()
