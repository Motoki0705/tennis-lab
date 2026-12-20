from pathlib import Path

import numpy as np
import pytest

from src.tasks.slcs.visualization import _video
from src.utils.video.reader import probe_video_info, read_video_rgb
from src.utils.video.writer import VideoWriter, save_video_rgb
from tests.support.tasks.slcs.visualization.streaming_video_fixtures import (
    _clip,
    _frames,
    _overlay,
)


def test_real_overlay_preserves_count_size_fps_rgb_and_missing_homographies(
    tmp_path: Path,
) -> None:
    source, output = tmp_path / "source.mp4", tmp_path / "overlay.mp4"
    frames = _frames(4)
    save_video_rgb(frames, source, fps=12)
    # An extra decoded source frame remains ignored as before.
    assert _overlay(_clip(source, 3), output) == (output, 3)
    info = probe_video_info(output)
    assert (info.frame_count, info.width, info.height, info.fps) == (3, 96, 64, 12)
    decoded = read_video_rgb(output)
    # Top of the image excludes the explicit homography warning at the bottom.
    assert np.abs(decoded[:, :20].astype(int) - frames[:3, :20].astype(int)).mean() < 8
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "overlay.mp4",
        "source.mp4",
    ]


def test_atomic_writer_preserves_crf_and_publishes_after_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "out.mp4"
    output.write_bytes(b"previous")
    original_close = VideoWriter.close

    def create(path: Path, *, fps: float, crf: int) -> VideoWriter:
        assert path.parent == output.parent and path.suffix == ".mp4" and path != output
        assert (fps, crf) == (12, 17)
        return VideoWriter(path, fps=fps, crf=crf)

    def close(self: VideoWriter) -> None:
        assert output.read_bytes() == b"previous"
        original_close(self)
        assert output.read_bytes() == b"previous"

    monkeypatch.setattr(_video, "VideoWriter", create)
    monkeypatch.setattr(VideoWriter, "close", close)
    with _video.atomic_video_writer(output, fps=12) as writer:
        writer.write_frame(_frames(1)[0])
    assert probe_video_info(output).frame_count == 1
    assert list(tmp_path.iterdir()) == [output]
