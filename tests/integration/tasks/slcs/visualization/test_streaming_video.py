from pathlib import Path

import pytest

from src.tasks.slcs.visualization import _video
from src.utils.video.reader import probe_video_info
from src.utils.video.writer import VideoWriter
from tests.support.tasks.slcs.visualization.streaming_video_fixtures import _frames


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
