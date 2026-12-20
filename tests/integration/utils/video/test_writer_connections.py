from pathlib import Path

import numpy as np
import pytest

from src.utils.video.reader import probe_video_info
from src.utils.video.writer import VideoWriter
from tests.support.utils.video.writer_fixtures import make_frames


class TestVideoWriter:
    def test_context_manager_and_streaming(self, tmp_path: Path) -> None:
        out = tmp_path / "stream.mp4"
        frames = make_frames(n=4)
        with VideoWriter(out, fps=5.0) as writer:
            for frame in frames:
                writer.write_frame(frame)
        assert probe_video_info(out).frame_count == 4

    def test_close_idempotent(self, tmp_path: Path) -> None:
        writer = VideoWriter(tmp_path / "x.mp4", fps=5.0)
        writer.write_frame(make_frames(n=1)[0])
        writer.close()
        writer.close()
        with pytest.raises(RuntimeError, match="already closed"):
            writer.write_frame(make_frames(n=1)[0])


    def test_inconsistent_size_rejected(self, tmp_path: Path) -> None:
        with VideoWriter(tmp_path / "sz.mp4", fps=5.0) as writer:
            writer.write_frame(np.zeros((32, 48, 3), dtype=np.uint8))
            with pytest.raises(ValueError, match="frame size changed"):
                writer.write_frame(np.zeros((32, 64, 3), dtype=np.uint8))
