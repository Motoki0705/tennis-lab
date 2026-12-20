"""Reveal plates preserve full-resolution source frames and JPEG numbering."""

from pathlib import Path

import numpy as np
import pytest

from src.tennis_scene.visualization.blender.export.bundle import _write_plate
from src.utils.video.encoding import encode_jpeg
from src.utils.video.reader import OpenCVVideoFrameReader
from src.utils.video.writer import save_video_rgb


@pytest.fixture
def video(tmp_path: Path) -> Path:
    rgb: np.ndarray = np.zeros((6, 48, 64, 3), dtype=np.uint8)
    rgb[..., 1] = np.arange(6, dtype=np.uint8)[:, None, None] * 30
    path = tmp_path / "source.mp4"
    save_video_rgb(rgb, path, fps=30.0)
    return path


def test_full_plate_matches_original_sequential_jpeg_bytes(
    video: Path, tmp_path: Path
) -> None:
    output = tmp_path / "plate"
    _write_plate(video, output, frame_count=6, quality=95)

    expected = {
        f"{packet.index:05d}.jpg": encode_jpeg(packet.frame, quality=95)
        for packet in OpenCVVideoFrameReader(video)
    }
    assert {path.name: path.read_bytes() for path in output.iterdir()} == expected


@pytest.mark.parametrize("frame_count", [0, 5, 7])
def test_plate_rejects_nonmatching_frame_count_before_writing(
    video: Path, tmp_path: Path, frame_count: int
) -> None:
    output = tmp_path / "plate"
    with pytest.raises(ValueError, match="Plate frame count"):
        _write_plate(video, output, frame_count=frame_count, quality=95)
    assert not output.exists()


def test_plate_rejects_existing_directory(video: Path, tmp_path: Path) -> None:
    output = tmp_path / "plate"
    output.mkdir()
    sentinel = output / "00002.jpg"
    sentinel.write_bytes(b"existing plate")
    with pytest.raises(FileExistsError):
        _write_plate(video, output, frame_count=6, quality=95)
    assert sentinel.read_bytes() == b"existing plate"
