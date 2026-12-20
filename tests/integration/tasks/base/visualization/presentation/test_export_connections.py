from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image
from PIL.GifImagePlugin import GifImageFile

from src.tasks.base.visualization.presentation.export import render_presentation
from tests.support.tasks.base.visualization.presentation.export_fixtures import (
    _arguments,
    _frame,
)


def test_gif_sampling_uses_video_timestamps_and_copies_reused_frames(
    tmp_path: Path,
) -> None:
    output = tmp_path / "sampled"
    buffer = _frame(0)

    def draw(index: int) -> NDArray[np.uint8]:
        buffer.fill(index * 30)
        return buffer

    arguments = _arguments(output)
    arguments.update(frame_count=7, fps=5.0, gif_fps=3.0, stills={"unsampled": 4})
    render_presentation(draw, **arguments)
    with Image.open(output / "smoke.gif") as gif:
        assert isinstance(gif, GifImageFile)
        assert gif.n_frames == 5
        for gif_index, source_index in enumerate([0, 1, 3, 5, 6]):
            gif.seek(gif_index)
            assert np.array(gif.convert("RGB")).mean() == source_index * 30
    with Image.open(output / "stills/unsampled.png") as still:
        assert np.array(still).mean() == 120


def test_changed_frame_size_is_rejected_and_partial_output_is_preserved(
    tmp_path: Path,
) -> None:
    output = tmp_path / "partial"

    def draw(index: int) -> NDArray[np.uint8]:
        return np.zeros((24 + 2 * index, 32, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="size changed"):
        render_presentation(draw, **_arguments(output))
    assert output.is_dir()
    assert not (output / "manifest.json").exists()
    with pytest.raises(FileExistsError):
        render_presentation(_frame, **_arguments(output))
