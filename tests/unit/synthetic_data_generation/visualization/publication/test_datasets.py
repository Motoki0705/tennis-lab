"""Unit tests for deterministic publication GIF encoding and selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PIL.GifImagePlugin import GifImageFile

from src.synthetic_data_generation.visualization.publication.datasets import (
    _render_selected_gif,
)
from tests.support.synthetic_data_generation.visualization.publication.datasets_fixtures import (
    _frames,
)


def test_selected_gif_keeps_both_source_endpoints_and_reopens_deterministically(
    tmp_path: Path,
) -> None:
    frames = _frames()
    frame_order = tuple({"frame_index": index} for index in range(len(frames)))
    output = tmp_path / "selection.gif"

    mapping = _render_selected_gif(
        iter(frames),
        frame_order,
        output,
        frame_indices=(0, 2),
        size=(64, 64),
        duration_ms=40,
    )

    assert tuple(item["source_index"] for item in mapping) == (0, 2)
    with Image.open(output) as image:
        assert isinstance(image, GifImageFile)
        assert image.size == (64, 64)
        assert image.n_frames == 2
        for index, expected in zip((0, 2), frames[::2], strict=True):
            image.seek(index // 2)
            assert image.info["duration"] == 40
            np.testing.assert_array_equal(np.asarray(image.convert("RGB")), expected)

    second = tmp_path / "selection-copy.gif"
    _render_selected_gif(
        iter(frames),
        frame_order,
        second,
        frame_indices=(0, 2),
        size=(64, 64),
        duration_ms=40,
    )
    assert output.read_bytes() == second.read_bytes()


def test_selected_gif_requires_endpoint_inclusive_indices(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="both source timeline endpoints"):
        _render_selected_gif(
            iter(_frames()),
            tuple({"frame_index": index} for index in range(3)),
            tmp_path / "invalid.gif",
            frame_indices=(1, 2),
            size=(64, 64),
            duration_ms=40,
        )
