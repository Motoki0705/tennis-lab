from __future__ import annotations

import json
from pathlib import Path

import av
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


def test_three_frame_export_produces_decodable_artifacts(tmp_path: Path) -> None:
    output = tmp_path / "render"
    calls: list[int] = []

    def draw(index: int) -> NDArray[np.uint8]:
        calls.append(index)
        return _frame(index)

    arguments = _arguments(output)
    render_presentation(draw, **arguments)
    assert calls == [0, 1, 2]
    assert sorted(
        path.relative_to(output).as_posix()
        for path in output.rglob("*")
        if path.is_file()
    ) == [
        "manifest.json",
        "smoke.gif",
        "smoke.mp4",
        "stills/first.png",
        "stills/last.png",
    ]
    assert json.loads((output / "manifest.json").read_text()) == arguments["manifest"]
    with av.open(str(output / "smoke.mp4")) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.name == "h264"
        assert (stream.width, stream.height) == (32, 24)
        assert float(stream.average_rate) == 3
        frames = list(container.decode(stream))
        assert len(frames) == 3
        for index, frame in enumerate(frames):
            assert float(frame.to_ndarray(format="rgb24").mean()) == pytest.approx(
                index * 60,
                abs=3,
            )
    with Image.open(output / "smoke.gif") as gif:
        assert isinstance(gif, GifImageFile)
        assert gif.size == (16, 12)
        assert gif.n_frames == 3
    with Image.open(output / "stills/last.png") as still:
        np.testing.assert_array_equal(np.array(still), _frame(2))
