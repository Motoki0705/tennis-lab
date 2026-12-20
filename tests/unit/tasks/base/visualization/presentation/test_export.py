"""Exercise the actual H.264/GIF writers and lossless still exports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tasks.base.visualization.presentation.export import render_presentation
from tests.support.tasks.base.visualization.presentation.export_fixtures import (
    _arguments,
    _frame,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("kind", ["directory", "file", "dangling_symlink"])
def test_existing_destination_is_never_modified(tmp_path: Path, kind: str) -> None:
    output = tmp_path / "exists"
    if kind == "directory":
        output.mkdir()
    elif kind == "file":
        output.write_text("keep me")
    else:
        output.symlink_to(tmp_path / "absent", target_is_directory=True)

    def never_draw(index: int) -> NDArray[np.uint8]:
        raise AssertionError("must reject existing output before drawing")

    with pytest.raises(FileExistsError):
        render_presentation(never_draw, **_arguments(output))
    if kind == "directory":
        assert list(output.iterdir()) == []
    elif kind == "file":
        assert output.read_text() == "keep me"
    else:
        assert output.is_symlink()


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"frame_count": 0}, ValueError),
        ({"frame_count": 1.5}, ValueError),
        ({"frame_count": True}, ValueError),
        ({"fps": 0}, ValueError),
        ({"fps": np.nan}, ValueError),
        ({"gif_fps": np.inf}, ValueError),
        ({"gif_fps": -1}, ValueError),
        ({"gif_width": 0}, ValueError),
        ({"gif_width": 1.5}, ValueError),
        ({"name": "../escape"}, ValueError),
        ({"stills": {"../escape": 0}}, ValueError),
        ({"stills": {"late": 3}}, ValueError),
        ({"stills": {"float": 0.5}}, TypeError),
        ({"manifest": {"metric": np.nan}}, ValueError),
        ({"manifest": {"path": Path("input")}}, TypeError),
    ],
)
def test_invalid_export_options_do_not_create_output(
    tmp_path: Path,
    overrides: dict[str, Any],
    error: type[Exception],
) -> None:
    output = tmp_path / "invalid"
    arguments = _arguments(output)
    arguments.update(overrides)
    with pytest.raises(error):
        render_presentation(_frame, **arguments)
    assert not output.exists()


@pytest.mark.parametrize(
    "frame,error",
    [
        (np.zeros((24, 32, 3), dtype=np.float32), TypeError),
        (np.zeros((24, 32), dtype=np.uint8), ValueError),
        (np.zeros((24, 32, 4), dtype=np.uint8), ValueError),
        (np.zeros((23, 32, 3), dtype=np.uint8), ValueError),
        (np.zeros((0, 32, 3), dtype=np.uint8), ValueError),
    ],
)
def test_frame_contract_is_not_silently_converted(
    tmp_path: Path,
    frame: Any,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        render_presentation(lambda _: frame, **_arguments(tmp_path / "invalid"))
