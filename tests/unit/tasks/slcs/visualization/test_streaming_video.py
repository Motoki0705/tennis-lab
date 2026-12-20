"""SLCS rendering streams frames and publishes only complete videos."""

from pathlib import Path
from typing import Any

import pytest

from src.tasks.slcs.visualization import _video
from src.tasks.slcs.visualization.renderer_3d import (
    SLCSSceneRenderer,
)
from tests.support.tasks.slcs.visualization.streaming_video_fixtures import (
    _scene,
)


def test_writer_initialization_failure_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("init failed")

    monkeypatch.setattr(_video, "VideoWriter", fail)
    output = tmp_path / "out.mp4"
    with (
        pytest.raises(RuntimeError, match="init failed"),
        _video.atomic_video_writer(output, fps=12),
    ):
        pytest.fail("writer initialization must fail")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("frame_step,n", [(0, 1), (1, 0)])
def test_scene_rejects_empty_and_invalid_step(
    tmp_path: Path, frame_step: int, n: int
) -> None:
    renderer = SLCSSceneRenderer(figsize=(4, 2), dpi=80)
    with pytest.raises(ValueError, match="frame_step|empty"):
        renderer.render_video(
            _scene(n), tmp_path / "out.mp4", fps=12, frame_step=frame_step
        )
    assert list(tmp_path.iterdir()) == []
