"""Limits that the match build checks before any work on the clips."""

from pathlib import Path

import pytest

from src.tennis_scene.human_annotation.export import ClipExportPlan
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_pipeline.inputs import require_sampled_lengths


def _plan(name: str, frames: int, fps: float) -> ClipExportPlan:
    return ClipExportPlan(
        MatchLayout(Path("/matches/match_008")), name, 0.0, frames / fps, fps, 64, 48, frames, ()
    )


def test_every_clip_over_the_limit_is_named_with_its_length() -> None:
    # 60 fps keeps every second frame, 30 fps every frame.
    plans = [
        _plan("clip_000", 4096, 60.0),
        _plan("clip_001", 2048, 30.0),
        _plan("clip_017", 4506, 60000 / 1001),
        _plan("clip_018", 2100, 30.0),
    ]
    with pytest.raises(ValueError) as error:
        require_sampled_lengths(plans, 2048)
    assert str(error.value) == (
        "A clip may have 2048 sampled frames (~30 fps), but "
        "clip_017 has 2256 (4506 frames, 75.2 s), clip_018 has 2100 (2100 frames, 70.0 s). "
        "Allow them with --max-sampled-frames 2256 or more"
    )
    require_sampled_lengths(plans, 2256)
    require_sampled_lengths(plans[:2], 2048)
