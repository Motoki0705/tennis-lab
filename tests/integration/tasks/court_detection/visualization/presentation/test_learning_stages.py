from __future__ import annotations

import numpy as np
import pytest
from matplotlib.colors import to_rgb

from src.tasks.base.visualization.presentation import style
from src.tasks.court_detection.visualization.presentation.learning_stages import (
    CourtLearningStory,
    CourtRunLog,
)
from tests.support.tasks.court_detection.visualization.presentation.learning_stages_fixtures import (
    _seconds,
)
from tests.support.tasks.court_detection.visualization.presentation.learning_stages_fixtures import (
    run as run,
)
from tests.support.tasks.court_learning import config as config


def test_three_frame_smoke_and_handoff_colors(run: CourtRunLog) -> None:
    story = CourtLearningStory(run, seconds=_seconds(), fps=30, width=640, height=360)
    frames = [
        story.render_frame(story.stills[name]) for name in ("intro", "train", "handoff")
    ]
    for frame in frames:
        assert frame.shape == (360, 640, 3)
        assert frame.dtype == np.uint8
        assert np.unique(frame.reshape(-1, 3), axis=0).shape[0] > 20
    assert not np.array_equal(frames[0], frames[1])
    for head in ("kp", "line"):
        patch = next(
            patch
            for patch in story.diagram.patches
            if patch.get_gid() == f"block:{head}"
        )
        np.testing.assert_allclose(
            patch.get_facecolor()[:3], to_rgb(style.COURT_HEAD_COLORS[head])
        )
        assert patch.get_alpha() == 1
    frozen = next(
        patch for patch in story.diagram.patches if patch.get_gid() == "block:dinov3"
    )
    assert frozen.get_alpha() == pytest.approx(0.18)
