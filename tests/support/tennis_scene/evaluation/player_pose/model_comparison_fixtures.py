import importlib
import sys
from pathlib import Path

import pytest

from src.tennis_scene.evaluation.player_pose.scoring import FrameKey

RUN = (
    Path(__file__).resolve().parents[5]
    / "knowledge/runs/run-meiji-player-model-comparison"
)


FRAMES = (
    FrameKey("video_000/clip_003", "cam3", 120),
    FrameKey("video_000/clip_003", "cam0", 122),
)


@pytest.fixture
def comparison(monkeypatch):
    monkeypatch.syspath_prepend(str(RUN))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    return importlib.import_module("prediction_rows"), importlib.import_module(
        "baseline"
    )
