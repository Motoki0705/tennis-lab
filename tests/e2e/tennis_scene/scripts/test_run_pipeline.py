from __future__ import annotations

import logging
from inspect import unwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from src.tennis_scene import archive
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator
from src.tennis_scene.schema import SceneResult
from src.tennis_scene.scripts import run_pipeline
from tests.support.tennis_scene.scripts.run_pipeline_fixtures import _scene


def test_pipeline_entrypoint_logs_both_counts_after_saving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    scene = _scene()
    video = tmp_path / "input.mp4"
    video.touch()
    runtime = SimpleNamespace(video_paths=(video,), camera_ids=("cam0",), device="cpu", max_frames=None,
                              output_path=tmp_path / "scene.npz")
    monkeypatch.setattr(PipelineRuntimeConfig, "from_config", lambda cfg: runtime)
    monkeypatch.setattr(TennisSceneOrchestrator, "from_runtime_config", lambda config: SimpleNamespace(run=lambda **kwargs: scene))
    saved = []

    def save(result: SceneResult, path: Path) -> None:
        saved.append((result, path))
        assert "Pipeline Summary:" not in caplog.text

    monkeypatch.setattr(archive, "save_scene_result", save)
    with caplog.at_level(logging.INFO, logger="src.tennis_scene.scripts.run_pipeline"):
        assert unwrap(run_pipeline.main)(OmegaConf.create()) == 0
    assert len(saved) == 1 and saved[0][0] is scene and saved[0][1] == runtime.output_path
    assert "Ball 2D observed frames (>=1 view): 3/4" in caplog.text
    assert "Ball 3D valid frames: 1/4" in caplog.text
