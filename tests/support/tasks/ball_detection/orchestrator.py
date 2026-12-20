from __future__ import annotations

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from src.utils.paths import PROJECT_ROOT


def _visualization_config(project_root: Path, *, device: str) -> DictConfig:
    config_dir = PROJECT_ROOT / "src/tasks/ball_detection/configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        config = compose(config_name="visualize", overrides=[f"run.device={device}"])
    config.paths.project_root = str(project_root)
    return config
