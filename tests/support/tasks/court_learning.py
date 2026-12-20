from __future__ import annotations

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from src.tasks.court_detection.visualization.presentation.configuration import (
    DEFAULT_CONFIG,
)
from src.utils.paths import PROJECT_ROOT

BUNDLE = PROJECT_ROOT / "knowledge/runs/run-i983-court-dinov3-b-s42"


@pytest.fixture
def config() -> DictConfig:
    with initialize_config_dir(
        config_dir=str(DEFAULT_CONFIG.parent), version_base="1.3"
    ):
        return compose(config_name=DEFAULT_CONFIG.stem)
