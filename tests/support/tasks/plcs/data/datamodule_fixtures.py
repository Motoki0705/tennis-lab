from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

_CONFIG_DIR = Path("src/tasks/plcs/configs").resolve()


def _compose_train(tmp_path: Path, overrides: Sequence[str] = ()) -> DictConfig:
    with initialize_config_dir(config_dir=str(_CONFIG_DIR), version_base="1.3"):
        config = compose(config_name="train", overrides=list(overrides))
    config.paths.data_root = str(tmp_path / "data")
    return config
