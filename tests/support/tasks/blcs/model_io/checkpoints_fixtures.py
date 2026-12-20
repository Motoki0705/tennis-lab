from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.utils.schema.court_normalization import (
    court_coordinate_normalization_metadata,
)


def _axial_model_config() -> dict[str, Any]:
    with initialize_config_dir(
        config_dir=str(Path("src/tasks/blcs/configs").resolve()), version_base="1.3"
    ):
        config = compose(config_name="train")
    return cast(dict[str, Any], OmegaConf.to_container(config.model, resolve=True))


def _contract() -> dict[str, object]:
    return {"court_coordinate_normalization": court_coordinate_normalization_metadata()}
