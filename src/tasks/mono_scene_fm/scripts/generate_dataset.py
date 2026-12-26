"""Prepare one CPU stage of the match_001 monocular dataset."""

import json

from omegaconf import DictConfig

from src.tasks.mono_scene_fm.configuration.generation import (
    parse_generation,
    validate_generation,
)
from src.tasks.mono_scene_fm.generate_dataset.generator import generate
from src.utils.hydra import hydra_main, register_boundary_validator

register_boundary_validator("mono_scene_fm.generate_dataset", validate_generation)


@hydra_main(
    version_base=None,
    config_path="../configs",
    config_name="generate_dataset",
    validation_boundary="mono_scene_fm.generate_dataset",
)
def main(config: DictConfig) -> None:
    print(json.dumps(generate(parse_generation(config)), indent=2))


if __name__ == "__main__":
    main()
