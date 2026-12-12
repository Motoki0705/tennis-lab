"""Generate one source dataset or publish a registered Web campaign."""

import json

from omegaconf import DictConfig

from src.tasks.ball_detection.dataset_statistics.counts import summarize_dataset
from src.tasks.ball_detection.generate_dataset.generation import (
    Generation,
    validate_generate_boundary,
)
from src.utils.hydra import hydra_main, register_boundary_validator

_BOUNDARY = "ball_detection.generate_dataset"
register_boundary_validator(_BOUNDARY, validate_generate_boundary)


@hydra_main(
    version_base="1.3",
    config_path="../configs",
    config_name="generate_dataset",
    validation_boundary=_BOUNDARY,
)
def main(cfg: DictConfig) -> None:
    dataset = Generation.from_config(cfg).build()
    print(json.dumps(summarize_dataset(dataset), indent=2))


if __name__ == "__main__":
    main()
