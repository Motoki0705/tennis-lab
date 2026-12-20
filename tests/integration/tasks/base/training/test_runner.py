from __future__ import annotations

from typing import Any

from omegaconf import OmegaConf

from src.tasks.base.training.runner import BaseTrainingRunner
from tests.unit.tasks.base.conftest import make_training_config as make_training_config


def test_save_config_resolves_fixed_child_beneath_output_role(
    make_training_config: Any,
) -> None:
    config = OmegaConf.create(make_training_config())
    runner = BaseTrainingRunner()
    output_dir = runner.validate_runtime_config(config).run.output_dir
    output_dir.mkdir(parents=True)

    runner.save_config(config, output_dir)

    assert (output_dir / "config.yaml").is_file()
