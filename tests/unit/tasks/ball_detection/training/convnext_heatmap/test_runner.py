"""Weights-only ball FT must accept 2D checkpoints and reject partial loading."""

from pathlib import Path
from typing import Any

import pytest
import torch

from src.tasks.ball_detection.training.convnext_heatmap.module import (
    BallDetectionLightningModule,
)
from src.tasks.ball_detection.training.convnext_heatmap.runner import (
    BallDetectionTrainingRunner,
)
from tests.support.tasks.ball_detection.training.convnext_heatmap.runner_fixtures import (
    _config,
)


@pytest.mark.parametrize("checkpoint", [[], {}, {"state_dict": []}, {"state_dict": {}}])
def test_init_rejects_malformed_checkpoint(
    tmp_path: Path, checkpoint: Any,
) -> None:
    config = _config(tmp_path)
    torch.save(checkpoint, tmp_path / "init.ckpt")
    runner = BallDetectionTrainingRunner()
    with pytest.raises(ValueError, match="mapping"):
        runner.maybe_load_init_weights(
            runner.validate_runtime_config(config), BallDetectionLightningModule(config),
        )


def test_no_init_checkpoint_leaves_fresh_weights_unchanged(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.run.init_weights = None
    module = BallDetectionLightningModule(config)
    before = {key: value.clone() for key, value in module.state_dict().items()}
    runner = BallDetectionTrainingRunner()
    runner.maybe_load_init_weights(runner.validate_runtime_config(config), module)
    for key, value in module.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
