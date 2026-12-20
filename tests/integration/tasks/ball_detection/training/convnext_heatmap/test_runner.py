from pathlib import Path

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


def test_init_loads_all_legacy_2d_weights_without_court_metadata(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    original = BallDetectionLightningModule(config)
    state = original.state_dict()
    # A deployed 2D checkpoint predates the 3D court normalization contract.
    torch.save(
        {"state_dict": state, "epoch": 13, "optimizer_states": [{"irrelevant": 1}]},
        tmp_path / "init.ckpt",
    )
    restored = BallDetectionLightningModule(config)
    assert any(not torch.equal(state[k], v) for k, v in restored.state_dict().items())
    runner = BallDetectionTrainingRunner()
    runner.maybe_load_init_weights(runner.validate_runtime_config(config), restored)
    for key, value in restored.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)
    assert restored.current_epoch == 0


@pytest.mark.parametrize("corruption", ["missing", "unexpected", "shape"])
def test_init_rejects_incomplete_or_incompatible_state(
    tmp_path: Path, corruption: str,
) -> None:
    config = _config(tmp_path)
    module = BallDetectionLightningModule(config)
    state = module.state_dict()
    key = next(iter(state))
    if corruption == "missing":
        del state[key]
    elif corruption == "unexpected":
        state["unrecognized.weight"] = torch.ones(1)
    else:
        state[key] = torch.zeros(1)
    torch.save({"state_dict": state}, tmp_path / "init.ckpt")
    runner = BallDetectionTrainingRunner()
    with pytest.raises(RuntimeError, match="state_dict"):
        runner.maybe_load_init_weights(runner.validate_runtime_config(config), module)
