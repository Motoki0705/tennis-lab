from __future__ import annotations

from typing import Any, cast

import pytest
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from src.tasks.base.training.runner import BaseTrainingRunner
from tests.support.tasks.base.training.lightning_module_fixtures import _TinyModule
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


class _TrainableModule(_TinyModule):
    def training_step(self, batch: list[torch.Tensor], batch_idx: int) -> torch.Tensor:
        return cast(torch.Tensor, self.model(batch[0]).square().mean())


class _TwoSampleRunner(BaseTrainingRunner):
    """Train on two samples and drop the last incomplete batch."""

    def __init__(self, batch_size: int) -> None:
        super().__init__()
        self.loader = DataLoader(
            TensorDataset(torch.ones(2, 2)), batch_size=batch_size, drop_last=True
        )

    def build_datamodule(self, config: Any) -> pl.LightningDataModule:
        return pl.LightningDataModule.from_datasets()

    def build_lightning_module(
        self,
        config: Any,
        datamodule: pl.LightningDataModule,
        *,
        steps_per_epoch: int | None = None,
    ) -> pl.LightningModule:
        datamodule.train_dataloader = lambda: self.loader  # type: ignore[method-assign]
        return _TrainableModule(config)


@pytest.mark.parametrize("batch_size", [2, 3])
@pytest.mark.parametrize(
    "schedule",
    [{"steps_per_epoch": 1}, {"steps_per_epoch": None, "warmup_epochs": 1}],
    ids=["explicit_steps", "epoch_warmup"],
)
def test_run_reports_completion_only_after_an_update(
    make_training_config: Any,
    capsys: pytest.CaptureFixture[str],
    schedule: dict[str, Any],
    batch_size: int,
) -> None:
    """Lightning leaves ``fit`` without an error when the loader has no batch."""
    base = make_training_config()
    base["training"]["compile"]["enabled"] = False
    base["training"].update(schedule)
    if "warmup_epochs" in schedule:
        base["training"]["warmup_steps"] = None
    config = OmegaConf.create(base)

    if batch_size == 2:
        _TwoSampleRunner(batch_size).run(config)
        assert "Training complete" in capsys.readouterr().out
        return
    with pytest.raises(RuntimeError, match="no training batches"):
        _TwoSampleRunner(batch_size).run(config)
    assert "Training complete" not in capsys.readouterr().out
