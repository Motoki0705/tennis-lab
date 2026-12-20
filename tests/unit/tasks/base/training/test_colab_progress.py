"""Batch publication and forced final status without a Trainer loop."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import pytorch_lightning as pl
import torch

from src.tasks.base.training.colab_progress import ColabProgressCallback


def test_fit_end_replaces_throttled_progress_with_final_optimizer_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Mock(monotonic=lambda: 20.0)
    monkeypatch.setattr("src.tasks.base.training.colab_progress.time", clock)
    path = tmp_path / "progress.json"
    callback = ColabProgressCallback(path)
    module = Mock(spec=pl.LightningModule)
    trainer = Mock(
        spec=pl.Trainer, is_global_zero=True, current_epoch=0, global_step=1,
        max_epochs=1, callback_metrics={},
    )
    callback.on_train_batch_end(trainer, module, {"loss": torch.tensor(0.5)}, None, 0)
    first = json.loads(path.read_text())
    assert first["phase"] == "training" and first["metrics"] == {"batch/loss": 0.5}
    trainer.global_step = 2
    callback.on_train_batch_end(trainer, module, {"loss": 0.3}, None, 1)
    assert json.loads(path.read_text()) == first
    trainer.callback_metrics = {"train/loss": 0.3}
    callback.on_fit_end(trainer, module)
    final = json.loads(path.read_text())
    assert final["global_step"] == 2 and final["phase"] == "fit_finished"
    assert final["metrics"] == {"train/loss": 0.3}
