from __future__ import annotations

from pathlib import Path

import pytorch_lightning as pl
import torch.nn as nn

from src.tasks.base.training.lightning_module import (
    BaseLightningModule,
)


class _TinyModule(BaseLightningModule):
    """Concrete module with a single trainable parameter for optimizer tests."""

    def __init__(self, config: dict[str, object]) -> None:
        super().__init__(config)
        self.model = nn.Linear(2, 2)


def attach_trainer(module: pl.LightningModule) -> pl.Trainer:
    """Attach an idle CPU trainer, as test artifacts record its progress."""
    trainer = pl.Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    module.trainer = trainer
    return trainer


def _config(
    *,
    artifact_root: Path = Path("/tmp/tennis-lab-test-artifacts"),
    max_epochs: int = 1,
    steps_per_epoch: int | None = 1,
    warmup_steps: int | None = 0,
    warmup_epochs: int | None = None,
    learning_rate: float = 1.0e-3,
    weight_decay: float = 0.0,
    betas: tuple[float, float] = (0.9, 0.999),
) -> dict[str, object]:
    return {
        "paths": {
            "project_root": ".",
            "data_root": "data",
            "checkpoint_root": "checkpoints",
            "artifact_root": str(artifact_root),
            "output_root": str(artifact_root / "outputs"),
            "cache_root": ".cache",
            "external_asset_root": "external",
        },
        "run": {"output_dir": "tiny/train/default/run-1"},
        "training": {
            "trainer": {
                "max_epochs": max_epochs,
                "gradient_clip_val": None,
                "deterministic": True,
                "precision": "32-true",
                "log_every_n_steps": 1,
                "check_val_every_n_epoch": 1,
                "accumulate_grad_batches": 1,
                "reload_dataloaders_every_n_epochs": 0,
                "enable_progress_bar": False,
                "enable_model_summary": False,
                "benchmark": False,
            },
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "warmup_steps": warmup_steps,
            "warmup_epochs": warmup_epochs,
            "min_lr": 0.0,
            "steps_per_epoch": steps_per_epoch,
            "optimizer": {"betas": betas},
            "checkpoint": {
                "enabled": False,
                "filename": "model-{epoch}",
                "monitor": "val/loss",
                "mode": "min",
                "save_top_k": 1,
                "save_last": False,
            },
            "early_stopping": {
                "enabled": False,
                "monitor": "val/loss",
                "mode": "min",
                "patience": 1,
                "min_delta": 0.0,
                "check_on_train_epoch_end": False,
            },
            "lr_monitor": {"enabled": False, "interval": "step"},
            "qualitative_logging": {
                "enabled": False,
                "every_n_epochs": 1,
                "num_samples": 1,
                "selection_mode": "random",
                "selected_indices": None,
            },
            "gan": {
                "enabled": False,
                "target_weight": 0.0,
                "warmup_epochs": 1,
                "generator_gradient_clip_val": None,
                "discriminator_gradient_clip_val": None,
                "transition": {"start_epoch": 0},
            },
            "compile": {
                "enabled": True,
                "backend": "inductor",
                "mode": "reduce-overhead",
                "fullgraph": False,
                "dynamic": False,
            },
            "matmul_precision": "high",
            "allow_tf32": False,
        },
    }
