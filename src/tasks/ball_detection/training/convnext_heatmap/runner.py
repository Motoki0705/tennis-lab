"""Training runner for ball detection."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch

from src.tasks.ball_detection.configuration import (
    check_convnext_outputs,
    validate_epoch_candidate_policy,
    validate_training,
)
from src.tasks.ball_detection.data import (
    BallDataModule,
    build_ball_detection_datamodule,
)
from src.tasks.ball_detection.training.convnext_heatmap.module import (
    BallDetectionLightningModule,
)
from src.tasks.base.configuration import TrainingRuntimeConfig
from src.tasks.base.training.runner import BaseTrainingRunner
from src.utils.io import save_json_atomic


class BallDetectionTrainingRunner(BaseTrainingRunner):
    """Training runner for ball detection.

    Overrides datamodule/model construction for ball detection.
    """

    _prepared: BallDataModule | None = None

    def validate_runtime_config(self, config: Any) -> TrainingRuntimeConfig:
        runtime = super().validate_runtime_config(config)
        validate_epoch_candidate_policy(config)
        return runtime

    def prepare_config(self, config: Any) -> None:
        # Programmatic runs must also reject output overlap before mkdir.
        validate_training(config)

    def maybe_load_init_weights(
        self, config: TrainingRuntimeConfig, lightning_module: pl.LightningModule,
    ) -> None:
        """Strictly transfer 2D detector weights without a 3D court contract.

        The checkpoint is an explicitly configured trusted local input.
        Optimizer/scheduler/epoch state is intentionally not restored. Require
        all module tensors, including a discriminator when configured; changing
        the module topology is not an implicit partial transfer.
        """
        path = config.run.init_weights
        if path is None:
            return
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, Mapping):
            raise ValueError(f"Ball init_weights checkpoint {path} must be a mapping.")
        state = checkpoint.get("state_dict")
        if not isinstance(state, Mapping) or not state:
            raise ValueError(
                f"Ball init_weights checkpoint {path} requires a nonempty state_dict mapping."
            )
        lightning_module.load_state_dict(state, strict=True)
        print(f"[ball init_weights] strictly loaded {len(state)} tensors from {path}")

    def save_config(self, config: Any, output_dir: Path) -> None:
        """Reject a mismatched checkpoint before replacing any prior run record."""
        runtime = self.validate_runtime_config(config)
        check_convnext_outputs(config, output_dir, output_dir / "config.yaml", output_dir / "data.json")
        module = build_ball_detection_datamodule(config)
        if runtime.run.resume is not None:
            saved = torch.load(runtime.run.resume, map_location="cpu", weights_only=False)
            if saved.get(type(module).__qualname__, {}).get("experiment") != module.experiment:
                raise ValueError("Resume requires the same ball datasets, settings, seed and Git commit")
        super().save_config(config, output_dir)
        save_json_atomic(module.experiment, output_dir / "data.json")
        self._prepared = module

    def build_datamodule(self, config: Any) -> pl.LightningDataModule:
        """Use the exact inputs checked when the run config was saved."""
        if self._prepared is not None and self._prepared.config is config:
            module = self._prepared
            self._prepared = None
            return module
        return build_ball_detection_datamodule(config)

    def build_lightning_module(
        self,
        config: Any,
        datamodule: pl.LightningDataModule,
        *,
        steps_per_epoch: int | None = None,
    ) -> pl.LightningModule:
        """Build BallDetectionLightningModule from config."""
        return BallDetectionLightningModule(config)
