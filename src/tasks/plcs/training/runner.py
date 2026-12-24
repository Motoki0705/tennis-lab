"""PLCS training runner using a unified data/model I/O pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch

from src.tasks.base.configuration import TrainingRuntimeConfig
from src.tasks.base.training.runner import BaseTrainingRunner
from src.tasks.plcs.configuration import PLCSTrainingConfig
from src.tasks.plcs.model_io import validate_plcs_checkpoint_court_keypoints
from src.tasks.plcs.position_target import (
    require_pelvis_position,
    warn_unless_pelvis_position,
)
from src.tasks.plcs.training.composition import (
    build_plcs_datamodule,
    build_plcs_lightning_module,
)
from src.utils.schema.court_normalization import validate_court_coordinate_normalization


class PLCSTrainingRunner(BaseTrainingRunner):
    """Training runner for PLCS."""

    def prepare_config(self, config: Any) -> None:
        PLCSTrainingConfig.from_config(config)
        super().prepare_config(config)

    def build_datamodule(self, config: Any) -> pl.LightningDataModule:
        return build_plcs_datamodule(config)

    def build_lightning_module(
        self,
        config: Any,
        datamodule: pl.LightningDataModule,
        *,
        steps_per_epoch: int | None = None,
    ) -> pl.LightningModule:
        return build_plcs_lightning_module(config, steps_per_epoch=steps_per_epoch)

    def resolve_resume(
        self, config: TrainingRuntimeConfig, output_dir: Path
    ) -> str | None:
        """Refuse to continue on pelvis labels from weights that learned another point."""
        resume: str | None = super().resolve_resume(config, output_dir)
        if resume is not None:
            checkpoint = torch.load(
                resume, map_location="cpu", weights_only=False, mmap=True
            )
            require_pelvis_position(checkpoint, artifact=f"run.resume {resume}")
        return resume

    def maybe_load_init_weights(
        self,
        config: Any,
        lightning_module: pl.LightningModule,
    ) -> None:
        """Validate artifact contracts before weight-only initialization."""
        init_path = config.run.init_weights
        if init_path is not None:
            checkpoint = torch.load(
                init_path,
                map_location="cpu",
                weights_only=False,
            )
            if not isinstance(checkpoint, dict):
                raise ValueError(f"Invalid PLCS init_weights checkpoint: {init_path}.")

            runtime = PLCSTrainingConfig.from_config(lightning_module.config)
            validate_court_coordinate_normalization(
                checkpoint,
                artifact="PLCS init_weights checkpoint",
            )
            warn_unless_pelvis_position(
                checkpoint,
                artifact="PLCS init_weights checkpoint",
            )
            validate_plcs_checkpoint_court_keypoints(
                checkpoint,
                runtime.court_keypoint_contract,
            )
        super().maybe_load_init_weights(config, lightning_module)
