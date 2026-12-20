from __future__ import annotations

from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch

from src.tasks.base.configuration import TrainingRuntimeConfig
from src.tasks.base.training.runner import BaseTrainingRunner
from src.utils.schema.court_normalization import (
    COURT_COORDINATE_NORMALIZATION_KEY,
    court_coordinate_normalization_metadata,
)


class _TinyModule(pl.LightningModule):
    def __init__(self, in_dim: int = 4) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(in_dim, 2)


def _runner() -> BaseTrainingRunner:
    return BaseTrainingRunner()


def _checkpoint(state_dict: dict[str, torch.Tensor]) -> dict[str, object]:
    return {
        COURT_COORDINATE_NORMALIZATION_KEY: (court_coordinate_normalization_metadata()),
        "state_dict": state_dict,
    }


def _runtime(
    make_training_config: Any,
    repository_root: Path,
    *,
    init_weights: str | None,
    resume: str | None = None,
) -> TrainingRuntimeConfig:
    return TrainingRuntimeConfig.from_config(
        make_training_config(run={"init_weights": init_weights, "resume": resume}),
        repository_root=repository_root,
    )
