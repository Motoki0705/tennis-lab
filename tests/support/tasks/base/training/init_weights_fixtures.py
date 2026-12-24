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
    """A network, plus optional training-only parts, like a task's module."""

    def __init__(self, *, layers: int = 1, training_only: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.model = torch.nn.Sequential(*(torch.nn.Linear(4, 4) for _ in range(layers)))
        for name in training_only:
            self.add_module(name, torch.nn.Linear(4, 1))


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
