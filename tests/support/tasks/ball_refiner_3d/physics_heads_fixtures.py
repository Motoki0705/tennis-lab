from __future__ import annotations

import torch

from src.tasks.ball_refiner_3d.configuration.model import ModelConfig
from src.tasks.ball_refiner_3d.model_io.factory import build_refiner


def _model(physics: bool = True) -> torch.nn.Module:
    torch.manual_seed(0)
    return build_refiner(
        ModelConfig(
            3, "regression", 16, 1, 2, 0.0, 2, 64, 8, 10000.0, "swiglu", physics
        )
    )
