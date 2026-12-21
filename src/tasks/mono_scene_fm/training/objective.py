"""Conditional flow matching in standardized coordinates."""

from __future__ import annotations

import torch
from torch import Tensor

from ..models.state import Scene, Statistics, noise
from ..models.transformer import Velocity
from .data import Example


def masked_mse(prediction: Scene, velocity: Scene, weights: Scene) -> dict[str, Tensor]:
    result = {}
    for key, p, v, w in zip(Scene._fields, prediction, velocity, weights, strict=True):
        error = (p.float() - v).square().mean(-1)
        result[key] = (error * w).sum() / w.sum().clamp_min(1)
    result["total"] = torch.stack(list(result.values())).sum()
    return result


def flow_loss(
    model: Velocity, example: Example, stats: Statistics, rng: torch.Generator
) -> dict[str, Tensor]:
    device = rng.device
    x1 = stats.normalize(example.target().to(device))
    x0 = noise(example.frames, rng)
    if model.cfg.tau == "uniform":
        tau = torch.rand((), generator=rng, device=device)
    else:
        tau = torch.randn((), generator=rng, device=device).sigmoid()
    velocity = Scene(*(b - a for a, b in zip(x0, x1, strict=True)))
    state = Scene(*(a + tau * v for a, v in zip(x0, velocity, strict=True)))
    # Keep state, interpolation, targets and reductions FP32.
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        cond = model.condition(example.features, example.frames)
        prediction = model(state, tau, cond)
    return masked_mse(prediction, velocity, example.weights().to(device))
