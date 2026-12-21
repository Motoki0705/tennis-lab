"""Teacher-free inference. The caller supplies only the feature grid and length."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from ..models.state import Scene, Statistics, noise
from ..models.transformer import Velocity


def generate_many(
    model: Velocity,
    stats: Statistics,
    features: Tensor,
    frames: int,
    seeds: Sequence[int],
) -> list[Scene]:
    """Reuse the immutable condition for K steps and all seeds of a view."""
    if model.training:
        raise ValueError("Call eval() before generation")
    device = next(model.parameters()).device
    steps = model.cfg.steps
    outputs = []
    stats = stats.to(device)
    with (
        torch.no_grad(),
        torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ),
    ):
        cond = model.condition(features, frames)
        times = torch.arange(steps, device=device, dtype=torch.float32) / steps
        for seed in seeds:
            state = noise(frames, torch.Generator(device=device).manual_seed(seed))
            for tau in times.unbind():
                velocity = model(state, tau, cond)
                state = Scene(
                    *(
                        x + v.float() / steps
                        for x, v in zip(state, velocity, strict=True)
                    )
                )
            result = stats.decode(state).to(torch.device("cpu"))
            if not all(x.isfinite().all() for x in result):
                raise FloatingPointError("Non-finite generated state")
            outputs.append(result)
    return outputs


def generate(
    model: Velocity, stats: Statistics, features: Tensor, frames: int, seed: int = 0
) -> Scene:
    return generate_many(model, stats, features, frames, [seed])[0]
