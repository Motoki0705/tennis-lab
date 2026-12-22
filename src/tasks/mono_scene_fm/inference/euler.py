"""Teacher-free inference. The caller supplies only the feature grid and length."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ..models.process import Process
from ..models.state import Scene, Statistics
from ..models.transformer import FeatureGrid, Velocity


def generate_many(
    model: Velocity,
    stats: Statistics,
    features: FeatureGrid,
    frames: int,
    seeds: Sequence[int],
) -> list[Scene]:
    """Reuse the immutable condition for K steps and all seeds of a view."""
    if model.training:
        raise ValueError("Call eval() before generation")
    device = next(model.parameters()).device
    process = Process(model.cfg)
    outputs: list[Scene] = []
    stats = stats.to(device)
    with (
        torch.no_grad(),
        torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ),
    ):
        cond = model.condition(features, frames)
        for seed in seeds:
            if process.method == "regression" and outputs:
                outputs.append(outputs[0])
                continue
            rng = torch.Generator(device=device).manual_seed(seed)
            state = process.sample(frames, rng, lambda x, s: model(x, s, cond))
            result = stats.decode(state).to(torch.device("cpu"))
            if not all(x.isfinite().all() for x in result):
                raise FloatingPointError("Non-finite generated state")
            outputs.append(result)
    return outputs


def generate(
    model: Velocity,
    stats: Statistics,
    features: FeatureGrid,
    frames: int,
    seed: int = 0,
) -> Scene:
    return generate_many(model, stats, features, frames, [seed])[0]
