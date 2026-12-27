"""Teacher-free inference. Inputs are the configured observations and length."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ..models.process import Process
from ..models.state import Scene, Statistics
from ..models.transformer import FeatureGrid, PlayerSlots, Velocity
from ..skeleton.store import Skeleton


def generate_many(
    model: Velocity,
    stats: Statistics,
    features: FeatureGrid | None,
    frames: int,
    seeds: Sequence[int],
    *,
    pose: Skeleton | None = None,
    ball_2d: torch.Tensor | None = None,
    player_slots: PlayerSlots | None = None,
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
        cond = model.condition(
            features, frames, pose, ball_2d, player_slots=player_slots
        )
        for seed in seeds:
            if process.method == "regression" and outputs:
                outputs.append(outputs[0])
                continue
            rng = torch.Generator(device=device).manual_seed(seed)
            current = cond
            step = 0

            def predict(x: Scene, s: torch.Tensor) -> Scene:
                nonlocal current, step
                prediction: Scene = model(x, s, current)
                if current.raw_grid is not None:
                    # E023 reads at the first estimate at this very (x, s). Keep
                    # E013's previous-step reprojection residuals for both passes.
                    first = stats.decode(process.estimate(x, prediction, s))
                    prediction = model(x, s, model.reread(current, first))
                step += 1
                if model.cfg.feedback_limit is not None and step < process.steps:
                    estimate = stats.decode(process.estimate(x, prediction, s))
                    current = model.feedback(cond, estimate, read_video=False)
                return prediction

            state = process.sample(frames, rng, predict)
            result = stats.decode(state).to(torch.device("cpu"))
            if not all(x.isfinite().all() for x in result):
                raise FloatingPointError("Non-finite generated state")
            outputs.append(result)
    return outputs


def generate(
    model: Velocity,
    stats: Statistics,
    features: FeatureGrid | None,
    frames: int,
    seed: int = 0,
    *,
    pose: Skeleton | None = None,
    ball_2d: torch.Tensor | None = None,
    player_slots: PlayerSlots | None = None,
) -> Scene:
    return generate_many(
        model,
        stats,
        features,
        frames,
        [seed],
        pose=pose,
        ball_2d=ball_2d,
        player_slots=player_slots,
    )[0]
