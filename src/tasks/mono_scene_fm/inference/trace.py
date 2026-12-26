"""Read the intermediate values of one ordinary generation. The sampler is unchanged."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from ..generate_dataset.inputs import Arrays
from ..models.process import Process
from ..models.state import Scene, Statistics
from ..models.transformer import Condition, FeatureGrid, PlayerSlots, Velocity
from ..skeleton.store import Skeleton
from .euler import generate


class Trace(NamedTuple):
    """Decoded scenes on the CPU, for K sampling steps."""

    times: Tensor  # K, the s given to the network
    states: list[Scene]  # K+1, from the decoded noise to the generated scene
    estimates: list[Scene]  # K, one clean estimate per network output
    pose: Skeleton | None  # as held by the condition of the network
    ball_2d: Tensor | None


def stack(scenes: list[Scene]) -> Arrays:
    """Scene.arrays() with a leading step axis."""
    rows = [scene.arrays() for scene in scenes]
    return {key: np.stack([row[key] for row in rows]) for key in rows[0]}


def trace_generation(
    model: Velocity,
    stats: Statistics,
    features: FeatureGrid | None,
    frames: int,
    seed: int = 0,
    *,
    pose: Skeleton | None = None,
    ball_2d: Tensor | None = None,
    player_slots: PlayerSlots | None = None,
) -> Trace:
    """Run generate itself. A forward hook copies what enters and leaves the network."""
    if model.cfg.reread:
        raise ValueError("Reread calls the network twice per step")
    process = Process(model.cfg)
    cpu = torch.device("cpu")
    decoder = stats.to(next(model.parameters()).device)
    times: list[Tensor] = []
    states: list[Scene] = []
    estimates: list[Scene] = []
    conditions: list[Condition] = []

    def record(
        _: nn.Module, args: tuple[Scene, Tensor, Condition], prediction: Scene
    ) -> None:
        # Still inside the sampler's autocast, like its own feedback estimate.
        state, s, cond = args
        times.append(s.to(cpu))
        states.append(decoder.decode(state).to(cpu))
        estimates.append(decoder.decode(process.estimate(state, prediction, s)).to(cpu))
        if not conditions:
            conditions.append(cond)

    handle = model.register_forward_hook(record)
    try:
        result = generate(
            model,
            stats,
            features,
            frames,
            seed,
            pose=pose,
            ball_2d=ball_2d,
            player_slots=player_slots,
        )
    finally:
        handle.remove()
    if len(times) != process.steps:
        raise RuntimeError(f"Expected {process.steps} network calls, got {len(times)}")
    (cond,) = conditions
    return Trace(
        torch.stack(times),
        [*states, result],
        estimates,
        None if cond.pose is None else cond.pose.to(cpu),
        None if cond.ball_2d is None else cond.ball_2d.to(cpu),
    )
