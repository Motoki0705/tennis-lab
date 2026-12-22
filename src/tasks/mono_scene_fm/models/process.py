"""Training path, reconstruction and sampler for a shared scene network."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor

from ..configuration.flow import FlowConfig
from .state import Scene, noise


def combine(x: Scene, y: Scene, op: Callable[[Tensor, Tensor], Tensor]) -> Scene:
    return Scene(*(op(a, b) for a, b in zip(x, y, strict=True)))


def ddim_coefficients(step: int, steps: int) -> tuple[float, float]:
    """Coefficients on x_s and x_hat for the next deterministic VP sample."""
    if not 0 <= step < steps:
        raise ValueError("DDIM step outside schedule")
    if step + 1 == steps:
        return 0.0, 1.0
    angle = math.pi / (2 * steps)
    ratio = math.cos((step + 1) * angle) / math.cos(step * angle)
    return ratio, math.sin((step + 1) * angle) - ratio * math.sin(step * angle)


class Process:
    def __init__(self, cfg: FlowConfig):
        self.method = cfg.method
        self.distribution = cfg.tau
        self.steps = 1 if self.method == "regression" else cfg.steps

    def time(self, rng: torch.Generator, shape: tuple[int, ...] = ()) -> Tensor:
        if self.distribution is None:
            return torch.zeros(shape, device=rng.device)
        if self.distribution == "logit_normal":
            return torch.randn(shape, generator=rng, device=rng.device).sigmoid()
        u = torch.rand(shape, generator=rng, device=rng.device)
        if self.distribution == "uniform":
            return u
        if self.distribution == "zero_mix":
            return torch.where(u < 0.25, 0.0, ((u - 0.25) / 0.75).clamp_min(2**-24))
        raise ValueError("Unknown time distribution")

    def initial(self, frames: int, rng: torch.Generator) -> Scene:
        if self.method == "regression":
            return Scene(
                *(
                    torch.zeros(shape, device=rng.device)
                    for shape in ((frames, 3), (frames, 4, 135), (4, 11))
                )
            )
        return noise(frames, rng)

    def training_pair(self, x: Scene, eps: Scene, s: Tensor) -> tuple[Scene, Scene]:
        if self.method == "fm":
            velocity = combine(x, eps, torch.sub)
            return combine(eps, velocity, lambda a, b: a + s * b), velocity
        if self.method == "diffusion":
            alpha = torch.sin(s * (math.pi / 2))
            sigma = torch.sin((1 - s) * (math.pi / 2))
            return combine(x, eps, lambda a, b: alpha * a + sigma * b), x
        return Scene(*(torch.zeros_like(v) for v in x)), x

    def estimate(self, state: Scene, output: Scene, s: Tensor) -> Scene:
        if self.method == "fm":
            return combine(state, output, lambda a, b: a + (1 - s) * b.float())
        return Scene(*(v.float() for v in output))

    def sample(
        self,
        frames: int,
        rng: torch.Generator,
        network: Callable[[Scene, Tensor], Scene],
    ) -> Scene:
        state = self.initial(frames, rng)
        times = (
            torch.arange(self.steps, device=rng.device, dtype=torch.float32)
            / self.steps
        )
        for step, s in enumerate(times.unbind()):
            output = network(state, s)
            if self.method == "fm":
                state = combine(state, output, lambda a, b: a + b.float() / self.steps)
            elif self.method == "diffusion":
                ratio, scale = ddim_coefficients(step, self.steps)
                state = Scene(
                    *(
                        ratio * a + scale * b.float()
                        for a, b in zip(state, output, strict=True)
                    )
                )
            else:
                state = self.estimate(state, output, s)
        return state
