"""Training path, reconstruction and sampler for a shared scene network."""

from __future__ import annotations

import math
import random
from collections.abc import Callable

import torch
from torch import Tensor
from torch.nn.functional import normalize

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


def exchange_half(s: Tensor, rng: random.Random) -> Tensor:
    """With probability 1/2, a logit-normal time in place of a positive ``s``."""
    # Both draws are made in every update. gauss takes two uniforms each time,
    # normalvariate a number that depends on their values.
    exchange, z = rng.random() < 0.5, rng.gauss(0.0, 1.0)
    if not exchange:
        return s
    value = min(max(1 / (1 + math.exp(-z)), 2**-24), 1 - 2**-24)
    return torch.where(s > 0, value, s)


class Process:
    def __init__(self, cfg: FlowConfig):
        self.method = cfg.method
        self.predict_x0 = cfg.fm_target == "x0"
        self.distribution = cfg.tau
        self.noise_sigma_frames = cfg.noise_sigma_frames
        self.steps = 1 if self.method == "regression" else cfg.steps

    def time(
        self,
        rng: torch.Generator,
        shape: tuple[int, ...] = (),
        exchange: random.Random | None = None,
        monitor: bool = False,
    ) -> Tensor:
        """Training with zero_logit_mix needs ``exchange``, the stream of the update.

        ``monitor`` keeps the times of zero_mix there: losses on fixed draws then
        compare between the two distributions.
        """
        mixed = self.distribution == "zero_logit_mix"
        if (exchange is not None) != (mixed and not monitor):
            raise ValueError("zero_logit_mix, and nothing else, trains with a stream")
        if exchange is not None and shape:
            raise ValueError("The stream of an update gives a single time")
        if self.distribution is None:
            return torch.zeros(shape, device=rng.device)
        if self.distribution == "logit_normal":
            return torch.randn(shape, generator=rng, device=rng.device).sigmoid()
        u = torch.rand(shape, generator=rng, device=rng.device)
        if self.distribution == "uniform":
            return u
        if self.distribution == "zero_mix" or mixed:
            s = torch.where(u < 0.25, 0.0, ((u - 0.25) / 0.75).clamp_min(2**-24))
            return s if exchange is None else exchange_half(s, exchange)
        raise ValueError("Unknown time distribution")

    def initial(self, frames: int, rng: torch.Generator) -> Scene:
        if self.method == "regression":
            return Scene(
                *(
                    torch.zeros(shape, device=rng.device)
                    for shape in ((frames, 3), (frames, 4, 135), (4, 11))
                )
            )
        eps = noise(frames, rng)
        sigma = self.noise_sigma_frames
        if sigma == 0:
            return eps

        # Sampling may run inside BF16 autocast. Match training precision here.
        with torch.autocast(rng.device.type, enabled=False):
            t = torch.arange(frames, device=rng.device, dtype=torch.float64)
            lag = ((t[:, None] - t) / sigma).to(eps.players.dtype)
            # Restrict each row to this clip. Unit L2 norm gives variance one
            # even at either end, with no duplicated or wrapped noise.
            weights = normalize(torch.exp(-0.5 * lag.square()), p=2, dim=1)
            players = weights @ eps.players.flatten(1)
        return eps._replace(players=players.view_as(eps.players))

    def training_pair(self, x: Scene, eps: Scene, s: Tensor) -> tuple[Scene, Scene]:
        if self.method == "fm":
            velocity = combine(x, eps, torch.sub)
            state = combine(eps, velocity, lambda a, b: a + s * b)
            return state, x if self.predict_x0 else velocity
        if self.method == "diffusion":
            alpha = torch.sin(s * (math.pi / 2))
            sigma = torch.sin((1 - s) * (math.pi / 2))
            return combine(x, eps, lambda a, b: alpha * a + sigma * b), x
        return Scene(*(torch.zeros_like(v) for v in x)), x

    def estimate(self, state: Scene, output: Scene, s: Tensor) -> Scene:
        if self.method == "fm" and not self.predict_x0:
            return combine(state, output, lambda a, b: a + (1 - s) * b.float())
        return Scene(*(v.float() for v in output))

    def mse_weight(self, s: Tensor) -> Tensor | None:
        # Weight the clean residual directly, avoiding cancellation near s=1.
        return (1 - s).clamp_min(0.05).pow(-2) if self.predict_x0 else None

    def velocity(self, state: Scene, output: Scene, s: Tensor) -> Scene:
        """Euler samples only left endpoints s < 1. Do not clip the sampler."""
        if not self.predict_x0:
            return output
        return combine(state, output, lambda a, b: (b.float() - a) / (1 - s))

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
                velocity = self.velocity(state, output, s)
                state = combine(
                    state, velocity, lambda a, b: a + b.float() / self.steps
                )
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
