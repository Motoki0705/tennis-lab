"""Muon for the matrices inside the blocks, AdamW for everything else, and the averages.

``match_rms_adamw`` is the form of Moonlight (arXiv:2502.16982v1): the step of a matrix is
scaled by 0.2 sqrt(max(rows, columns)), so that it is as large as one of AdamW and both
share the learning rate and the weight decay.

The weights that only a drawing reaches have no gradient after an update without one. Both
optimizers then leave these weights and their own state alone. A gradient of zero would
not do: Muon makes every step equally large, so its momentum alone would move them.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch
from torch import Tensor, nn
from torch.optim.swa_utils import get_ema_multi_avg_fn

from .config import Config
from .network import Attention, SceneNetwork, SwiGLU


def factor(cfg: Config, done: int) -> float:
    """Of the learning rate, for the update after ``done`` updates."""
    step = done + 1
    if step <= cfg.warmup_updates:
        return float(step / cfg.warmup_updates)
    if step >= cfg.total:
        return 0.0
    progress = (step - cfg.warmup_updates) / (cfg.total - cfg.warmup_updates)
    return float(0.5 * (1 + math.cos(math.pi * progress)))


def split(network: SceneNetwork) -> dict[str, dict[str, nn.Parameter]]:
    """Every parameter once: ``muon``, ``adamw`` with weight decay, and without it."""
    inside = {
        f"{name}.{key}"
        for name, module in network.layers.named_modules(prefix="layers")
        if isinstance(module, Attention | SwiGLU)
        for key, value in module.named_parameters()
        if value.ndim == 2
    }
    groups: dict[str, dict[str, nn.Parameter]] = dict(muon={}, decay={}, plain={})
    embeddings = {"kind", "side", "partner"}
    for name, value in network.named_parameters():
        decays = value.ndim == 2 and name not in embeddings
        group = "muon" if name in inside else "decay" if decays else "plain"
        groups[group][name] = value
    return groups


class Optimizer:
    def __init__(self, network: SceneNetwork):
        cfg = self.cfg = network.cfg
        self.groups = split(network)
        muon, decay, plain = (list(g.values()) for g in self.groups.values())
        self.muon = torch.optim.Muon(
            muon,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            adjust_lr_fn="match_rms_adamw",
        )
        self.adamw = torch.optim.AdamW(
            [
                dict(params=decay, weight_decay=cfg.weight_decay),
                dict(params=plain, weight_decay=0.0),
            ],
            lr=cfg.learning_rate,
        )
        self.parameters = [*muon, *decay, *plain]

    def zero_grad(self) -> None:
        self.muon.zero_grad(set_to_none=True)
        self.adamw.zero_grad(set_to_none=True)

    def step(self, done: int) -> tuple[float, float]:
        """The update after ``done`` ones. Its learning rate and the norm before the clip."""
        norm = torch.nn.utils.clip_grad_norm_(
            self.parameters, self.cfg.clip_norm, error_if_nonfinite=True
        )
        rate = self.cfg.learning_rate * factor(self.cfg, done)
        for optimizer in (self.muon, self.adamw):
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.step()
        return rate, float(norm)

    def state_dict(self) -> dict[str, object]:
        return dict(muon=self.muon.state_dict(), adamw=self.adamw.state_dict())

    def load_state_dict(self, saved: dict[str, dict[str, object]]) -> None:
        self.muon.load_state_dict(saved["muon"])
        self.adamw.load_state_dict(saved["adamw"])


class Averages:
    """Exponential moving averages of the weights, one for every decay."""

    def __init__(self, network: SceneNetwork):
        self.live = dict(network.named_parameters())
        self.copies = {
            str(decay): {k: v.detach().clone() for k, v in self.live.items()}
            for decay in network.cfg.ema_decays
        }
        self._update = {name: get_ema_multi_avg_fn(float(name)) for name in self.copies}

    def step(self) -> None:
        live = [v.detach() for v in self.live.values()]
        with torch.no_grad():
            for name, copy in self.copies.items():
                self._update[name](list(copy.values()), live, None)

    def state_dict(self) -> dict[str, dict[str, Tensor]]:
        return self.copies

    def load_state_dict(self, saved: dict[str, dict[str, Tensor]]) -> None:
        if saved.keys() != self.copies.keys():
            raise ValueError("Averages with other decays")
        for name, copy in self.copies.items():
            if saved[name].keys() != copy.keys():
                raise ValueError("Averages of other weights")
            for key, value in copy.items():
                value.copy_(saved[name][key])


def without_gradient(network: SceneNetwork) -> Iterator[str]:
    """What an update has not reached."""
    return (n for n, p in network.named_parameters() if p.grad is None)
