"""Finite differences of standardized player residuals, within valid runs only."""

from collections.abc import Iterable, Iterator

import torch
from torch import Tensor
from torch.nn import functional as F

GROUPS = {"pelvis": slice(0, 3), "root": slice(3, 9), "body": slice(9, 135)}


def differences(values: Tensor, valid: Tensor) -> Iterator[tuple[Tensor, Tensor]]:
    for _ in range(2):
        values = values[1:] - values[:-1]
        valid = valid[1:] & valid[:-1]
        yield values, valid


def train_rms(samples: Iterable[tuple[Tensor, Tensor]]) -> Tensor:
    """Population RMS, pooled by component count over separate training clips."""
    squares = torch.zeros((2, 3), dtype=torch.float64)
    counts = torch.zeros_like(squares)
    for players, weights in samples:
        for order, (delta, mask) in enumerate(
            differences(players.double(), weights.bool())
        ):
            observed = delta[mask]
            for j, group in enumerate(GROUPS.values()):
                block = observed[:, group]
                squares[order, j] += block.square().sum()
                counts[order, j] += block.numel()
    if (counts == 0).any():
        raise ValueError("Temporal RMS requires valid consecutive train triples")
    return (squares / counts).sqrt().clamp_min(1e-6).float()


def temporal_loss(error: Tensor, weights: Tensor, rms: Tensor) -> dict[str, Tensor]:
    terms = {}
    for order, (delta, valid) in enumerate(differences(error, weights.bool())):
        for j, (name, group) in enumerate(GROUPS.items()):
            scaled = (
                torch.where(valid[..., None], delta[..., group], 0.0) / rms[order, j]
            )
            loss = F.huber_loss(
                scaled, torch.zeros_like(scaled), reduction="none", delta=1.0
            )
            terms[f"delta{order + 1}_{name}"] = loss.mean(
                -1
            ).sum() / valid.sum().clamp_min(1)
    return terms
