"""Full-vocabulary entropy from selected causal-model hidden states."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@torch.no_grad()  # type: ignore[untyped-decorator]
def full_vocab_entropy(
    hidden: Tensor,
    lm_head: nn.Linear,
    *,
    position_chunk_size: int,
    vocab_chunk_size: int,
) -> Tensor:
    """Return fp32 entropy in nats for each selected row of ``hidden``.

    The caller gathers the hidden states that predict the desired tokens. The
    linear head projects in its usual dtype. The softmax statistics use fp32,
    and the largest logits block has at most the two specified chunk sizes.
    """
    if hidden.ndim != 2 or hidden.size(1) != lm_head.in_features:
        raise ValueError(
            "Expected hidden states with shape [positions, head input size]"
        )
    if min(position_chunk_size, vocab_chunk_size, lm_head.out_features) < 1:
        raise ValueError("Chunk sizes and vocabulary size must be positive")

    output = hidden.new_empty(hidden.size(0), dtype=torch.float32)
    for start in range(0, hidden.size(0), position_chunk_size):
        end = min(start + position_chunk_size, hidden.size(0))
        states = hidden[start:end]
        mass = torch.zeros_like(output[start:end])
        moment = torch.zeros_like(mass)
        maximum = torch.full_like(mass, -torch.inf)
        for offset in range(0, lm_head.out_features, vocab_chunk_size):
            rows = slice(offset, offset + vocab_chunk_size)
            bias = None if lm_head.bias is None else lm_head.bias[rows]
            logits = F.linear(states, lm_head.weight[rows], bias).float()

            # Shift both accumulated statistics to the new maximum. Then
            # H = log(sum(exp(-gap))) + E[gap], where gap = maximum - logit.
            next_max = torch.maximum(maximum, logits.amax(dim=-1))
            center = next_max.masked_fill(next_max.isneginf(), 0)
            shift = center - maximum
            scale = (-shift).exp()
            gap = center[:, None] - logits
            weights = (-gap).exp()
            moment = (moment + mass * shift.masked_fill(shift.isposinf(), 0)) * scale
            moment += (weights * gap.masked_fill(gap.isposinf(), 0)).sum(dim=-1)
            mass = mass * scale + weights.sum(dim=-1)
            maximum = next_max
        output[start:end] = mass.log() + moment / mass

    if not torch.isfinite(output).all():
        raise ValueError(
            "Entropy requires a finite softmax distribution at every position"
        )
    return output
