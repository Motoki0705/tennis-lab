"""Teacher-forced M2 token entropy over saved completion token IDs."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from typing import Any

import torch
from torch import Tensor

from src.utils.token_entropy import full_vocab_entropy

from .records import EntropySlice, token_ids_sha256

DIRECT_ATOL_NATS = 1e-3


def verify_prompt_tokens(
    prompt: Mapping[str, Tensor], *, count: int, sha256: str
) -> None:
    ids = prompt["input_ids"]
    mask = prompt["attention_mask"]
    if (
        ids.ndim != 2
        or ids.size(0) != 1
        or ids.size(1) == 0
        or mask.shape != ids.shape
        or not mask.eq(1).all()
    ):
        raise ValueError("Expected a single unpadded prompt")
    actual_sha256 = token_ids_sha256(ids[0].tolist())
    if (ids.size(1), actual_sha256) != (count, sha256):
        raise ValueError(
            f"Prompt token IDs do not match generation: expected {count} / {sha256}, "
            f"got {ids.size(1)} / {actual_sha256}"
        )


@torch.no_grad()  # type: ignore[untyped-decorator]
def completion_hidden_states(
    model: Any,
    prompt: Mapping[str, Tensor],
    completions: Sequence[Sequence[int]],
) -> Iterator[Tensor]:
    """Yield only the states predicting completions, sharing one M2 prefill.

    The caller verifies the unpadded prompt before forwarding it. Qwen's
    attention and linear recurrent states mutate during suffix forwards, so
    each branch receives its own copy of the cache. With no padding, the HF
    model uses cache length and the multimodal RoPE delta for suffix positions.
    """
    prefix = model.model(**prompt, use_cache=True)
    past = prefix.past_key_values
    if past is None:
        raise RuntimeError("M2 did not return a prompt cache")
    first = prefix.last_hidden_state[0, -1:].clone()
    del prefix
    for token_ids in completions:
        if len(token_ids) <= 1:
            yield first[: len(token_ids)]
            continue
        suffix = torch.tensor([token_ids[:-1]], dtype=torch.long, device=first.device)
        branch = model.model(
            input_ids=suffix, past_key_values=deepcopy(past), use_cache=True
        )
        hidden = torch.cat((first, branch.last_hidden_state[0]))
        del branch
        yield hidden


def _stats(values: Sequence[float]) -> EntropySlice:
    total = math.fsum(values)
    count = len(values)
    return EntropySlice(
        token_count=count, sum_nats=total, mean_nats=total / count if count else None
    )


def summarize_completion(
    token_ids: Sequence[int],
    entropy: Sequence[float],
    *,
    think_end_token_id: int,
    enable_thinking: bool,
) -> tuple[EntropySlice, EntropySlice, EntropySlice]:
    """Split on the first closing think token, which belongs to reasoning.

    EOS and other stop tokens that were returned by generation count in their
    span. No tokens are inferred from decoded text or appended to the record.
    """
    if len(token_ids) != len(entropy):
        raise ValueError("Expected one entropy value per saved completion token")
    boundary = 0
    if enable_thinking:
        boundary = next(
            (
                index + 1
                for index, token in enumerate(token_ids)
                if token == think_end_token_id
            ),
            len(token_ids),
        )
    return _stats(entropy), _stats(entropy[:boundary]), _stats(entropy[boundary:])


@torch.no_grad()  # type: ignore[untyped-decorator]
def completion_entropies(
    model: Any,
    prompt: Mapping[str, Tensor],
    completions: Sequence[Sequence[int]],
    *,
    position_chunk_size: int,
    vocab_chunk_size: int,
    verify_direct_index: int | None,
) -> Iterator[tuple[list[float], float | None]]:
    """Project the causal output positions and optionally check a dense reference."""
    if any(
        token >= model.lm_head.out_features
        for tokens in completions
        for token in tokens
    ):
        raise ValueError("Completion token ID falls outside the model vocabulary")
    for index, hidden in enumerate(
        completion_hidden_states(model, prompt, completions)
    ):
        entropy = full_vocab_entropy(
            hidden,
            model.lm_head,
            position_chunk_size=position_chunk_size,
            vocab_chunk_size=vocab_chunk_size,
        )
        max_error = None
        if index == verify_direct_index:
            probabilities = model.lm_head(hidden).float().softmax(dim=-1)
            direct = torch.special.entr(probabilities).sum(dim=-1)
            max_error = (
                (entropy - direct).abs().amax().item() if hidden.size(0) else 0.0
            )
            if not max_error <= DIRECT_ATOL_NATS:
                raise ValueError(
                    f"Chunked entropy differs from direct softmax by {max_error:.6g} nats"
                )
        yield entropy.tolist(), max_error
