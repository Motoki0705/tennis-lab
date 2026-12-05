"""Right-pad text sequences and preserve the order of their video payloads."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from src.tasks.event_vlm.sft.adapters import EncodedChat

_TEXT_KEYS = ("input_ids", "attention_mask", "mm_token_type_ids", "labels")
_VIDEO_KEYS = ("pixel_values_videos", "video_grid_thw")


class MicroBatch(NamedTuple):
    inputs: dict[str, Tensor]
    rows: Tensor
    positions: Tensor
    targets: Tensor
    examples: int
    tokens: int
    visual_tokens: int


def collate_chats(chats: list[EncodedChat], *, pad_token_id: int) -> MicroBatch:
    """Keep each example in its own sequence and gather only causal targets."""
    for chat in chats:
        if set(chat.batch) != {*_TEXT_KEYS, *_VIDEO_KEYS}:
            raise ValueError(
                f"Unexpected training video tensors for {chat.candidate_id}"
            )
        if any(chat.batch[key].shape != (1, chat.length) for key in _TEXT_KEYS):
            raise ValueError(f"Inconsistent text lengths for {chat.candidate_id}")
        labels = chat.batch["labels"][0]
        supervised = labels != -100
        if (
            supervised[0].item()
            or supervised.count_nonzero().item() != chat.tokens.output
            or chat.tokens.output == 0
            or not torch.equal(
                labels[supervised], chat.batch["input_ids"][0, supervised]
            )
        ):
            raise ValueError(f"Invalid supervised labels for {chat.candidate_id}")
    padding = {
        "input_ids": pad_token_id,
        "attention_mask": 0,
        "mm_token_type_ids": 0,
        "labels": -100,
    }
    padded = {
        key: pad_sequence(
            [chat.batch[key][0] for chat in chats],
            batch_first=True,
            padding_value=padding[key],
        )
        for key in _TEXT_KEYS
    }
    shifted = padded.pop("labels")[:, 1:]
    rows, positions = torch.where(shifted != -100)
    inputs = {
        **padded,
        **{key: torch.cat([chat.batch[key] for chat in chats]) for key in _VIDEO_KEYS},
    }
    return MicroBatch(
        inputs,
        rows,
        positions,
        shifted[rows, positions],
        len(chats),
        sum(chat.tokens.total for chat in chats),
        sum(chat.tokens.video for chat in chats),
    )


def micro_batches(
    order: Sequence[int],
    lengths: Sequence[int],
    examples_per_step: int,
    micro_batch: int,
) -> list[list[list[int]]]:
    """Group similar lengths within an update while preserving its example set."""
    groups = []
    for start in range(0, len(order), examples_per_step):
        step = list(order[start : start + examples_per_step])
        if micro_batch > 1:
            step.sort(key=lengths.__getitem__)
        groups.append(
            [
                step[offset : offset + micro_batch]
                for offset in range(0, len(step), micro_batch)
            ]
        )
    return groups
