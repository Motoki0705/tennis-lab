"""Encode shared chats with the pinned model processors and preserve pack boundaries."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from src.tasks.event_vlm.camera_layout import VideoLayout, compose_multiview_frame
from src.tasks.event_vlm.inputs import iter_model_frames
from src.tasks.event_vlm.schema import ContactLabel, PresentationClock, SourceClock
from src.tasks.event_vlm.vlm_inputs import VideoFrames, VlmInputs, load_inputs

from .chat import Chat


def pack_video_frames(
    images: Iterable[tuple[Image.Image, ...]],
    clock: SourceClock,
    source_frames: tuple[int, ...],
    layout: VideoLayout,
) -> tuple[VideoFrames, ...]:
    first = source_frames[0]
    if isinstance(clock, PresentationClock):
        # The processor computes indices / fps. Use the native tick grid for
        # irregular video so this quotient remains the actual presentation time.
        origin = clock.pts(first)
        indices = tuple(clock.pts(frame) - origin for frame in source_frames)
        rate = 1 / Fraction(*clock.time_base)
    else:
        indices = tuple(frame - first for frame in source_frames)
        rate = 1 / clock.period
    composed_frames = [compose_multiview_frame(frame, layout) for frame in images]
    if len(composed_frames) != len(source_frames):
        raise ValueError("Decoded frames and the input plan differ in length")
    return tuple(
        VideoFrames(np.stack(view), fps=float(rate), frame_indices=indices)
        for view in zip(*composed_frames, strict=True)
    )


def video_payloads(chat: Chat, media_root: Path) -> tuple[VideoFrames, ...]:
    plan = chat.plan
    return pack_video_frames(
        (frame.images for frame in iter_model_frames(plan, media_root)),
        plan.views[0].source_clock,
        plan.source_frames,
        chat.layout,
    )


class SequenceTooLong(ValueError):
    """An encoded sequence requires a larger budget."""


@dataclass(frozen=True)
class ChatTokens:
    total: int
    image: int
    video: int
    text: int
    output: int


@dataclass(frozen=True)
class EncodedChat:
    candidate_id: str
    model_revision: str
    model_context: int
    batch: dict[str, Tensor]
    tokens: ChatTokens

    @property
    def length(self) -> int:
        return self.tokens.total


class ModelAdapter:
    """Use the model's own chat template and video processor from #3134."""

    def __init__(self, inputs: VlmInputs):
        self.inputs = inputs

    @classmethod
    def load(
        cls, model: str, cache_dir: Path, *, contact_tool: bool = False
    ) -> ModelAdapter:
        return cls(load_inputs(model, cache_dir=cache_dir, contact_tool=contact_tool))

    def encode(
        self,
        chat: Chat,
        media_root: Path,
        *,
        max_length: int | None = None,
        enable_thinking: bool = False,
        contact_tool: bool = False,
        reasoning: str | None = None,
    ) -> EncodedChat:
        return self.encode_payloads(
            chat,
            video_payloads(chat, media_root),
            max_length=max_length,
            enable_thinking=enable_thinking,
            contact_tool=contact_tool,
            reasoning=reasoning,
        )

    def encode_payloads(
        self,
        chat: Chat,
        videos: Sequence[VideoFrames],
        *,
        max_length: int | None = None,
        enable_thinking: bool = False,
        contact_tool: bool = False,
        reasoning: str | None = None,
    ) -> EncodedChat:
        limit = self.inputs.context_length if max_length is None else max_length
        if not 1 <= limit <= self.inputs.context_length:
            raise ValueError("Token budget must be within the model context length")
        if contact_tool:
            label = (
                ContactLabel.model_validate_json(chat.assistant_text)
                if chat.assistant_text is not None
                else None
            )
            batch = self.inputs.encode_contact_chat(
                chat.messages(),
                videos=videos,
                label=label,
                enable_thinking=enable_thinking,
                reasoning=reasoning,
            )
        else:
            if reasoning is not None:
                raise ValueError("Explicit reasoning requires a contact tool chat")
            batch = self.inputs.encode_chat(
                chat.messages(),
                videos=videos,
                assistant_text=chat.assistant_text,
                enable_thinking=enable_thinking,
            )
        counts = self.inputs.count_tokens(batch)
        if counts.total_tokens > limit:
            raise SequenceTooLong(
                f"{chat.plan.window.candidate_id} requires {counts.total_tokens} "
                f"tokens, budget is {limit}"
            )
        labels = batch.get("labels")
        supervised = 0 if labels is None else int((labels != -100).sum().item())
        return EncodedChat(
            candidate_id=chat.plan.window.candidate_id,
            model_revision=self.inputs.spec.revision,
            model_context=self.inputs.context_length,
            batch=batch,
            tokens=ChatTokens(
                counts.total_tokens,
                counts.image_tokens,
                counts.video_tokens,
                counts.total_tokens - counts.visual_tokens - supervised,
                supervised,
            ),
        )


@dataclass(frozen=True)
class PackedChats:
    """A token pack with ordered media batches and explicit attention boundaries."""

    examples: tuple[EncodedChat, ...]
    input_ids: Tensor
    labels: Tensor
    boundaries: tuple[int, ...]

    def causal_mask(self) -> Tensor:
        """True entries identify earlier tokens in the same example."""
        lengths = torch.tensor(
            [example.length for example in self.examples], device=self.input_ids.device
        )
        segments = torch.arange(len(lengths), device=lengths.device).repeat_interleave(
            lengths, output_size=self.input_ids.numel()
        )
        return (segments[:, None] == segments[None, :]).tril()


def _pack(examples: list[EncodedChat]) -> PackedChats:
    return PackedChats(
        tuple(examples),
        torch.cat([example.batch["input_ids"][0] for example in examples]),
        torch.cat([example.batch["labels"][0] for example in examples]),
        (0, *accumulate(example.length for example in examples)),
    )


def pack_chats(
    examples: Iterable[EncodedChat], *, max_length: int
) -> Iterable[PackedChats]:
    """Pack in input order. A later collator can build model-specific position IDs."""
    if max_length < 1:
        raise ValueError("Packing needs a positive token budget")
    pending: list[EncodedChat] = []
    length = 0
    revision = None
    for example in examples:
        if "labels" not in example.batch:
            raise ValueError("Packing requires supervised training chats")
        if max_length > example.model_context:
            raise ValueError("Packing budget exceeds the model context length")
        if example.length > max_length:
            raise SequenceTooLong(
                f"{example.candidate_id} cannot fit a pack of {max_length}"
            )
        if revision is not None and example.model_revision != revision:
            raise ValueError("A pack stream must use one model revision")
        revision = example.model_revision
        if length + example.length > max_length:
            yield _pack(pending)
            pending = []
            length = 0
        pending.append(example)
        length += example.length
    if pending:
        yield _pack(pending)
