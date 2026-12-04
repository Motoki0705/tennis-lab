"""Render A1 supervision using the cached video grids and the pinned tokenizer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import torch
from torch import Tensor
from transformers.video_utils import VideoMetadata

from src.tasks.event_vlm.contact_tool import render_contact_chat
from src.tasks.event_vlm.schema import PresentationClock
from src.tasks.event_vlm.sft.adapters import ChatTokens, SequenceTooLong
from src.tasks.event_vlm.sft.chat import Chat, Example
from src.tasks.event_vlm.vlm_inputs import VlmInputs

AnswerFormat = Literal["json", "tool_call"]


@dataclass(frozen=True)
class RenderedChat:
    """The model template's full output with the supervised span delineated."""

    prompt: str
    target: str
    suffix: str


ChatRenderer = Callable[[Example, Chat, VlmInputs], RenderedChat]


def render_json_chat(_row: Example, chat: Chat, inputs: VlmInputs) -> RenderedChat:
    """Use the existing non-thinking JSON chat for throughput measurements."""
    if chat.assistant_text is None:
        raise ValueError("A1 training requires an assistant target")
    messages = chat.messages()
    template = inputs.processor.apply_chat_template
    prompt: str = template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    target = chat.assistant_text + inputs.tokenizer.eos_token
    completed: str = template(
        [*messages, {"role": "assistant", "content": chat.assistant_text}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    if completed not in (prompt + target, prompt + target + "\n"):
        raise ValueError("The template changed the JSON chat prompt or answer")
    return RenderedChat(prompt, target, completed[len(prompt) + len(target) :])


def render_tool_chat(row: Example, chat: Chat, inputs: VlmInputs) -> RenderedChat:
    """Use the shared non-thinking contact-chat template for A1 supervision."""
    rendered = render_contact_chat(
        inputs.processor.apply_chat_template,
        chat.messages(),
        label=row.label,
        enable_thinking=False,
    )
    end = rendered.target_end
    if end is None:
        raise ValueError("The contact chat is missing its supervised turn")
    start = len(rendered.prompt)
    return RenderedChat(
        rendered.prompt, rendered.transcript[start:end], rendered.transcript[end:]
    )


def _video_metadata(chat: Chat) -> VideoMetadata:
    # Match video_payloads' relative frame indices, including native PTS ticks.
    # Qwen averages adjacent frame timestamps before formatting them in the prompt.
    plan = chat.plan
    clock = plan.views[0].source_clock
    first = plan.source_frames[0]
    if isinstance(clock, PresentationClock):
        origin = clock.pts(first)
        indices = [clock.pts(frame) - origin for frame in plan.source_frames]
        fps = 1 / Fraction(*clock.time_base)
    else:
        indices = [frame - first for frame in plan.source_frames]
        fps = Fraction(*plan.window.original_fps)
    return VideoMetadata(
        total_num_frames=indices[-1] + 1, fps=float(fps), frames_indices=indices
    )


def encode_text(
    rendered: RenderedChat,
    chat: Chat,
    inputs: VlmInputs,
    grid: Tensor,
    max_length: int,
) -> tuple[dict[str, Tensor], ChatTokens]:
    processor, tokenizer = inputs.processor, inputs.tokenizer
    views = len(chat.plan.views)
    if (
        grid.shape != (views, 3)
        or rendered.prompt.count(processor.video_token) != views
    ):
        raise ValueError("Chat video placeholders must match the cached grid and views")

    video_inputs = {
        "video_grid_thw": grid,
        "video_metadata": [_video_metadata(chat) for _ in range(views)],
    }
    replacements = [
        processor.replace_video_token(video_inputs, i) for i in range(views)
    ]
    (prefix,), _ = processor.get_text_with_replacements(
        [rendered.prompt], videos_replacements=replacements
    )
    plain = tokenizer(
        prefix + rendered.target + rendered.suffix,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    ids: list[int] = plain["input_ids"]
    offsets: list[tuple[int, int]] = plain["offset_mapping"]
    start, end = len(prefix), len(prefix) + len(rendered.target)
    target = [i for i, (lo, hi) in enumerate(offsets) if start <= lo < hi <= end]
    if (
        not target
        or offsets[target[0]][0] != start
        or offsets[target[-1]][1] != end
        or len(target) != target[-1] - target[0] + 1
    ):
        raise ValueError("A token crosses the assistant answer boundary")
    first, stop = target[0], target[-1] + 1
    supervised = ids[first:stop]
    if (
        len(supervised) < 2
        or supervised[-1] != tokenizer.eos_token_id
        or tokenizer.eos_token_id in supervised[:-1]
        or tokenizer.convert_tokens_to_ids("<|im_start|>") in supervised
        or rendered.suffix.strip()
    ):
        raise ValueError("Expected a single assistant answer ending in chat EOS")

    if len(ids) > max_length:
        raise SequenceTooLong(
            f"{chat.plan.window.candidate_id} requires {len(ids)} tokens, "
            f"budget is {max_length}"
        )
    batch = {
        "input_ids": torch.tensor([ids]),
        "attention_mask": torch.tensor([plain["attention_mask"]]),
        "mm_token_type_ids": torch.tensor(processor.create_mm_token_type_ids([ids])),
        "labels": torch.tensor(
            [[-100] * first + supervised + [-100] * (len(ids) - stop)]
        ),
    }
    counts = inputs.count_tokens({**batch, "video_grid_thw": grid})
    return batch, ChatTokens(
        counts.total_tokens,
        counts.image_tokens,
        counts.video_tokens,
        counts.total_tokens - counts.visual_tokens - len(supervised),
        len(supervised),
    )
