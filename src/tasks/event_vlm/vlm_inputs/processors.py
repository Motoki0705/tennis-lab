"""Prepare the pinned event VLM inputs without loading model weights."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor

from ..contact_tool import (
    contact_assistant_turn,
    contact_template_options,
    render_contact_chat,
    thinking_template_options,
    verify_contact_target,
)
from ..schema import ContactLabel


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    revision: str
    trust_remote_code: bool = False
    onevision_video: bool = False
    native_chat_tokens: bool = False


MODEL_SPECS: Mapping[str, ModelSpec] = {
    "M1": ModelSpec(
        "lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct",
        "7509daa471d116370e36fba9e0c210eee6979a28",
        trust_remote_code=True,
        onevision_video=True,
    ),
    "M2": ModelSpec("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "M3": ModelSpec(
        "LiquidAI/LFM3-VL-2B",
        "23387beda43c60310348e83e25f78f33c3140d3a",
        trust_remote_code=True,
    ),
    "M4": ModelSpec("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"),
}
EVALUATION_MODEL_SPECS: Mapping[str, ModelSpec] = {
    **MODEL_SPECS,
    "M5": ModelSpec(
        "Qwen/Qwen4-35B-A3B",
        "c06f0c19d9411aba77f8d5948f69ae825c7161cb",
        trust_remote_code=True,
        native_chat_tokens=True,
    ),
}

_PROCESSOR_FILES = (
    "config.json",
    "generation_config.json",
    "chat_template.jinja",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "merges.txt",
    "vocab.json",
    "processing_llava_onevision2_5.py",
    "video_processing_llava_onevision2_5.py",
    "canvas_timestamp_schema.py",
    "codec_video_processing_llava_onevision2_5.py",
    "processing_lfm3_vl.py",
    "image_processing_lfm3_vl.py",
    "video_processing_lfm3_vl.py",
    "encoding_qwen4.py",
    "processing_qwen4.py",
    "tokenization_qwen4.py",
    "tiktoken.model",
)

_TURN_START = "<|im_start|>"


@dataclass(frozen=True)
class VideoFrames:
    """RGB uint8 frames and their indices on a constant-rate time base in Hz.

    Omit indices for an already uniform sequence. For a subsampled video, pass
    its source FPS and source indices relative to the start of the window.
    """

    frames: NDArray[np.uint8]
    fps: float
    frame_indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if (
            self.frames.ndim != 4
            or self.frames.shape[-1] != 3
            or min(self.frames.shape) == 0
            or self.frames.dtype != np.uint8
        ):
            raise ValueError("Video frames must be nonempty RGB uint8 [T, H, W, 3]")
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Video FPS must be positive and finite")
        if self.frame_indices is not None and (
            len(self.frame_indices) != len(self.frames)
            or self.frame_indices[0] < 0
            or any(a >= b for a, b in pairwise(self.frame_indices))
        ):
            raise ValueError("Expected a nonnegative, increasing index for each frame")

    @property
    def indices(self) -> tuple[int, ...]:
        return self.frame_indices or tuple(range(len(self.frames)))


@dataclass(frozen=True)
class TokenCounts:
    total_tokens: int
    image_tokens: int
    video_tokens: int

    @property
    def visual_tokens(self) -> int:
        return self.image_tokens + self.video_tokens


class VlmInputs:
    """Encode single examples with a processor and its checkpoint config."""

    def __init__(
        self,
        spec: ModelSpec,
        processor: Any,
        config: Mapping[str, Any],
        *,
        onevision_tool_template: str | None = None,
    ):
        self.spec = spec
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.onevision_tool_template = onevision_tool_template
        self.image_token_id = int(config["image_token_id"])
        self.video_token_id = int(config["video_token_id"])
        text_config = config["text_config"]
        self.context_length = int(text_config["max_position_embeddings"])
        self.document_eos_id = int(text_config["eos_token_id"])
        self._turn_start_id = int(self.tokenizer.convert_tokens_to_ids(_TURN_START))
        # The pinned tokenizers use their added IDs for model delimiters and
        # reserved slots. This includes thinking and tool tags in the chat
        # templates, even when the tokenizer wrapper leaves them unmarked.
        self._control_token_ids: frozenset[int] = frozenset(
            {
                *self.tokenizer.added_tokens_decoder,
                *self.tokenizer.all_special_ids,
                self._turn_start_id,
                self.tokenizer.eos_token_id,
                self.document_eos_id,
                self.image_token_id,
                self.video_token_id,
            }
        )

    def _reject_control_tokens(self, ids: Sequence[int], field: str) -> None:
        if controls := self._control_token_ids.intersection(ids):
            raise ValueError(
                f"{field} contains reserved control token IDs {sorted(controls)}"
            )

    def _encode_plain_text(self, text: str, field: str) -> list[int]:
        ids: list[int] = self.tokenizer.encode(
            text, add_special_tokens=False, truncation=False
        )
        if not text.strip() or not ids:
            raise ValueError(f"{field} must contain nonempty plain text")
        self._reject_control_tokens(ids, field)
        return ids

    def render_generation_prompt(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        enable_thinking: bool = False,
    ) -> str:
        """Render the checkpoint's generation prefix, including its reasoning mode."""
        options = (
            thinking_template_options(enable_thinking=enable_thinking)
            if self.spec.native_chat_tokens
            else {"enable_thinking": enable_thinking}
        )
        rendered: str = self.processor.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            **options,
        )
        return rendered

    def turn_end_token_id(self) -> int:
        """Read the assistant turn delimiter from the installed chat template."""
        probe = "Assistant turn delimiter probe"
        rendered: str = self.processor.apply_chat_template(
            [
                {"role": "user", "content": "User turn"},
                {"role": "assistant", "content": probe},
            ],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        _, found, suffix = rendered.partition(probe)
        marker = suffix.strip()
        ids: list[int] = self.tokenizer.encode(marker, add_special_tokens=False)
        if (
            not found
            or len(ids) != 1
            or self.tokenizer.convert_ids_to_tokens(ids[0]) != marker
        ):
            raise ValueError(
                "The chat template must define a single assistant turn-end token"
            )
        return ids[0]

    def encode_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        images: Sequence[Image.Image] = (),
        videos: Sequence[VideoFrames] = (),
        assistant_text: str | None = None,
        enable_thinking: bool = False,
    ) -> dict[str, Tensor]:
        """Encode a prompt or supervise its final assistant text and turn EOS.

        Pass type-only media items in messages and their decoded payloads in
        the same order. All earlier turns are part of the prompt. Supervised
        encoding uses the non-thinking prefix.
        """
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("A chat prompt must end with a user message")
        if images and videos and self.spec.onevision_video:
            raise ValueError("OneVision aliases videos to images; use one media type")
        if enable_thinking and assistant_text is not None:
            raise ValueError("Supervised chats require the non-thinking prefix")

        if self.spec.native_chat_tokens:
            assistant = None
            if assistant_text is not None:
                self._encode_plain_text(assistant_text, "Assistant answer")
                assistant = {"role": "assistant", "content": assistant_text}
            return self._encode_native_chat(
                messages,
                images=images,
                videos=videos,
                options=thinking_template_options(enable_thinking=enable_thinking),
                assistant=assistant,
            )

        prefix = self.render_generation_prompt(
            messages,
            enable_thinking=enable_thinking,
        )
        rendered = prefix
        if assistant_text is not None:
            self._encode_plain_text(assistant_text, "Assistant answer")
            rendered = self.processor.apply_chat_template(
                [*messages, {"role": "assistant", "content": assistant_text}],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            target = assistant_text + self.tokenizer.eos_token
            if rendered not in (prefix + target, prefix + target + "\n"):
                raise ValueError(
                    "The chat template changed the prompt or assistant answer"
                )

        batch = self._encode_rendered(rendered, images=images, videos=videos)
        if assistant_text is not None:
            batch["labels"] = self._assistant_labels(
                rendered, len(prefix), len(prefix) + len(target), batch["input_ids"]
            )
        return batch

    def encode_contact_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        videos: Sequence[VideoFrames] = (),
        label: ContactLabel | None = None,
        enable_thinking: bool = False,
        reasoning: str | None = None,
    ) -> dict[str, Tensor]:
        """Encode the contact prompt or supervise its tool call and turn end."""
        if self.spec.onevision_video and self.onevision_tool_template is None:
            raise ValueError(
                "Load the OneVision Qwen3.5 tool template with contact_tool=True"
            )
        if reasoning:
            self._encode_plain_text(reasoning, "Assistant reasoning")
        if self.spec.native_chat_tokens:
            assistant = contact_assistant_turn(
                messages,
                label=label,
                enable_thinking=enable_thinking,
                reasoning=reasoning,
            )
            return self._encode_native_chat(
                messages,
                images=(),
                videos=videos,
                options=contact_template_options(enable_thinking=enable_thinking),
                assistant=assistant,
                label=label,
            )
        rendered = render_contact_chat(
            self.processor.apply_chat_template,
            messages,
            label=label,
            enable_thinking=enable_thinking,
            reasoning=reasoning,
            onevision_tool_template=self.onevision_tool_template,
        )
        batch = self._encode_rendered(rendered.transcript, images=(), videos=videos)
        if rendered.target_end is not None:
            batch["labels"] = self._assistant_labels(
                rendered.transcript,
                len(rendered.prompt),
                rendered.target_end,
                batch["input_ids"],
                contact_prompt=rendered.prompt,
            )
        return batch

    def _encode_native_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        images: Sequence[Image.Image],
        videos: Sequence[VideoFrames],
        options: dict[str, Any],
        assistant: dict[str, Any] | None,
        label: ContactLabel | None = None,
    ) -> dict[str, Tensor]:
        # Qwen4 encodes text and protocol segments separately. Re-encoding
        # the rendered string changes token IDs and can turn literal tags
        # in the question into protocol delimiters.
        prompt: list[int] = self.processor.apply_chat_template(
            list(messages), tokenize=True, add_generation_prompt=True, **options
        )
        ids = prompt
        if assistant is not None:
            ids = self.processor.apply_chat_template(
                [*messages, assistant],
                tokenize=True,
                add_generation_prompt=False,
                **options,
            )
            if ids[: len(prompt)] != prompt:
                raise ValueError(
                    "Qwen4 supervision changed the generation prompt tokens"
                )

        media = self._media_inputs(images, videos)
        batch: dict[str, Tensor] = dict(
            self.processor(input_ids=ids, return_tensors="pt", **media)
        )
        batch.pop("video_metadata", None)
        if assistant is None:
            return batch

        input_ids = batch["input_ids"]
        suffix = ids[len(prompt) :]
        start = input_ids.size(1) - len(suffix)
        if start < len(prompt) or input_ids[0, start:].tolist() != suffix:
            raise ValueError("Qwen4 media processing changed the assistant target")
        eos = self.tokenizer.eos_token_id
        if suffix.count(eos) != 1:
            raise ValueError("Expected one Qwen4 assistant turn-end token")
        end = suffix.index(eos) + 1
        if self.tokenizer.decode(suffix[end:]).strip():
            raise ValueError("Unexpected tokens after the Qwen4 assistant turn")
        if label is not None:
            verify_contact_target(
                self.tokenizer.decode(suffix[:end]),
                label,
                enable_thinking=options["enable_thinking"],
            )
        elif self.tokenizer.decode(suffix[: end - 1]) != assistant["content"]:
            raise ValueError("The Qwen4 template changed the assistant answer")

        labels = torch.full_like(input_ids, -100)
        labels[:, start : start + end] = input_ids[:, start : start + end]
        batch["labels"] = labels
        return batch

    def _encode_rendered(
        self,
        rendered: str,
        *,
        images: Sequence[Image.Image],
        videos: Sequence[VideoFrames],
    ) -> dict[str, Tensor]:
        for name, payload, token_id in (
            ("image", images, self.image_token_id),
            ("video", videos, self.video_token_id),
        ):
            marker = self.tokenizer.convert_ids_to_tokens(token_id)
            if rendered.count(marker) != len(payload):
                raise ValueError(f"Chat {name} placeholders do not match media inputs")
        return dict(
            self.processor(
                text=rendered,
                add_special_tokens=False,
                return_tensors="pt",
                **self._media_inputs(images, videos),
            )
        )

    def _media_inputs(
        self, images: Sequence[Image.Image], videos: Sequence[VideoFrames]
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if images:
            kwargs["images"] = list(images)
        if videos and self.spec.onevision_video:
            kwargs["videos"] = [
                {
                    "frames": list(video.frames),
                    "frame_indices": video.indices,
                    "timestamps": [index / video.fps for index in video.indices],
                }
                for video in videos
            ]
        elif videos:
            kwargs.update(
                videos=[video.frames for video in videos],
                video_metadata=[
                    {
                        "fps": video.fps,
                        "total_num_frames": video.indices[-1] + 1,
                        "frames_indices": list(video.indices),
                    }
                    for video in videos
                ],
                do_sample_frames=False,
            )
        return kwargs

    def _assistant_labels(
        self,
        rendered: str,
        start: int,
        end: int,
        input_ids: Tensor,
        *,
        contact_prompt: str | None = None,
    ) -> Tensor:
        # Media expansion affects earlier turns. Anchor to the final ChatML
        # turn and check its entire token sequence against the actual processor.
        plain = self.tokenizer(
            rendered, add_special_tokens=False, return_offsets_mapping=True
        )
        plain_ids: list[int] = plain["input_ids"]
        turn_id = self._turn_start_id
        turns = [index for index, token in enumerate(plain_ids) if token == turn_id]
        if not turns or input_ids.ndim != 2 or input_ids.size(0) != 1:
            raise ValueError("Expected one encoded ChatML conversation")
        tail = plain_ids[turns[-1] :]
        actual_ids = input_ids[0].tolist()
        shift = len(actual_ids) - len(plain_ids)
        if (
            shift < 0
            or actual_ids.count(turn_id) != len(turns)
            or actual_ids[-len(tail) :] != tail
        ):
            raise ValueError("Processor changed the assistant turn token boundaries")

        offsets = plain["offset_mapping"]
        target = [i for i, (lo, hi) in enumerate(offsets) if start <= lo < hi <= end]
        if (
            not target
            or offsets[target[0]][0] != start
            or offsets[target[-1]][1] != end
            or len(target) != target[-1] - target[0] + 1
        ):
            raise ValueError("A token crosses the assistant answer boundary")
        first, stop = target[0], target[-1] + 1
        supervised = plain_ids[first:stop]
        if supervised[-1] != self.tokenizer.eos_token_id:
            raise ValueError("Expected the assistant turn to end with chat EOS")
        if contact_prompt is None:
            self._reject_control_tokens(supervised[:-1], "Assistant answer")
        elif plain_ids[:first] != self.tokenizer.encode(
            contact_prompt, add_special_tokens=False
        ):
            raise ValueError(
                "Contact tool training changed the generation prompt tokens"
            )
        labels = torch.full_like(input_ids, -100)
        label_slice = slice(first + shift, stop + shift)
        labels[:, label_slice] = input_ids[:, label_slice]
        return labels

    def count_tokens(self, batch: Mapping[str, Tensor]) -> TokenCounts:
        """Count visual placeholders in the final ids and verify patch accounting."""
        input_ids = batch["input_ids"]
        if input_ids.ndim != 2 or input_ids.size(0) != 1:
            raise ValueError("Expected one unpadded encoded example")
        counts = []
        for modality, token_id in (
            ("image", self.image_token_id),
            ("video", self.video_token_id),
        ):
            grid = batch.get(f"{modality}_grid_thw")
            actual = int((input_ids == token_id).sum().item())
            expected = 0
            if grid is not None:
                merge = getattr(self.processor, f"{modality}_processor").merge_size
                expected = int((grid.prod(dim=-1) // (merge**2)).sum().item())
            if actual != expected:
                raise ValueError(
                    f"{modality} placeholder count {actual} disagrees with grid {expected}"
                )
            counts.append(actual)
        return TokenCounts(input_ids.size(1), *counts)

    def encode_document(self, text: str) -> list[int]:
        """Encode a raw CPT document and append its checkpoint text EOS once."""
        ids = self._encode_plain_text(text, "CPT document")
        return [*ids, self.document_eos_id]


def load_inputs(
    model: str,
    *,
    cache_dir: Path,
    local_files_only: bool = True,
    contact_tool: bool = False,
) -> VlmInputs:
    """Load tokenizer and processor at the pinned Hub revision.

    Set local_files_only=False to fetch the allowlisted assets on first use.
    Custom processor code is loaded from the pinned local snapshots.
    """
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor

    spec = EVALUATION_MODEL_SPECS[model]
    snapshot = Path(
        snapshot_download(
            spec.repo_id,
            revision=spec.revision,
            cache_dir=cache_dir,
            allow_patterns=_PROCESSOR_FILES,
            local_files_only=local_files_only,
            token=False,
        )
    )
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    processor = AutoProcessor.from_pretrained(
        snapshot, trust_remote_code=spec.trust_remote_code, local_files_only=True
    )
    onevision_tool_template = None
    if contact_tool and model == "M1":
        qwen = MODEL_SPECS["M2"]
        qwen_snapshot = snapshot_download(
            qwen.repo_id,
            revision=qwen.revision,
            cache_dir=cache_dir,
            allow_patterns=("chat_template.jinja",),
            local_files_only=local_files_only,
            token=False,
        )
        onevision_tool_template = (
            Path(qwen_snapshot) / "chat_template.jinja"
        ).read_text(encoding="utf-8")
    return VlmInputs(
        spec, processor, config, onevision_tool_template=onevision_tool_template
    )
