"""Shared vLLM request construction for GRPO and readiness evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from src.tasks.event_vlm.contact_tool import contact_template_options
from src.tasks.event_vlm.db_qa.schema import QaRecord
from src.tasks.event_vlm.evaluation.vllm_video import VIDEO_LOADER, user_video_messages
from src.tasks.event_vlm.sft.chat import Chat
from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS, VideoFrames

from .config import GrpoConfig

ROLLOUT_CHAT_KWARGS = {
    "use_tqdm": False,
    "chat_template_content_format": "auto",
    "add_generation_prompt": True,
    "continue_final_message": False,
}


@dataclass(frozen=True)
class RolloutSampling:
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float
    max_tokens: int

    @classmethod
    def from_config(cls, config: GrpoConfig) -> RolloutSampling:
        return cls(
            config.temperature,
            config.top_p,
            config.top_k,
            config.repetition_penalty,
            config.max_new_tokens,
        )

    def kwargs(self, *, n: int, seed: int) -> dict[str, Any]:
        # Spell out the effective rollout defaults. EOS still comes from the
        # pinned tokenizer and model generation config.
        return {
            "n": n,
            "seed": seed,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": 0.0,
            "repetition_penalty": self.repetition_penalty,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "min_tokens": 0,
            "max_tokens": self.max_tokens,
            "ignore_eos": False,
            "stop": [],
            "stop_token_ids": [],
            "include_stop_str_in_output": False,
            "detokenize": True,
            "skip_special_tokens": False,
            "spaces_between_special_tokens": True,
            "structured_outputs": None,
            "allowed_token_ids": None,
            "logit_bias": None,
            "bad_words": None,
        }


def rollout_llm_kwargs(
    model: str,
    source: Path,
    snapshot: Path,
    *,
    max_length: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
) -> dict[str, Any]:
    return {
        "model": str(source),
        "tokenizer": str(snapshot),
        "trust_remote_code": EVALUATION_MODEL_SPECS[model].trust_remote_code,
        "dtype": "bfloat16",
        "generation_config": "auto",
        "max_model_len": max_length,
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": max_num_batched_tokens,
        "limit_mm_per_prompt": {"image": 0, "video": 2},
        "enable_prefix_caching": True,
        "enable_chunked_prefill": True,
        "mm_processor_cache_gb": 0,
        "media_io_kwargs": {"video": {"video_backend": VIDEO_LOADER, "num_frames": -1}},
    }


def uses_contact_tool(content: Chat | QaRecord) -> bool:
    return isinstance(content, Chat) or content.answer.answer_type == "contact_a1"


def rollout_template_options(
    *,
    model: str,
    enable_thinking: bool,
    use_tool: bool,
    contact_template: str,
) -> dict[str, Any]:
    options: dict[str, Any] = {
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if use_tool:
        options.update(
            tools=contact_template_options(
                enable_thinking=enable_thinking, model=model
            )["tools"],
            chat_template=contact_template,
        )
    return options


def rollout_messages(
    content: Chat | QaRecord, videos: Sequence[VideoFrames]
) -> list[dict[str, Any]]:
    return user_video_messages(content.question, videos)


class RolloutCompletion(TypedDict):
    token_ids: list[int]
    text: str
    finish_reason: str | None
    truncated: bool


def rollout_completion(output: Any) -> RolloutCompletion:
    """Keep returned token IDs, with the same text cleanup used by GRPO rewards."""
    return {
        "token_ids": [int(token) for token in output.token_ids],
        "text": output.text.replace("<|im_end|>", "").replace("<|endoftext|>", ""),
        "finish_reason": output.finish_reason,
        "truncated": output.finish_reason == "length",
    }
