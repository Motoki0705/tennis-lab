"""Generation presets and value ranges shared by the gateway and its forms."""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BeforeValidator, Field

from src.tasks.event_vlm.schema import Record

from .engine.profile import PROFILES


def _temperature(value: float) -> float:
    # vLLM 0.34 rounds small nonzero temperatures up to 0.01.
    if 0 < value < 0.01:
        raise ValueError("temperature は 0 または 0.01 以上を指定してください。")
    return value


Temperature = Annotated[float, Field(ge=0, le=2), AfterValidator(_temperature)]
TopP = Annotated[float, Field(gt=0, le=1)]
# The served Qwen3.5-4B snapshot's text_config.vocab_size.
MAX_TOP_K = 248_320
TopK = Annotated[int, Field(ge=0, le=MAX_TOP_K)]
PresencePenalty = Annotated[float, Field(ge=-2, le=2)]
OutputTokens = Annotated[int, Field(gt=0)]
THINKING_CHAT_OUTPUT_TOKENS = 4096
MAX_SEED = 2**63 - 1


def _seed_from_decimal(value: Any) -> Any:
    # A browser must send large seeds as decimal strings to preserve all 63 bits.
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,19}", value):
        return int(value)
    return value


Seed = Annotated[int, Field(ge=0, le=MAX_SEED), BeforeValidator(_seed_from_decimal)]
Preset = Literal[
    "evaluation", "auto", "qwen-thinking", "qwen-instruct", "rl-run-a", "custom"
]

SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "presence_penalty", "seed")
PRESET_LABELS: dict[Preset, str] = {
    "evaluation": "評価（モデルの登録条件）",
    "auto": "思考に合わせた Qwen 推奨値",
    "qwen-thinking": "Qwen3.5-4B 思考あり",
    "qwen-instruct": "Qwen3.5-4B 思考なし",
    "rl-run-a": "RL Run A 学習時",
    "custom": "自由入力",
}

_RUN_A = PROFILES.models["m2-grpo-runA-e01"]
PRESET_VALUES: dict[Preset, dict[str, bool | int | float]] = {
    "qwen-thinking": {
        "enable_thinking": True,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 1.5,
    },
    "qwen-instruct": {
        "enable_thinking": False,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "presence_penalty": 1.5,
    },
    "rl-run-a": {
        "enable_thinking": _RUN_A.enable_thinking,
        "temperature": _RUN_A.temperature,
        "top_p": _RUN_A.top_p,
        "top_k": _RUN_A.top_k,
        "presence_penalty": 0,
    },
}


class SamplingOptions(Record):
    generation_preset: Preset | None = None
    temperature: Temperature | None = None
    top_p: TopP | None = None
    top_k: TopK | None = None
    presence_penalty: PresencePenalty | None = None
    seed: Seed | None = None
    max_new_tokens: OutputTokens | None = None


def generation_controls(default: Preset) -> dict[str, Any]:
    return {
        "default": default,
        "labels": PRESET_LABELS,
        "values": PRESET_VALUES,
        "max_top_k": MAX_TOP_K,
        "max_seed": str(MAX_SEED),
        "context_limit": PROFILES.runtime.max_model_len,
        "thinking_chat_output_tokens": THINKING_CHAT_OUTPUT_TOKENS,
    }
