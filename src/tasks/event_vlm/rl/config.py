"""Configuration schema for Event VLM GRPO training."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.tasks.event_vlm.sft.training.config import training_model_spec


@dataclass(frozen=True)
class GrpoConfig:
    """Validated hyperparameters for controlled GRPO runs."""

    model: str
    rank: int
    alpha: int
    dropout: float
    learning_rate: float
    warmup_ratio: float
    weight_decay: float
    grad_clip: float
    epochs: int
    seed: int
    prompts_per_step: int
    group_size: int
    enable_thinking: bool
    max_prompt_tokens: int
    max_new_tokens: int
    max_length: int
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float
    clip_low: float
    clip_high: float
    kl_beta: float
    ppo_epochs: int
    adv_eps: float
    zero_var_eps: float
    prompts_per_round: int
    ref_mini_batch_size: int
    log_mini_batch_size: int
    checkpoint_every_steps: int
    checkpoint_every_seconds: int
    reference_reset_kl_threshold: float | None = field(
        metadata={
            "configuration_required": False,
            "configuration_absence_policy": "optional-input-omitted-as-none",
        }
    )

    def __post_init__(self) -> None:
        training_model_spec(self.model)
        if self.rank < 1 or self.alpha < 1:
            raise ValueError("LoRA rank and alpha must be positive")
        if self.dropout != 0.0:
            raise ValueError(
                "GRPO requires dropout=0.0 so rollout and update log-probabilities match"
            )
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError("warmup_ratio must be in [0, 1)")
        if self.weight_decay < 0.0 or self.grad_clip <= 0.0:
            raise ValueError("weight_decay must be >= 0 and grad_clip > 0")
        if self.epochs < 1 or self.seed < 0:
            raise ValueError("epochs must be >= 1 and seed >= 0")
        if self.prompts_per_step < 1 or self.group_size < 2:
            raise ValueError("prompts_per_step must be >= 1 and group_size >= 2")
        if self.max_prompt_tokens < 1 or self.max_new_tokens < 1:
            raise ValueError("Token budgets must be positive")
        if self.max_prompt_tokens + self.max_new_tokens > self.max_length:
            raise ValueError(
                "max_prompt_tokens + max_new_tokens must not exceed max_length"
            )
        if self.temperature <= 0.0 or not 0.0 < self.top_p <= 1.0 or self.top_k < 1:
            raise ValueError("Invalid rollout sampling parameters")
        if self.repetition_penalty <= 0.0:
            raise ValueError("repetition_penalty must be positive")
        if not 0.0 < self.clip_low < 1.0 or self.clip_high <= 0.0:
            raise ValueError("clip_low must be in (0, 1) and clip_high > 0")
        if self.kl_beta < 0.0 or self.ppo_epochs < 1:
            raise ValueError("kl_beta must be >= 0 and ppo_epochs >= 1")
        if self.adv_eps <= 0.0 or self.zero_var_eps < 0.0:
            raise ValueError("adv_eps must be positive and zero_var_eps >= 0")
        if self.prompts_per_round < self.prompts_per_step:
            raise ValueError("prompts_per_round must be >= prompts_per_step")
        if not 1 <= self.ref_mini_batch_size <= self.group_size:
            raise ValueError("ref_mini_batch_size must be in [1, group_size]")
        if not 1 <= self.log_mini_batch_size <= self.group_size:
            raise ValueError("log_mini_batch_size must be in [1, group_size]")
        if self.checkpoint_every_steps < 1 or self.checkpoint_every_seconds < 1:
            raise ValueError("Checkpoint intervals must be positive")
        threshold = self.reference_reset_kl_threshold
        if threshold is not None and (
            type(threshold) not in (int, float)
            or not math.isfinite(threshold)
            or threshold <= 0
        ):
            raise ValueError("reference_reset_kl_threshold must be finite and positive")

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        if self.reference_reset_kl_threshold is None:
            del values["reference_reset_kl_threshold"]
        return values

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> GrpoConfig:
        """Decode both fixed-reference and reset-enabled GRPO settings."""
        if "reference_reset_kl_threshold" in values:
            return cls(**values)
        return cls(reference_reset_kl_threshold=None, **values)

    @classmethod
    def load(cls, path: Path) -> GrpoConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object in GRPO config: {path}")
        return cls.from_mapping(raw)
