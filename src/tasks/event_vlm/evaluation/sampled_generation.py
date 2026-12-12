"""Build and record offline vLLM requests for the RL val comparison."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any, Literal, TypedDict

from .generation_diagnostics import generation_diagnostics


@dataclass(frozen=True)
class ValSampling:
    n: int = 1
    temperature: float = 0.0
    top_p: float = 0.8
    top_k: int = 20
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n < 1 or self.temperature < 0 or not isfinite(self.temperature):
            raise ValueError(
                "Require positive sample count and non-negative temperature"
            )
        if self.n > 1 and self.temperature == 0.0:
            raise ValueError("Greedy decoding requires one sample per question")

    def kwargs(self, *, max_tokens: int, skip_special_tokens: bool) -> dict[str, Any]:
        options: dict[str, Any] = {
            "n": self.n,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "skip_special_tokens": skip_special_tokens,
            "presence_penalty": 0.0,
        }
        if self.temperature > 0:
            options.update(top_p=self.top_p, top_k=self.top_k, seed=self.seed)
        return options

    def record(self, *, max_tokens: int) -> dict[str, Any]:
        return {
            **asdict(self),
            **(
                {"top_p": None, "top_k": None, "seed": None}
                if self.temperature == 0
                else {}
            ),
            "presence_penalty": 0.0,
            "max_new_tokens": max_tokens,
        }


GREEDY = ValSampling()


class Sample(TypedDict):
    text: str
    generated_tokens: int
    finish_reason: Literal["stop", "length"]


def unpack_samples(
    output: Any, *, n: int, question_id: str
) -> tuple[int, list[Sample]]:
    if not output.finished or not output.prompt_token_ids:
        raise ValueError(f"Incomplete vLLM result: {question_id}")
    completions = sorted(output.outputs, key=lambda sample: sample.index)
    if [sample.index for sample in completions] != list(range(n)):
        raise ValueError(f"Missing or duplicate sample indices: {question_id}")
    samples: list[Sample] = []
    for sample in completions:
        reason = sample.finish_reason
        if reason not in ("stop", "length"):
            raise ValueError(
                f"Unexpected vLLM finish reason for {question_id}: {reason}"
            )
        samples.append(
            {
                "text": sample.text,
                "generated_tokens": len(sample.token_ids),
                "finish_reason": reason,
            }
        )
    return len(output.prompt_token_ids), samples


def sampled_diagnostics(
    groups: Iterable[tuple[int, list[Sample]]],
    *,
    max_length: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    lengths: list[int] = []
    truncated = context_limited = 0
    for prompt_tokens, samples in groups:
        context_limited += prompt_tokens + max_new_tokens > max_length
        lengths.extend(sample["generated_tokens"] for sample in samples)
        truncated += sum(sample["finish_reason"] == "length" for sample in samples)
    return generation_diagnostics(
        lengths, truncated=truncated, context_limited_questions=context_limited
    )
