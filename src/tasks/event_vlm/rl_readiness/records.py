"""Shared artifact contracts for generation, scoring and token entropy."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from hashlib import sha256
from math import isclose
from pathlib import Path
from typing import Annotated, Literal, Self, TypeVar

from pydantic import ConfigDict, Field, ValidationError, model_validator

from src.tasks.event_vlm.evaluation.scoring import FinishReason
from src.tasks.event_vlm.schema import (
    Nonempty,
    NonNegativeInt,
    PositiveInt,
    Record,
    Sha256,
)

Task = Literal["a1", "db_qa"]
Split = Literal["train", "val"]
QuestionKey = tuple[Task, str]
SampleKey = tuple[Task, Split, str, int]
GROUP_SIZE = 8
GENERATION_PROFILE_V1 = "event_vlm.rl_readiness.generation.v1"
GENERATION_PROFILE_V2 = "event_vlm.rl_readiness.generation.v2"
DEFAULT_N_SAMPLES = 64


def token_ids_sha256(token_ids: Sequence[int]) -> str:
    """Hash the UTF-8 JSON integer array with no whitespace."""
    return sha256(
        json.dumps(list(token_ids), separators=(",", ":")).encode()
    ).hexdigest()


def question_ids_sha256(keys: Iterable[QuestionKey]) -> str:
    """Hash the sorted IDs by task, including an empty list for an absent task."""
    by_task: dict[Task, list[str]] = {"a1": [], "db_qa": []}
    for task, question_id in sorted(keys):
        by_task[task].append(question_id)
    encoded = json.dumps(
        by_task, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return sha256(encoded.encode()).hexdigest()


class CompletionOutput(Record):
    """Generated values also present in the nested #4018 rollout completions."""

    text: str
    token_ids: list[NonNegativeInt]
    finish_reason: FinishReason
    truncated: bool

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def check_finish(self) -> Self:
        if self.truncated != (self.finish_reason == "length"):
            raise ValueError(
                "truncated must be true exactly when finish_reason is length"
            )
        return self


class CompletionRecord(CompletionOutput):
    question_id: Nonempty
    task: Task
    split: Split
    sample_index: NonNegativeInt
    group_index: NonNegativeInt
    prompt_token_ids_sha256: Sha256
    prompt_token_count: PositiveInt

    @property
    def key(self) -> SampleKey:
        return self.task, self.split, self.question_id, self.sample_index

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def check_group(self) -> Self:
        if self.group_index != self.sample_index // GROUP_SIZE:
            raise ValueError("group_index must be sample_index // 8")
        return self


class RunRequest(Record):
    """Run identity, with room for engine and input provenance from the generator."""

    model_config = ConfigDict(extra="allow", serialize_by_alias=True)

    schema_version: Literal["event_vlm.rl_readiness.run_request.v1"] = (
        "event_vlm.rl_readiness.run_request.v1"
    )
    generation_profile: Nonempty = Field(alias="generation_profile_version")
    manifest_sha256: Sha256
    model_files_sha256: Sha256
    seed: NonNegativeInt
    split: Split
    n_samples: Annotated[
        int, Field(gt=0, multiple_of=GROUP_SIZE, alias="samples_per_question")
    ]
    question_ids_sha256: Sha256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class EntropySlice(Record):
    sum_nats: Annotated[float, Field(ge=0)]
    mean_nats: Annotated[float, Field(ge=0)] | None
    token_count: NonNegativeInt

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def check_mean(self) -> Self:
        if not self.token_count:
            if self.sum_nats != 0 or self.mean_nats is not None:
                raise ValueError("An empty entropy slice must have sum 0 and mean null")
        elif self.mean_nats is None or not isclose(
            self.mean_nats, self.sum_nats / self.token_count, rel_tol=1e-6, abs_tol=1e-8
        ):
            raise ValueError("Entropy mean must agree with its sum and token count")
        return self


class TokenEntropyRecord(Record):
    question_id: Nonempty
    task: Task
    split: Split
    sample_index: NonNegativeInt
    total: EntropySlice
    reasoning: EntropySlice
    answer: EntropySlice

    @property
    def key(self) -> SampleKey:
        return self.task, self.split, self.question_id, self.sample_index

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def check_counts(self) -> Self:
        if (
            self.reasoning.token_count + self.answer.token_count
            > self.total.token_count
        ):
            raise ValueError("Entropy slices must be disjoint parts of the total")
        return self


class EntropyRunRequest(Record):
    schema_version: Literal["event_vlm.rl_readiness.entropy_request.v1"] = (
        "event_vlm.rl_readiness.entropy_request.v1"
    )
    completions_sha256: Sha256
    entropy_version: Nonempty


_Row = TypeVar("_Row", bound=Record)


def iter_jsonl(path: Path, model: type[_Row]) -> Iterator[_Row]:
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            try:
                yield model.model_validate_json(line)
            except ValidationError as error:
                raise ValueError(
                    f"Invalid {model.__name__} at {path}:{line_no}"
                ) from error
