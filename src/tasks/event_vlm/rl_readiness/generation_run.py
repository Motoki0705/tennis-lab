"""Persist and resume raw completions in fixed question and sample order."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, Self

from pydantic import Field, model_validator

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.evaluation.inference import candidate_seed
from src.tasks.event_vlm.rl.provenance import round_lock
from src.tasks.event_vlm.schema import Nonempty, Record, Sha256
from src.utils.io import write_json_atomic

from .manifest import Question, Task, json_digest
from .profile import GROUP_SIZE, SAMPLING

Nonnegative = Annotated[int, Field(ge=0)]


class GeneratedCompletion(Record):
    question_id: Nonempty
    task: Task
    split: Literal["val"]
    sample_index: Nonnegative
    group_index: Nonnegative
    text: str
    token_ids: list[Nonnegative]
    finish_reason: Literal["stop", "length"]
    truncated: bool
    prompt_token_ids_sha256: Sha256
    prompt_token_count: Annotated[int, Field(gt=0)]

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def check_group_and_termination(self) -> Self:
        if self.group_index != self.sample_index // GROUP_SIZE:
            raise ValueError("group_index disagrees with sample_index")
        if self.truncated != (self.finish_reason == "length"):
            raise ValueError("truncated disagrees with finish_reason")
        if len(self.token_ids) > SAMPLING.max_tokens:
            raise ValueError("Completion exceeds the generation budget")
        return self


class Backend(Protocol):
    def generate(
        self, question: Question, *, n: int, seed: int
    ) -> list[GeneratedCompletion]: ...

    def measurements(self) -> dict[str, Any]: ...


@dataclass
class Progress:
    completions: int = 0
    completion_tokens: int = 0
    prompt_tokens: int = 0
    truncated: int = 0

    def add(self, record: GeneratedCompletion) -> None:
        self.completions += 1
        self.completion_tokens += len(record.token_ids)
        self.truncated += int(record.truncated)
        if record.sample_index == 0:
            self.prompt_tokens += record.prompt_token_count


def _require_position(
    record: GeneratedCompletion, question: Question, sample_index: int
) -> None:
    if (record.task, record.question_id, record.sample_index) != (
        question.task,
        question.question_id,
        sample_index,
    ):
        raise ValueError(
            f"Duplicate, missing or out-of-order completion: expected "
            f"{question.task}/{question.question_id} sample {sample_index}, got "
            f"{record.task}/{record.question_id} sample {record.sample_index}"
        )


@dataclass
class SavedProgress:
    counts: Progress = field(default_factory=Progress)
    partial_question: list[GeneratedCompletion] = field(default_factory=list)
    committed_bytes: int = 0
    torn_line: bool = False


def _read_progress(path: Path, questions: Sequence[Question], n: int) -> SavedProgress:
    saved = SavedProgress()
    if not path.exists():
        return saved
    with path.open("rb") as handle:
        for line in handle:
            if not line.endswith(b"\n"):
                saved.torn_line = True
                break
            question_index, sample_index = divmod(saved.counts.completions, n)
            if question_index == len(questions):
                raise ValueError("Unexpected extra completion in the saved run")
            record = GeneratedCompletion.model_validate_json(line)
            _require_position(record, questions[question_index], sample_index)
            if saved.partial_question:
                first = saved.partial_question[0]
                if (record.prompt_token_ids_sha256, record.prompt_token_count) != (
                    first.prompt_token_ids_sha256,
                    first.prompt_token_count,
                ):
                    raise ValueError(
                        "Inconsistent prompt tokens within a saved question"
                    )
            saved.partial_question.append(record)
            if sample_index == n - 1:
                saved.partial_question.clear()
            saved.counts.add(record)
            saved.committed_bytes += len(line)
    return saved


def save_generation_run(
    *,
    output: Path,
    questions: Sequence[Question],
    request: dict[str, Any],
    n: int,
    seed: int,
    backend: Callable[[], AbstractContextManager[Backend]],
) -> dict[str, Any]:
    request_path = output / "run_request.json"
    completions_path = output / "completions.jsonl"
    stats_path = output / "run_stats.json"
    target = len(questions) * n

    with round_lock(output / ".generation.lock"):
        if request_path.exists():
            previous_request = json.loads(request_path.read_bytes())
            if json_digest(previous_request) != json_digest(request):
                raise ValueError(
                    "Saved run_request.json differs from the requested run"
                )
        elif completions_path.exists() or stats_path.exists():
            raise ValueError("Existing generation files require run_request.json")
        else:
            write_json_atomic(request_path, request)

        previous = json.loads(stats_path.read_bytes()) if stats_path.exists() else {}
        saved = _read_progress(completions_path, questions, n)
        counts = saved.counts
        if counts.completions < previous.get("completions", 0):
            raise ValueError("Missing completions previously committed to the run")
        if previous.get("status") == "completed":
            if (
                counts.completions != target
                or saved.torn_line
                or sha256_file(completions_path) != previous["completions_sha256"]
            ):
                raise ValueError("Saved completions differ from the completed run")
            return previous

        attempts = previous.get("attempts", [])
        with completions_path.open("ab") as handle:
            if saved.torn_line:
                # Only an unterminated byte fragment is uncommitted.
                handle.truncate(saved.committed_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            if counts.completions < target:
                with backend() as engine:
                    start = counts.completions // n
                    for question in questions[start:]:
                        question_seed = candidate_seed(seed, question.question_id)
                        records = engine.generate(question, n=n, seed=question_seed)
                        if len(records) != n:
                            raise ValueError(
                                f"Missing completions for {question.question_id}"
                            )
                        for index, record in enumerate(records):
                            _require_position(record, question, index)
                        prefix = saved.partial_question
                        if records[: len(prefix)] != prefix:
                            raise ValueError(
                                f"Replayed completions differ for {question.question_id}"
                            )
                        new_records = records[len(prefix) :]
                        handle.write(
                            "".join(
                                record.model_dump_json() + "\n"
                                for record in new_records
                            ).encode("utf-8")
                        )
                        handle.flush()
                        os.fsync(handle.fileno())
                        for record in new_records:
                            counts.add(record)
                        saved.partial_question = []
                        write_json_atomic(
                            stats_path,
                            {
                                **asdict(counts),
                                "status": "incomplete",
                                "attempts": [*attempts, engine.measurements()],
                            },
                        )
                    attempts = [*attempts, engine.measurements()]

        stats = {
            **asdict(counts),
            "status": "completed",
            "questions": len(questions),
            "completions_sha256": sha256_file(completions_path),
            "attempts": attempts,
        }
        write_json_atomic(stats_path, stats)
        return stats
