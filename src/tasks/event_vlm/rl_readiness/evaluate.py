"""Evaluate one complete generation run and optionally join token entropy."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file

from .aggregation import DEFAULT_BOOTSTRAP, Bootstrap, summarize, summarize_question
from .grading import CompletionGrade, Question, grade_completion
from .records import (
    GENERATION_PROFILE_V1,
    CompletionRecord,
    EntropyRunRequest,
    QuestionKey,
    RunRequest,
    SampleKey,
    TokenEntropyRecord,
    iter_jsonl,
    question_ids_sha256,
)


@dataclass(frozen=True)
class ScoredSample:
    task: str
    split: str
    question_id: str
    sample_index: int
    group_index: int
    grade: CompletionGrade


@dataclass(frozen=True)
class EvaluationResult:
    summary: dict[str, Any]
    scored: list[ScoredSample]


def _read_entropy(
    entropy_dir: Path, completions_sha256: str
) -> tuple[EntropyRunRequest, dict[SampleKey, TokenEntropyRecord]]:
    request = EntropyRunRequest.model_validate_json(
        (entropy_dir / "entropy_request.json").read_bytes()
    )
    if request.completions_sha256 != completions_sha256:
        raise ValueError("Token entropy belongs to a different completions.jsonl")
    entropy: dict[SampleKey, TokenEntropyRecord] = {}
    for row in iter_jsonl(entropy_dir / "entropy.jsonl", TokenEntropyRecord):
        if row.key in entropy:
            raise ValueError(f"Duplicate token entropy: {row.key}")
        entropy[row.key] = row
    return request, entropy


def evaluate_run(
    run_dir: Path,
    questions: Sequence[Question],
    *,
    manifest_sha256: str,
    entropy_dir: Path | None = None,
    bootstrap: Bootstrap = DEFAULT_BOOTSTRAP,
) -> EvaluationResult:
    """Evaluate the expected question roster from the verified generation manifest."""
    request_path = run_dir / "run_request.json"
    request_bytes = request_path.read_bytes()
    request = RunRequest.model_validate_json(request_bytes)
    if request.manifest_sha256 != manifest_sha256:
        raise ValueError("Questions must come from the generation manifest")
    if request.generation_profile != GENERATION_PROFILE_V1:
        raise ValueError(
            f"Unsupported generation profile: {request.generation_profile}"
        )
    extra = request.model_extra or {}
    if extra.get("enable_thinking", True) is not True:
        raise ValueError("The v1 generation profile requires thinking mode")
    by_question = {question.key: question for question in questions}
    if not questions or len(by_question) != len(questions):
        raise ValueError("Expected a nonempty roster of distinct questions")
    if any(question.split != request.split for question in questions):
        raise ValueError("Question roster and run_request.json use different splits")
    if (
        request.question_ids_sha256 is not None
        and request.question_ids_sha256 != question_ids_sha256(by_question)
    ):
        raise ValueError("Question roster differs from the generation selection")

    path = run_dir / "completions.jsonl"
    source_stat = path.stat()
    completions_sha256 = sha256_file(path)
    stats_path = run_dir / "run_stats.json"
    if stats_path.is_file():
        stats = json.loads(stats_path.read_bytes())
        if (
            stats.get("status") != "completed"
            or stats.get("completions_sha256") != completions_sha256
        ):
            raise ValueError(
                "Generation status and completions.jsonl differ from a completed run"
            )
    entropy_request, entropy = (
        _read_entropy(entropy_dir, completions_sha256)
        if entropy_dir is not None
        else (None, {})
    )
    prompt_signatures: dict[QuestionKey, tuple[str, int]] = {}
    scored: dict[QuestionKey, dict[int, ScoredSample]] = {
        key: {} for key in by_question
    }
    entropy_by_question: dict[QuestionKey, dict[int, TokenEntropyRecord]] = {
        key: {} for key in by_question
    }
    for row in iter_jsonl(path, CompletionRecord):
        key = row.task, row.question_id
        if row.split != request.split or key not in by_question:
            raise ValueError(f"Unexpected completion: {row.key}")
        if row.sample_index >= request.n_samples or row.sample_index in scored[key]:
            raise ValueError(f"Duplicate or out-of-range completion: {row.key}")
        prompt_signature = row.prompt_token_ids_sha256, row.prompt_token_count
        if prompt_signatures.setdefault(key, prompt_signature) != prompt_signature:
            raise ValueError(f"Prompt tokens changed within question: {key}")
        if entropy_request is not None:
            stat = entropy.pop(row.key, None)
            if stat is None or stat.total.token_count > len(row.token_ids):
                raise ValueError(
                    f"Missing token entropy or invalid token count: {row.key}"
                )
            entropy_by_question[key][row.sample_index] = stat
        scored[key][row.sample_index] = ScoredSample(
            row.task,
            row.split,
            row.question_id,
            row.sample_index,
            row.group_index,
            grade_completion(by_question[key], row),
        )
    if entropy:
        raise ValueError(
            f"Token entropy includes an unknown completion: {next(iter(entropy))}"
        )
    final_stat = path.stat()
    if (
        final_stat.st_ino != source_stat.st_ino
        or final_stat.st_ctime_ns != source_stat.st_ctime_ns
        or request_path.read_bytes() != request_bytes
    ):
        raise ValueError("Generation artifacts changed during evaluation")

    metrics = []
    scored_samples = []
    sample_indices = range(request.n_samples)
    for key, question in sorted(by_question.items()):
        missing = sorted(set(sample_indices) - scored[key].keys())
        if missing:
            raise ValueError(f"Missing sample indices for {key}: {missing}")
        samples = [scored[key][i] for i in sample_indices]
        stats = (
            [entropy_by_question[key][i] for i in sample_indices]
            if entropy_request is not None
            else None
        )
        metrics.append(
            summarize_question(
                question, [row.grade for row in samples], token_entropy=stats
            )
        )
        scored_samples.extend(samples)

    summary = summarize(metrics, bootstrap=bootstrap)
    summary["run_request"] = request.model_dump(mode="json")
    summary["completions_sha256"] = completions_sha256
    summary["entropy_request"] = (
        entropy_request.model_dump(mode="json") if entropy_request is not None else None
    )
    return EvaluationResult(summary, scored_samples)
