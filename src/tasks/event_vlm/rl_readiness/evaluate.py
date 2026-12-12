"""Evaluate one complete generation run and optionally join token entropy."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.evaluation.generation_diagnostics import generation_diagnostics
from src.tasks.event_vlm.rl.provenance import round_lock
from src.utils.io import write_json_atomic, write_jsonl

from .aggregation import DEFAULT_BOOTSTRAP, Bootstrap, summarize, summarize_question
from .grading import CompletionGrade, grade_completion
from .profile import get_generation_profile, require_thinking_profile
from .records import (
    GENERATION_PROFILE_V2,
    CompletionRecord,
    EntropyRunRequest,
    QuestionKey,
    RunRequest,
    SampleKey,
    TokenEntropyRecord,
    iter_jsonl,
)
from .references import load_scoring_questions

ENTROPY_VERSION_V1 = "event_vlm.rl_readiness.m2_vocab_entropy.v1"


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


def _entropy_request(entropy_dir: Path, completions_sha256: str) -> EntropyRunRequest:
    request: EntropyRunRequest = EntropyRunRequest.model_validate_json(
        (entropy_dir / "entropy_request.json").read_bytes()
    )
    if request.completions_sha256 != completions_sha256:
        raise ValueError("Token entropy belongs to a different completions.jsonl")
    if request.entropy_version != ENTROPY_VERSION_V1:
        raise ValueError(
            f"Unsupported token entropy version: {request.entropy_version}"
        )
    return request


def _read_entropy(
    entropy_dir: Path, completions_sha256: str
) -> tuple[EntropyRunRequest, dict[SampleKey, TokenEntropyRecord], str]:
    request = _entropy_request(entropy_dir, completions_sha256)
    path = entropy_dir / "entropy.jsonl"
    digest = _completed_digest(
        path, entropy_dir / "entropy_metrics.json", "entropy_sha256"
    )
    entropy: dict[SampleKey, TokenEntropyRecord] = {}
    for row in iter_jsonl(path, TokenEntropyRecord):
        if row.key in entropy:
            raise ValueError(f"Duplicate token entropy: {row.key}")
        entropy[row.key] = row
    return request, entropy, digest


def _completed_digest(path: Path, stats_path: Path, digest_key: str) -> str:
    digest: str = sha256_file(path)
    if stats_path.is_file():
        stats = json.loads(stats_path.read_bytes())
        if stats.get("status") != "completed" or stats.get(digest_key) != digest:
            raise ValueError(
                f"{stats_path.name} and {path.name} differ from a completed run"
            )
    return digest


def evaluate_run(
    run_dir: Path,
    *,
    manifest_path: Path,
    a1_dataset: Path,
    db_qa_jsonl: Path,
    entropy_dir: Path | None = None,
    bootstrap: Bootstrap = DEFAULT_BOOTSTRAP,
) -> EvaluationResult:
    """Evaluate the expected question roster from the verified generation manifest."""
    request_path = run_dir / "run_request.json"
    request_bytes = request_path.read_bytes()
    request = RunRequest.model_validate_json(request_bytes)
    require_thinking_profile(request)
    questions = load_scoring_questions(
        request,
        manifest_path=manifest_path,
        a1_dataset=a1_dataset,
        db_qa_jsonl=db_qa_jsonl,
    )
    by_question = {question.key: question for question in questions}

    path = run_dir / "completions.jsonl"
    source_stat = path.stat()
    completions_sha256 = _completed_digest(
        path, run_dir / "run_stats.json", "completions_sha256"
    )
    entropy_request, entropy, entropy_sha256 = (
        _read_entropy(entropy_dir, completions_sha256)
        if entropy_dir is not None
        else (None, {}, None)
    )
    prompt_signatures: dict[QuestionKey, tuple[str, int]] = {}
    scored: dict[QuestionKey, dict[int, ScoredSample]] = {
        key: {} for key in by_question
    }
    entropy_by_question: dict[QuestionKey, dict[int, TokenEntropyRecord]] = {
        key: {} for key in by_question
    }
    record_lengths = request.generation_profile == GENERATION_PROFILE_V2
    lengths: dict[str, list[int]] = defaultdict(list)
    truncated: dict[str, int] = defaultdict(int)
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
            if (
                stat is None
                or stat.total.token_count != len(row.token_ids)
                or stat.reasoning.token_count + stat.answer.token_count
                != stat.total.token_count
            ):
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
        if record_lengths:
            lengths["overall"].append(len(row.token_ids))
            lengths[row.task].append(len(row.token_ids))
            truncated["overall"] += row.truncated
            truncated[row.task] += row.truncated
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
    summary["entropy_sha256"] = entropy_sha256
    if record_lengths:
        profile = get_generation_profile(request.generation_profile)
        context_limited: dict[str, int] = defaultdict(int)
        for (task, _), (_, prompt_tokens) in prompt_signatures.items():
            if prompt_tokens + profile.sampling.max_tokens > profile.max_length:
                context_limited["overall"] += 1
                context_limited[task] += 1
        summary["generation_diagnostics"] = {
            group: generation_diagnostics(
                count,
                truncated=truncated[group],
                context_limited_questions=context_limited[group],
            )
            for group, count in lengths.items()
        }
    return EvaluationResult(summary, scored_samples)


def save_score(
    *,
    generation_dir: Path,
    manifest_path: Path,
    dataset: Path,
    db_qa_jsonl: Path,
    entropy_dir: Path | None,
    output: Path,
    resume: bool,
) -> None:
    """Publish the scored rows first and commit them with their atomic summary."""
    scored_path = output / "scored_completions.jsonl"
    summary_path = output / "summary.json"
    with round_lock(output.parent / f".{output.name}.lock"):
        if output.exists() and not resume:
            raise FileExistsError(output)
        if summary_path.exists():
            summary = json.loads(summary_path.read_bytes())
            request = RunRequest.model_validate_json(
                (generation_dir / "run_request.json").read_bytes()
            )
            load_scoring_questions(
                request,
                manifest_path=manifest_path,
                a1_dataset=dataset,
                db_qa_jsonl=db_qa_jsonl,
            )
            completions_digest = _completed_digest(
                generation_dir / "completions.jsonl",
                generation_dir / "run_stats.json",
                "completions_sha256",
            )
            entropy_request = entropy_digest = None
            if entropy_dir is not None:
                entropy_request = _entropy_request(
                    entropy_dir, completions_digest
                ).model_dump(mode="json")
                entropy_digest = _completed_digest(
                    entropy_dir / "entropy.jsonl",
                    entropy_dir / "entropy_metrics.json",
                    "entropy_sha256",
                )
            if (
                summary["run_request"] != request.model_dump(mode="json")
                or summary["completions_sha256"] != completions_digest
                or summary["entropy_request"] != entropy_request
                or summary.get("entropy_sha256") != entropy_digest
                or summary["scored_completions_sha256"] != sha256_file(scored_path)
            ):
                raise ValueError(
                    "Saved score differs from the completed inputs or output"
                )
            return

        result = evaluate_run(
            generation_dir,
            manifest_path=manifest_path,
            a1_dataset=dataset,
            db_qa_jsonl=db_qa_jsonl,
            entropy_dir=entropy_dir,
        )
        temporary = scored_path.with_suffix(".tmp")
        write_jsonl(temporary, (asdict(row) for row in result.scored))
        temporary.replace(scored_path)
        result.summary["scored_completions_sha256"] = sha256_file(scored_path)
        write_json_atomic(summary_path, result.summary)
