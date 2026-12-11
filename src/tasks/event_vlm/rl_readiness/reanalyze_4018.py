"""CPU-only reanalysis of the saved #4018 train rollouts and val samples."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.rl.config import GrpoConfig
from src.tasks.event_vlm.rl.dataset import load_mixed_prompt_sources
from src.tasks.event_vlm.sft.release import Release
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

from .aggregation import Bootstrap, QuestionMetrics, summarize, summarize_question
from .grading import Question, grade_completion, grade_text
from .records import GROUP_SIZE, CompletionOutput

RUN_ROOT = Path("runs/m2-thinking-grpo-4018")
TRAIN_RUNS = ("runA_sft_ep01", "runB_untrained")
VAL_RUNS = (
    "a1_val_thinking_pass16/runA_ep01",
    "a1_val_thinking_pass8/runA_ep01",
    "a1_val_thinking_pass8/runB_ep01",
)
VAL_MANIFEST_SHA256 = "e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db"


def _read_json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_bytes())
    return data


def _rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        yield from map(json.loads, handle)


def verify_steps(
    *,
    indices: Sequence[int],
    skipped_by_index: dict[int, bool],
    round_seed: int,
    step_start: int,
    prompts_per_step: int,
    ppo_epochs: int,
    updates: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Reproduce the old runner's order, including the last short minibatch."""
    expected = []
    for ppo_epoch in range(1, ppo_epochs + 1):
        order = list(indices)
        if ppo_epoch > 1:
            random.Random(round_seed + ppo_epoch).shuffle(order)
        for start in range(0, len(order), prompts_per_step):
            batch = order[start : start + prompts_per_step]
            skipped = sum(skipped_by_index[index] for index in batch)
            expected.append(
                (ppo_epoch, len(batch), skipped, round(skipped / len(batch), 4))
            )
    if len(expected) != len(updates):
        raise ValueError("PPO step count differs from updates.jsonl")
    for step, (row, want) in enumerate(
        zip(updates, expected, strict=True), start=step_start + 1
    ):
        actual = (
            row["ppo_epoch"],
            row["prompts"],
            row["skipped_zero_var_groups"],
            row["zero_var_group_rate"],
        )
        if row["step"] != step or actual != want:
            raise ValueError(
                f"PPO step {step} differs: recomputed {want}, saved {actual}"
            )
    return {
        "steps_matched": len(expected),
        "recomputed_step_mean": mean(step[3] for step in expected),
        "logged_step_mean": mean(row["zero_var_group_rate"] for row in updates),
        "unweighted_prompt_group_rate": sum(skipped_by_index.values()) / len(indices),
    }


def _train_questions(root: Path, identity: dict[str, Any]) -> list[Question]:
    inputs = root / "inputs"
    manifest = read_pinned_json(
        inputs / "m2-mixed-3696-prepared/tool_call/manifest.json",
        identity["prepared_sha256"],
    )
    if manifest["db_qa_jsonl_sha256"] != identity["db_qa_jsonl_sha256"]:
        raise ValueError("Mixed prepared manifest and run disagree on DB QA train data")
    sources = load_mixed_prompt_sources(
        manifest=manifest,
        a1_data_root=inputs / "train",
        a1_manifest_sha256=identity["a1_manifest_sha256"],
        db_qa_jsonl=inputs / "mixed-3696/db_qa_dataset/train_balanced.jsonl",
    )
    results = []
    for entry in manifest["metadata"]:
        eid = entry["example_id"]
        if entry["source_kind"] == "db_qa":
            question = Question.from_db_qa(sources.db_qa_by_id[eid], question_id=eid)
        else:
            question = Question.from_a1(sources.a1_by_id[eid])
        results.append(question)
    return results


def _train_round(
    path: Path, questions: Sequence[Question], cfg: GrpoConfig
) -> tuple[dict[str, Any], dict[int, bool]]:
    rows: list[QuestionMetrics] = []
    skipped: dict[int, bool] = {}
    for raw in _rows(path):
        index = raw["index"]
        if not 0 <= index < len(questions) or index in skipped:
            raise ValueError(f"Invalid or repeated prepared index at {path}: {index}")
        question = questions[index]
        if (raw["example_id"], raw["source_kind"], raw["question_type"]) != (
            question.question_id,
            question.reward_target.source_kind,
            question.reward_target.question_type,
        ):
            raise ValueError(
                f"Rollout differs from the prepared metadata at {path}: {index}"
            )
        completions = [
            CompletionOutput.model_validate(value) for value in raw["completions"]
        ]
        if len(completions) != GROUP_SIZE:
            raise ValueError(f"Incomplete group at {path}: {index}")
        grades = [grade_completion(question, completion) for completion in completions]
        metrics = summarize_question(
            question, grades, pass_ks=(1, 8, 64), zero_var_eps=cfg.zero_var_eps
        )
        assert metrics.reward_groups is not None
        skipped[index] = metrics.reward_groups[0] != "nonzero_variance"
        rows.append(metrics)
    result = summarize(rows, bootstrap=Bootstrap(replicates=0))
    return result["overall"], skipped


def _train_report(root: Path, name: str) -> dict[str, Any]:
    directory = root / RUN_ROOT / name
    run_path = directory / "run.json"
    run = _read_json(run_path)
    identity = run["identity"]
    cfg = GrpoConfig(**identity["config"])
    if cfg.group_size != GROUP_SIZE or not cfg.enable_thinking:
        raise ValueError("Expected #4018 thinking rollouts with G=8")
    questions = _train_questions(root, identity)
    updates_by_round: dict[int, list[dict[str, Any]]] = defaultdict(list)
    updates_path = directory / "updates.jsonl"
    for row in _rows(updates_path):
        updates_by_round[row["round_number"]].append(row)
    rounds = []
    indices_seen: set[int] = set()
    total_groups: Counter[str] = Counter()
    for number in range(1, 21):
        folder = directory / "rounds" / f"round-{number:04d}"
        plan_path = folder / "plan.json"
        plan = _read_json(plan_path)
        rollout_path = folder / "rollouts.jsonl"
        metrics, skipped = _train_round(rollout_path, questions, cfg)
        if (
            plan["round_number"] != number
            or plan["epoch"] != 1
            or plan["indices"] != list(skipped)
        ):
            raise ValueError(f"Rollout order differs from the epoch-1 plan at {folder}")
        if indices_seen.intersection(skipped):
            raise ValueError(f"Prepared indices repeated across rounds at {folder}")
        indices_seen.update(skipped)
        verification = verify_steps(
            indices=plan["indices"],
            skipped_by_index=skipped,
            round_seed=plan["round_seed"],
            step_start=plan["step_start"],
            prompts_per_step=cfg.prompts_per_step,
            ppo_epochs=cfg.ppo_epochs,
            updates=updates_by_round.pop(number),
        )
        total_groups.update(metrics["reward_groups"])
        rounds.append(
            {
                "round": number,
                "seed": plan["round_seed"],
                "plan_sha256": sha256_file(plan_path),
                "rollouts_sha256": sha256_file(rollout_path),
                "metrics": metrics,
                **verification,
            }
        )
    if (
        updates_by_round
        or len(indices_seen) != run["dataset_examples"]
        or len(indices_seen) != len(questions)
    ):
        raise ValueError(f"Incomplete epoch-1 rollout coverage: {name}")
    return {
        "split": "train",
        "n_samples": GROUP_SIZE,
        "generation_commit": run["commit"],
        "config": identity["config"],
        "model_revision": identity["revision"],
        "base_checkpoint_sha256": identity.get("base_checkpoint_sha256"),
        "prepared_sha256": identity["prepared_sha256"],
        "a1_manifest_sha256": identity["a1_manifest_sha256"],
        "db_qa_jsonl_sha256": identity["db_qa_jsonl_sha256"],
        "run_sha256": sha256_file(run_path),
        "updates_sha256": sha256_file(updates_path),
        "reward_group_counts_across_rounds": dict(total_groups),
        "rounds": rounds,
    }


def _verify_val_scores(new: dict[str, Any], old: dict[str, Any]) -> int:
    comparisons = 0
    for legacy_mode, mode in (
        ("kind", "a1_kind"),
        ("subtype", "a1_subtype"),
        ("exact", "a1_exact"),
    ):
        expected = old[legacy_mode]
        for key, value in expected.items():
            if not key.startswith("pass@"):
                continue
            estimate = new["scores"][mode][key]
            if (
                estimate["questions"] != expected["support"]
                or round(estimate["value"], 6) != value
            ):
                raise ValueError(
                    f"Legacy {legacy_mode} {key} differs: {value} vs {estimate}"
                )
            comparisons += 1
    return comparisons


def _val_report(
    root: Path, name: str, questions: dict[str, Question]
) -> dict[str, Any]:
    folder = root / RUN_ROOT / "eval-ep01-v2" / name
    old_path = folder / "summary.json"
    old = _read_json(old_path)
    if old["dataset_sha256"] != VAL_MANIFEST_SHA256 or not old["enable_thinking"]:
        raise ValueError(f"Unexpected legacy val settings at {folder}")
    n = old["sampling"]["n"]
    rows: list[QuestionMetrics] = []
    seen: set[str] = set()
    samples_path = folder / "samples.jsonl"
    for row in _rows(samples_path):
        qid = row["candidate_id"]
        question = questions[qid]
        reference = question.contact_label
        assert reference is not None
        samples = row["samples"]
        if (
            qid in seen
            or len(samples) != n
            or (row["source"], row["gt_status"], row["gt_kind"], row["gt_subtype"])
            != (question.source, reference.status, reference.kind, reference.subtype)
        ):
            raise ValueError(f"Legacy val record differs from pinned inputs: {qid}")
        seen.add(qid)
        grades = [grade_text(question, text, truncated=None) for text in samples]
        rows.append(summarize_question(question, grades, pass_ks=(1, 2, 4, 8, 16, 64)))
    if seen != questions.keys():
        raise ValueError(
            f"Legacy val samples do not cover the entire manifest at {folder}"
        )
    report = summarize(rows)
    comparisons = _verify_val_scores(report["overall"], old["overall"])
    for source, subset in old["by_source"].items():
        comparisons += _verify_val_scores(report["by_source"][source], subset)
    return {
        "legacy_sampling": old["sampling"],
        "manifest_sha256": old["dataset_sha256"],
        "legacy_pass_values_matched": comparisons,
        "samples_sha256": sha256_file(samples_path),
        "legacy_summary_sha256": sha256_file(old_path),
        "report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        required=True,
        type=Path,
        help="Local copy of the relevant files under eval-3585",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.source_root
    start = perf_counter()
    release = Release.load(
        root / "data/val/event-vlm-sft-v1", root / "data/val", VAL_MANIFEST_SHA256
    )
    questions = {
        row.candidate.candidate_id: Question.from_a1(row)
        for row in release.evaluation("val")
    }
    report = {
        "schema_version": "event_vlm.rl_readiness.reanalysis_4018.v1",
        "train": {name: _train_report(root, name) for name in TRAIN_RUNS},
        "val": {name: _val_report(root, name, questions) for name in VAL_RUNS},
        "elapsed_cpu_wall_seconds": perf_counter() - start,
    }
    write_json_atomic(args.output, report)


if __name__ == "__main__":
    main()
