"""Paired comparison of two RL readiness pilot runs on the same fixed questions.

Rebuilds per-question metrics from each run's scored_completions.jsonl and
entropy.jsonl with the repo's own ``summarize_question``, checks that
``summarize`` reproduces each run's saved summary.json, and then applies the
repo's task-stratified cluster bootstrap (2,000 draws, seed 0) to the
per-question differences (after - before).

Usage (repo checkout on PYTHONPATH):
  python paired_readiness.py --manifest VAL_MANIFEST --a1-dataset A1_RELEASE \
      --db-qa-jsonl DB_QA_VAL --before RUN_DIR --after RUN_DIR --output OUT.json
RUN_DIR holds generation/run_request.json, scored/{scored_completions.jsonl,summary.json}
and entropy/entropy.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from src.tasks.event_vlm.rl.rewards import RewardBreakdown
from src.tasks.event_vlm.rl_readiness.aggregation import (
    DEFAULT_BOOTSTRAP,
    _estimates,
    summarize,
    summarize_question,
)
from src.tasks.event_vlm.rl_readiness.grading import CompletionGrade
from src.tasks.event_vlm.rl_readiness.records import (
    RunRequest,
    TokenEntropyRecord,
    iter_jsonl,
)
from src.tasks.event_vlm.rl_readiness.references import load_scoring_questions


def tup(value):
    return tuple(tup(item) for item in value) if isinstance(value, list) else value


def grade_from_json(row: dict) -> CompletionGrade:
    reward = row["reward"]
    return CompletionGrade(
        category=tup(row["category"]),
        kind_category=tup(row["kind_category"]),
        failure=row["failure"],
        exact_correct=row["exact_correct"],
        kind_correct=row["kind_correct"],
        subtype_correct=row["subtype_correct"],
        think_closed=row["think_closed"],
        syntax_failure=row["syntax_failure"],
        truncated=row["truncated"],
        finish_reason=row["finish_reason"],
        token_count=row["token_count"],
        reward=None if reward is None else RewardBreakdown(**reward),
    )


def load_run(run_dir: Path, questions_args: dict):
    request = RunRequest.model_validate_json(
        (run_dir / "generation" / "run_request.json").read_bytes()
    )
    questions = load_scoring_questions(request, **questions_args)
    by_key = {q.key: q for q in questions}
    grades: dict = defaultdict(dict)
    for line in (run_dir / "scored" / "scored_completions.jsonl").open():
        row = json.loads(line)
        key = (row["task"], row["question_id"])
        if key not in by_key or row["sample_index"] in grades[key]:
            raise ValueError(f"Unexpected or duplicate scored row: {key}")
        grades[key][row["sample_index"]] = grade_from_json(row["grade"])
    entropy: dict = defaultdict(dict)
    for record in iter_jsonl(run_dir / "entropy" / "entropy.jsonl", TokenEntropyRecord):
        key = (record.task, record.question_id)
        entropy[key][record.sample_index] = record
    metrics = {}
    for key, question in by_key.items():
        n = request.n_samples
        if sorted(grades[key]) != list(range(n)) or sorted(entropy[key]) != list(range(n)):
            raise ValueError(f"Incomplete samples for {key}")
        metrics[key] = summarize_question(
            question,
            [grades[key][i] for i in range(n)],
            token_entropy=[entropy[key][i] for i in range(n)],
        )
    summary = summarize(list(metrics.values()), bootstrap=DEFAULT_BOOTSTRAP)
    saved = json.loads((run_dir / "scored" / "summary.json").read_bytes())
    for section in ("overall", "by_source", "by_question_type", "by_kind"):
        if json.dumps(summary[section], sort_keys=True) != json.dumps(
            saved[section], sort_keys=True
        ):
            raise ValueError(f"Rebuilt {section} differs from saved summary: {run_dir}")
    return request, metrics, saved


def diff_rows(before: dict, after: dict, pick):
    rows = []
    for key in sorted(before):
        b, a = pick(before[key]), pick(after[key])
        if b is None or a is None:
            continue
        values = {}
        for name in sorted(set(b) | set(a)):
            vb, va = b.get(name), a.get(name)
            values[name] = None if vb is None or va is None else va - vb
        rows.append((before[key].cluster, values))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--a1-dataset", type=Path, required=True)
    parser.add_argument("--db-qa-jsonl", type=Path, required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    q_args = {
        "manifest_path": args.manifest,
        "a1_dataset": args.a1_dataset,
        "db_qa_jsonl": args.db_qa_jsonl,
    }
    req_b, before, saved_b = load_run(args.before, q_args)
    req_a, after, saved_a = load_run(args.after, q_args)
    same = (
        "manifest_sha256",
        "question_ids_sha256",
        "generation_profile_version",
        "seed",
        "split",
        "samples_per_question",
    )
    rb, ra = req_b.model_dump(mode="json"), req_a.model_dump(mode="json")
    mismatch = {k: (rb.get(k), ra.get(k)) for k in same if rb.get(k) != ra.get(k)}
    for k in ("subset", "question_batch_size", "sampling", "engine"):
        if rb.get(k) != ra.get(k):
            mismatch[k] = (rb.get(k), ra.get(k))
    if mismatch or before.keys() != after.keys():
        raise ValueError(f"Runs are not paired: {mismatch}")

    def scope(keys):
        b = {k: before[k] for k in keys}
        a = {k: after[k] for k in keys}
        out = {
            "diagnostics": _estimates(
                diff_rows(b, a, lambda m: m.diagnostics), DEFAULT_BOOTSTRAP
            ),
            "scores": {},
        }
        names = sorted({n for m in b.values() for n in m.scores})
        for name in names:
            rows = diff_rows(b, a, lambda m, name=name: m.scores.get(name))
            if rows:
                out["scores"][name] = _estimates(rows, DEFAULT_BOOTSTRAP)
        return out

    keys = sorted(before)
    result = {
        "schema_version": "issue4453.paired_readiness.v1",
        "bootstrap": {"replicates": DEFAULT_BOOTSTRAP.replicates, "seed": DEFAULT_BOOTSTRAP.seed},
        "difference": "after - before, per question, clusters resampled within task",
        "before": {"model_files_sha256": rb["model_files_sha256"], "summary_completions_sha256": saved_b["completions_sha256"]},
        "after": {"model_files_sha256": ra["model_files_sha256"], "summary_completions_sha256": saved_a["completions_sha256"]},
        "overall": scope(keys),
        "a1": scope([k for k in keys if k[0] == "a1"]),
        "db_qa": scope([k for k in keys if k[0] == "db_qa"]),
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    o = result["overall"]
    for name in ("pass@1", "pass@64", "cover@0.25", "answer_entropy_nats", "token_entropy_nats"):
        e = o["scores"]["exact"][name]
        print(name, round(e["value"], 4), e["ci95"], e["questions"])
    for name in ("zero_variance_rate", "binary_zero_variance_rate", "truncation_rate"):
        e = o["diagnostics"][name]
        print(name, round(e["value"], 4), e["ci95"], e["questions"])
    assert all(
        v["value"] is None or math.isfinite(v["value"])
        for v in o["scores"]["exact"].values()
    )


if __name__ == "__main__":
    main()
