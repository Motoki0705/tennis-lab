"""Recompute paired-subset summaries from verified #4854 scores and HF entropy."""

import argparse
import hashlib
import json
from pathlib import Path

from src.tasks.event_vlm.rl.rewards import RewardBreakdown
from src.tasks.event_vlm.rl_readiness.aggregation import summarize, summarize_question
from src.tasks.event_vlm.rl_readiness.grading import CompletionGrade
from src.tasks.event_vlm.rl_readiness.records import (
    RunRequest,
    TokenEntropyRecord,
    question_ids_sha256,
)
from src.tasks.event_vlm.rl_readiness.references import load_scoring_questions


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def replay(data, a1, db, target):
    scored = data / "scored"
    summary = json.loads((scored / "summary.json").read_bytes())
    request = RunRequest.model_validate(summary["run_request"])
    manifest = data / "val_manifest.json"
    questions = load_scoring_questions(
        request, manifest_path=manifest, a1_dataset=a1, db_qa_jsonl=db
    )
    pilot = json.loads(manifest.read_bytes())["pilot"]
    keep = {(task, q) for task, ids in pilot["question_ids"].items() for q in ids}
    assert len(questions) == 317 and len(keep) == 112
    assert question_ids_sha256(keep) == pilot["question_ids_sha256"]
    assert request.split == "val" and request.n_samples == 64
    paths = [scored / "scored_completions.jsonl", data / "entropy/entropy.jsonl"]
    assert digest(paths[0]) == summary["scored_completions_sha256"]
    assert digest(paths[1]) == summary["entropy_sha256"]
    grades, entropy = {}, {}
    with paths[0].open() as handle:
        for line in handle:
            row = json.loads(line)
            idx = row["sample_index"]
            key = row["task"], row["question_id"], idx
            assert (
                row["split"] == "val"
                and row["group_index"] == idx // 8
                and key not in grades
            )
            grade = row["grade"]
            for name in ("category", "kind_category"):
                if isinstance(grade[name], list):
                    grade[name] = tuple(grade[name])
            grade["reward"] = RewardBreakdown(**grade["reward"])
            grades[key] = CompletionGrade(**grade)
    with paths[1].open() as handle:
        for line in handle:
            token = TokenEntropyRecord.model_validate_json(line)
            key = token.task, token.question_id, token.sample_index
            assert token.split == "val" and key not in entropy
            assert token.total.token_count == grades[key].token_count
            entropy[key] = token
    rows = []
    for question in questions:
        keys = [(*question.key, i) for i in range(64)]
        rows.append(
            summarize_question(
                question,
                [grades.pop(k) for k in keys],
                token_entropy=[entropy.pop(k) for k in keys],
            )
        )
    assert not grades and not entropy
    for name, value in json.loads(json.dumps(summarize(rows))).items():
        if summary[name] != value:
            raise ValueError(f"Quarter summary differs in {name}")
    paired = [row for row in rows if row.question.key in keep]
    assert len(paired) == len(keep)
    subset = summarize(paired)
    subset["question_ids_sha256"] = pilot["question_ids_sha256"]
    subset["quarter_summary_sha256"] = digest(scored / "summary.json")
    target.write_text(
        json.dumps(subset, sort_keys=True, allow_nan=False, separators=(",", ":"))
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "a1_dataset", "db_qa_val", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    replay(args.results, args.a1_dataset, args.db_qa_val, args.destination)
