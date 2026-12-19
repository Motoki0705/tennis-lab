"""Paired Greedy differences of post-RL thinking vs reference runs (#4453).

References: #3696 mixed SFT epoch-03 non-thinking tool-call Greedy (A1 raw.jsonl
+ metrics.json, DB QA predictions.jsonl) and #4018 Run A thinking Greedy at
1024 tokens (A1 samples.jsonl, DB QA predictions.jsonl). Each reference's
overall accuracy is rebuilt and checked against its saved metrics before the
per-question differences (post - reference) are bootstrapped by clip / match
point with the readiness bootstrap (2,000 draws, seed 0).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.tasks.event_vlm.db_qa.eval_vllm import extract_contact_tool_answer, load_val_records
from src.tasks.event_vlm.db_qa.scoring import score_answer
from src.tasks.event_vlm.evaluation.pass_at_k import _parse_sample
from src.tasks.event_vlm.evaluation.scoring import _parse_row, read_raw
from src.tasks.event_vlm.rl_readiness.aggregation import DEFAULT_BOOTSTRAP, _estimates
from src.tasks.event_vlm.sft.release import Release


def close(a, b):
    return abs(a - b) <= 1e-6


def from_samples(path: Path) -> dict:
    out = {}
    for line in (path / "samples.jsonl").open():
        row = json.loads(line)
        if len(row["samples"]) != 1:
            raise ValueError("Greedy samples expected")
        p = _parse_sample(row["samples"][0], enable_thinking=True)
        resolved = row["gt_status"] == "resolved"
        ok = p.label is not None and p.label.status == "resolved"
        out[row["candidate_id"]] = {
            "kind": (float(ok and p.label.kind == row["gt_kind"]) if resolved else None),
            "subtype": (
                float(ok and p.label.kind == row["gt_kind"] and p.label.subtype == row["gt_subtype"])
                if resolved
                else None
            ),
        }
    return out


def from_raw(raw: Path) -> dict:
    out = {}
    for row in read_raw(raw):
        p = _parse_row(row)
        resolved = row.reference.status == "resolved"
        ok = p.status == "resolved"
        out[row.candidate_id] = {
            "kind": float(ok and p.label.kind == row.reference.kind) if resolved else None,
            "subtype": float(ok and p.label.subtype == row.reference.subtype) if resolved else None,
        }
    return out


def db_values(path: Path, by_id, *, tool_call: bool = False) -> dict:
    """Score saved predictions; the #3696 non-thinking run saved submit_contact XML."""
    out = {}
    for line in (path / "predictions.jsonl").open():
        row = json.loads(line)
        rec = by_id[row["question_id"]]
        pred = row["prediction"]
        if tool_call and rec.answer.answer_type == "contact_a1":
            pred = extract_contact_tool_answer(row["raw_text"], enable_thinking=False)
        out[row["question_id"]] = {"accuracy": float(score_answer(rec.answer, pred)[0])}
    if out.keys() != by_id.keys():
        raise ValueError(f"DB QA question set differs: {path}")
    saved = json.loads((path / "summary.json").read_bytes())["overall"]["accuracy"]
    if not close(round(mean(out, "accuracy"), 6), saved):
        raise ValueError(f"DB QA accuracy differs from summary: {path}")
    return out


def mean(values, key):
    v = [x[key] for x in values.values() if x[key] is not None]
    return sum(v) / len(v)


def diff(post, ref, clusters, task):
    if post.keys() != ref.keys():
        raise ValueError("candidate sets differ")
    rows = []
    for key in sorted(post):
        rows.append(
            (
                (task, clusters[key]),
                {k: None if post[key][k] is None else post[key][k] - ref[key][k] for k in post[key]},
            )
        )
    return _estimates(rows, DEFAULT_BOOTSTRAP)


def main() -> None:
    p = argparse.ArgumentParser()
    for name in ("a1-dataset", "db-qa-jsonl", "post-a1", "post-db", "sft-a1-raw", "sft-a1-metrics", "sft-db", "runa-a1", "runa-db", "runa-a1-summary", "runa-db-summary"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--a1-sha256", required=True)
    p.add_argument("--db-qa-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    release = Release.load(a.a1_dataset, a.a1_dataset, a.a1_sha256)
    clips = {r.candidate.candidate_id: r.candidate.clip_id for r in release.evaluation("val")}
    records = load_val_records(a.db_qa_jsonl, expected_sha256=a.db_qa_sha256)
    by_id = {r.question_id: r for r in records}
    points = {q: r.match_point_key for q, r in by_id.items()}

    post_a1, sft_a1, runa_a1 = from_samples(a.post_a1), from_raw(a.sft_a1_raw), from_samples(a.runa_a1)
    metrics = json.loads(a.sft_a1_metrics.read_bytes())["overall"]
    for key in ("kind", "subtype"):
        if not close(mean(sft_a1, key), metrics[key]["accuracy"]):
            raise ValueError(f"#3696 A1 {key} differs from metrics.json")
    runa = json.loads(a.runa_a1_summary.read_bytes())["overall"]
    for key in ("kind", "subtype"):
        if not close(round(mean(runa_a1, key), 6), runa[key]["pass@1"]):
            raise ValueError(f"Run A A1 {key} differs from summary")
    post_db, runa_db = db_values(a.post_db, by_id), db_values(a.runa_db, by_id)
    sft_db = db_values(a.sft_db, by_id, tool_call=True)
    result = {
        "schema_version": "issue4453.paired_vs_reference.v1",
        "bootstrap": {"replicates": DEFAULT_BOOTSTRAP.replicates, "seed": DEFAULT_BOOTSTRAP.seed},
        "difference": "post-RL thinking Greedy (5120 tok) - reference Greedy, per question",
        "values": {
            "post": {"a1_kind": mean(post_a1, "kind"), "a1_subtype": mean(post_a1, "subtype"), "db_qa": mean(post_db, "accuracy")},
            "sft_nonthinking_ep03": {"a1_kind": mean(sft_a1, "kind"), "a1_subtype": mean(sft_a1, "subtype"), "db_qa": mean(sft_db, "accuracy")},
            "runa_thinking_1024": {"a1_kind": mean(runa_a1, "kind"), "a1_subtype": mean(runa_a1, "subtype"), "db_qa": mean(runa_db, "accuracy")},
        },
        "vs_sft_nonthinking_ep03": {
            "a1": diff(post_a1, sft_a1, clips, "a1"),
            "db_qa": diff(post_db, sft_db, points, "db_qa"),
        },
        "vs_runa_thinking_1024": {
            "a1": diff(post_a1, runa_a1, clips, "a1"),
            "db_qa": diff(post_db, runa_db, points, "db_qa"),
        },
    }
    a.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["values"], indent=1))
    for ref in ("vs_sft_nonthinking_ep03", "vs_runa_thinking_1024"):
        for task in ("a1", "db_qa"):
            print(ref, task, {k: (round(v["value"], 4), [round(x, 4) for x in v["ci95"]]) for k, v in result[ref][task].items()})


if __name__ == "__main__":
    main()
