"""Breakdowns and paired differences for the 5120-token full val runs (#4453).

A1: per true kind / subtype accuracy, Greedy macro-F1 with the evaluator's
formula, and cluster (clip) bootstrap intervals of after - before for kind,
subtype and exact metrics. DB QA: tier breakdown for sampled runs and cluster
(match point) bootstrap intervals of after - before. Every rebuilt overall
value is checked against the run's saved summary.json.

Usage (repo checkout on PYTHONPATH):
  python paired_val.py --a1-dataset DIR --a1-sha256 SHA --db-qa-jsonl FILE \
      --db-qa-sha256 SHA --runs RUNS.json --output OUT.json
RUNS.json maps {"a1-greedy": {"before": dir, "after": dir}, ...}; each dir
holds samples.jsonl or predictions.jsonl and summary.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.tasks.event_vlm.db_qa.eval_vllm import load_val_records
from src.tasks.event_vlm.db_qa.scoring import (
    score_answer,
    score_predictions,
    score_sampled_predictions,
)
from src.tasks.event_vlm.evaluation.pass_at_k import _parse_sample, score_pass_at_k_rows
from src.tasks.event_vlm.rl_readiness.aggregation import DEFAULT_BOOTSTRAP, _estimates
from src.tennis_scene.ball_event_labels import EVENT_CLASSES_V4, EVENT_SUBTYPES_V4
from src.tasks.event_vlm.sft.release import Release
from src.utils.sampling_metrics import compute_pass_at_k


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6


def a1_rows(run_dir: Path) -> dict[str, dict]:
    rows = read_jsonl(run_dir / "samples.jsonl")
    return {row["candidate_id"]: row for row in rows}


def a1_candidate_values(row: dict) -> dict:
    """Per-candidate scores with the exact rules of score_pass_at_k_rows."""
    parsed = [_parse_sample(t, enable_thinking=True) for t in row["samples"]]
    valid = [
        (p.label.status, p.label.kind, p.label.subtype)
        for p in parsed
        if p.label is not None
    ]
    status, kind, subtype = row["gt_status"], row.get("gt_kind"), row.get("gt_subtype")
    n = len(row["samples"])
    kc = sum(1 for p in valid if status == "resolved" and p[0] == "resolved" and p[1] == kind)
    sc = sum(
        1
        for p in valid
        if status == "resolved" and p[0] == "resolved" and p[1] == kind and p[2] == subtype
    )
    ec = sum(1 for p in valid if p == (status, kind, subtype))
    if valid:
        maj = max(Counter(valid).items(), key=lambda kv: kv[1])[0]
        mk = status == "resolved" and maj[0] == "resolved" and maj[1] == kind
        ms = mk and maj[2] == subtype
        me = maj == (status, kind, subtype)
    else:
        mk = ms = me = False
    resolved = status == "resolved"
    values = {
        "exact_pass@1": compute_pass_at_k(n, ec, 1),
        "exact_majority_vote": float(me),
        f"exact_pass@{n}": compute_pass_at_k(n, ec, n),
        "kind_pass@1": compute_pass_at_k(n, kc, 1) if resolved else None,
        "kind_majority_vote": float(mk) if resolved else None,
        f"kind_pass@{n}": compute_pass_at_k(n, kc, n) if resolved else None,
        "subtype_pass@1": compute_pass_at_k(n, sc, 1) if resolved else None,
        "subtype_majority_vote": float(ms) if resolved else None,
        f"subtype_pass@{n}": compute_pass_at_k(n, sc, n) if resolved else None,
        "parse_error_rate": sum(p.status == "parse_error" for p in parsed) / n,
        "truncation_rate": sum(r == "length" for r in row["finish_reasons"]) / n,
        "mean_generated_tokens": sum(row["generated_tokens"]) / n,
    }
    return {"values": values, "first": parsed[0]}


def macro_f1(rows: list[dict], firsts: dict, field: str, labels) -> dict:
    """Replicate evaluation.scoring._classification on the first (Greedy) sample."""
    pairs: Counter = Counter()
    for row in rows:
        if row["gt_status"] != "resolved":
            continue
        truth = row["gt_kind"] if field == "kind" else row["gt_subtype"]
        p = firsts[row["candidate_id"]]
        pred = getattr(p.label, field) if p.status == "resolved" else p.status
        pairs[truth, pred] += 1
    per_class, f1s = {}, []
    for label in labels:
        support = sum(v for (t, _), v in pairs.items() if t == label)
        predicted = sum(pairs[t, label] for t in labels)
        correct = pairs[label, label]
        f1 = 2 * correct / (support + predicted) if support + predicted else None
        per_class[label] = {
            "support": support,
            "predicted": predicted,
            "recall": correct / support if support else None,
            "precision": correct / predicted if predicted else None,
            "f1": f1,
        }
        if support:
            f1s.append(f1)
    return {
        "accuracy": sum(pairs[l, l] for l in labels) / pairs.total(),
        "macro_f1": sum(f for f in f1s if f is not None) / len(f1s),
        "per_class": per_class,
    }


def a1_section(name: str, before_dir: Path, after_dir: Path, clips: dict) -> dict:
    out: dict = {}
    per_run = {}
    for label, run_dir in (("before", before_dir), ("after", after_dir)):
        rows = a1_rows(run_dir)
        summary = json.loads((run_dir / "summary.json").read_bytes())
        n = len(next(iter(rows.values()))["samples"])
        ks = (1, 8) if n == 8 else (1,)
        rebuilt = score_pass_at_k_rows(list(rows.values()), ks=ks, enable_thinking=True)
        for metric in ("kind", "subtype", "exact"):
            for key, value in rebuilt["overall"][metric].items():
                if not close(value, summary["overall"][metric][key]):
                    raise ValueError(f"{name} {label} {metric} {key} differs from summary")
        values = {cid: a1_candidate_values(row) for cid, row in rows.items()}
        by_kind, by_subtype = defaultdict(list), defaultdict(list)
        for row in rows.values():
            if row["gt_status"] == "resolved":
                by_kind[row["gt_kind"]].append(row)
                by_subtype[f'{row["gt_kind"]}/{row["gt_subtype"]}'].append(row)
        firsts = {cid: v["first"] for cid, v in values.items()}
        run_out = {
            "n_samples": n,
            "overall": rebuilt["overall"],
            "by_source": rebuilt["by_source"],
            "by_kind": {
                k: score_pass_at_k_rows(v, ks=ks, enable_thinking=True)["overall"]
                for k, v in sorted(by_kind.items())
            },
            "by_subtype": {
                k: score_pass_at_k_rows(v, ks=ks, enable_thinking=True)["overall"]
                for k, v in sorted(by_subtype.items())
            },
        }
        if n == 1:
            run_out["kind_classification"] = macro_f1(list(rows.values()), firsts, "kind", EVENT_CLASSES_V4)
            run_out["subtype_classification"] = macro_f1(list(rows.values()), firsts, "subtype", EVENT_SUBTYPES_V4)
        out[label] = run_out
        per_run[label] = (rows, values)
    (rows_b, vals_b), (rows_a, vals_a) = per_run["before"], per_run["after"]
    if rows_b.keys() != rows_a.keys():
        raise ValueError(f"{name}: candidate sets differ")
    for cid in rows_b:
        rb, ra = rows_b[cid], rows_a[cid]
        if (rb["gt_status"], rb.get("gt_kind"), rb.get("gt_subtype"), rb["source"]) != (
            ra["gt_status"], ra.get("gt_kind"), ra.get("gt_subtype"), ra["source"]
        ):
            raise ValueError(f"{name}: reference differs for {cid}")

    def diffs(keys):
        result = []
        for cid in keys:
            b, a = vals_b[cid]["values"], vals_a[cid]["values"]
            result.append(
                (("a1", clips[cid]), {k: None if b[k] is None or a[k] is None else a[k] - b[k] for k in b})
            )
        return result

    out["difference"] = {"overall": _estimates(diffs(sorted(rows_b)), DEFAULT_BOOTSTRAP)}
    for source in sorted({r["source"] for r in rows_b.values()}):
        keys = sorted(c for c, r in rows_b.items() if r["source"] == source)
        out["difference"][f"source:{source}"] = _estimates(diffs(keys), DEFAULT_BOOTSTRAP)
    return out


def db_section(name: str, before_dir: Path, after_dir: Path, records) -> dict:
    by_id = {r.question_id: r for r in records}
    out: dict = {}
    per_q = {}
    for label, run_dir in (("before", before_dir), ("after", after_dir)):
        rows = {r["question_id"]: r for r in read_jsonl(run_dir / "predictions.jsonl")}
        summary = json.loads((run_dir / "summary.json").read_bytes())
        if rows.keys() != by_id.keys():
            raise ValueError(f"{name} {label}: question set differs")
        values = {}
        if "samples" in next(iter(rows.values())):
            preds = {q: [s["prediction"] for s in r["samples"]] for q, r in rows.items()}
            n = len(next(iter(preds.values())))
            rebuilt = score_sampled_predictions(records, preds, n=n)
            for key, value in rebuilt["overall"].items():
                if not close(value, summary["overall"][key]):
                    raise ValueError(f"{name} {label} {key} differs from summary")
            tiers = defaultdict(list)
            for r in records:
                tiers[r.provenance_tier].append(r)
            rebuilt["by_provenance_tier"] = {
                t: score_sampled_predictions(rs, preds, n=n)["overall"] for t, rs in sorted(tiers.items())
            }
            for q, samples in preds.items():
                rec = by_id[q]
                c = sum(score_answer(rec.answer, s, round_parsed_seconds=False)[0] for s in samples)
                one = score_sampled_predictions([rec], {q: samples}, n=n)["overall"]
                values[q] = {
                    "pass@1": compute_pass_at_k(n, c, 1),
                    "majority_vote": one["majority_vote"],
                    f"pass@{n}": compute_pass_at_k(n, c, n),
                    "truncation_rate": sum(s["finish_reason"] == "length" for s in rows[q]["samples"]) / n,
                    "mean_generated_tokens": sum(s["generated_tokens"] for s in rows[q]["samples"]) / n,
                }
        else:
            preds = {q: r["prediction"] for q, r in rows.items()}
            rebuilt = score_predictions(records, preds)
            if not close(rebuilt["overall"]["accuracy"], summary["overall"]["accuracy"]):
                raise ValueError(f"{name} {label} accuracy differs from summary")
            for q, pred in preds.items():
                correct, parse_error, _, _ = score_answer(by_id[q].answer, pred)
                values[q] = {
                    "accuracy": float(correct),
                    "parse_error_rate": float(parse_error),
                    "truncation_rate": float(rows[q]["finish_reason"] == "length"),
                    "mean_generated_tokens": float(rows[q]["generated_tokens"]),
                }
        out[label] = rebuilt
        per_q[label] = values

    def diffs(keys):
        return [
            (("db_qa", by_id[q].match_point_key), {k: per_q["after"][q][k] - per_q["before"][q][k] for k in per_q["before"][q]})
            for q in keys
        ]

    keys = sorted(by_id)
    out["difference"] = {"overall": _estimates(diffs(keys), DEFAULT_BOOTSTRAP)}
    for qtype in sorted({r.question_type for r in records}):
        out["difference"][f"question_type:{qtype}"] = _estimates(
            diffs([q for q in keys if by_id[q].question_type == qtype]), DEFAULT_BOOTSTRAP
        )
    for tier in sorted({r.provenance_tier for r in records}):
        out["difference"][f"tier:{tier}"] = _estimates(
            diffs([q for q in keys if by_id[q].provenance_tier == tier]), DEFAULT_BOOTSTRAP
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a1-dataset", type=Path, required=True)
    parser.add_argument("--a1-sha256", required=True)
    parser.add_argument("--db-qa-jsonl", type=Path, required=True)
    parser.add_argument("--db-qa-sha256", required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = json.loads(args.runs.read_text())
    release = Release.load(args.a1_dataset, args.a1_dataset, args.a1_sha256)
    clips = {row.candidate.candidate_id: row.candidate.clip_id for row in release.evaluation("val")}
    records = load_val_records(args.db_qa_jsonl, expected_sha256=args.db_qa_sha256)
    result = {
        "schema_version": "issue4453.paired_val.v1",
        "bootstrap": {"replicates": DEFAULT_BOOTSTRAP.replicates, "seed": DEFAULT_BOOTSTRAP.seed},
        "difference": "after - before per question; clusters are A1 clips or DB QA match points",
    }
    for name, pair in runs.items():
        before, after = Path(pair["before"]), Path(pair["after"])
        result[name] = (
            a1_section(name, before, after, clips)
            if name.startswith("a1")
            else db_section(name, before, after, records)
        )
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + "\n")
    for name in runs:
        d = result[name]["difference"]["overall"]
        print(name, {k: (round(v["value"], 4), [round(x, 4) for x in v["ci95"]] if v["ci95"] else None) for k, v in d.items()})


if __name__ == "__main__":
    main()
