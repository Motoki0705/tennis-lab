"""Score historical saved pass@k samples."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from src.tasks.event_vlm.contact_tool import (
    ContactToolError,
    parse_contact_tool,
    split_thinking_completion,
)

from .scoring import Prediction, parse_prediction


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator for pass@k given n samples with c correct."""
    if n <= 0 or k <= 0 or k > n:
        raise ValueError(f"Invalid pass@k parameters: n={n}, c={c}, k={k}")
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def _parse_sample(raw_text: str, *, enable_thinking: bool = False) -> Prediction:
    cleaned = raw_text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    think_ok, _, answer = split_thinking_completion(
        cleaned, enable_thinking=enable_thinking
    )
    if not think_ok:
        return Prediction("parse_error")
    try:
        return parse_prediction(parse_contact_tool(answer))
    except ContactToolError:
        return Prediction("parse_error")


def _aggregate_group(
    rows: Sequence[Mapping[str, Any]],
    ks: Sequence[int],
) -> dict[str, Any]:
    total = len(rows)
    if total == 0:
        return {"count": 0}

    resolved_rows = [r for r in rows if r["gt_status"] == "resolved"]
    n_samples = len(rows[0]["samples"])

    def _metric_block(
        subset: Sequence[Mapping[str, Any]], match_key: str
    ) -> dict[str, Any]:
        if not subset:
            return {"support": 0}
        pass_k = {
            f"pass@{k}": round(
                sum(
                    compute_pass_at_k(len(r["samples"]), int(r[match_key]), k)
                    for r in subset
                )
                / len(subset),
                6,
            )
            for k in ks
            if k <= n_samples
        }
        maj_key = f"maj_{match_key}"
        maj_acc = round(sum(1 for r in subset if r[maj_key]) / len(subset), 6)
        return {
            "support": len(subset),
            **pass_k,
            "majority_vote": maj_acc,
        }

    total_samples = sum(len(r["samples"]) for r in rows)
    total_parse_errors = sum(int(r["parse_errors"]) for r in rows)
    total_think_closed = sum(int(r.get("think_closed", 0)) for r in rows)
    avg_unique = sum(int(r["unique_predictions"]) for r in rows) / total

    result: dict[str, Any] = {
        "count": total,
        "n_samples": n_samples,
        "parse_error_rate": round(total_parse_errors / total_samples, 6)
        if total_samples
        else 0.0,
        "invalid_labels": sum(int(row["invalid_labels"]) for row in rows),
        "avg_unique_predictions": round(avg_unique, 4),
        "kind": _metric_block(resolved_rows, "kind_correct"),
        "subtype": _metric_block(resolved_rows, "subtype_correct"),
        "exact": _metric_block(rows, "exact_correct"),
    }
    if any("think_closed" in r for r in rows):
        result["think_closed_rate"] = (
            round(total_think_closed / total_samples, 6) if total_samples else 0.0
        )
    return result


def score_pass_at_k_rows(
    rows: Sequence[Mapping[str, Any]],
    ks: Sequence[int] = (1, 4, 8, 16),
    *,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Score per-candidate multi-sample outputs into overall and by_source pass@k."""
    scored: list[dict[str, Any]] = []
    for row in rows:
        gt_status = row["gt_status"]
        gt_kind = row.get("gt_kind")
        gt_subtype = row.get("gt_subtype")
        samples: Sequence[str] = row["samples"]
        parsed = [
            _parse_sample(text, enable_thinking=enable_thinking) for text in samples
        ]
        parse_errors = sum(p.status == "parse_error" for p in parsed)
        valid = [
            (p.label.status, p.label.kind, p.label.subtype)
            for p in parsed
            if p.label is not None
        ]

        kind_c = sum(
            1
            for p in valid
            if gt_status == "resolved" and p[0] == "resolved" and p[1] == gt_kind
        )
        sub_c = sum(
            1
            for p in valid
            if gt_status == "resolved"
            and p[0] == "resolved"
            and p[1] == gt_kind
            and p[2] == gt_subtype
        )
        exact_c = sum(
            1
            for p in valid
            if p[0] == gt_status and p[1] == gt_kind and p[2] == gt_subtype
        )

        # Deterministic majority vote (tie-broken by first appearance in valid).
        if valid:
            counts = Counter(valid)
            maj_pred = max(counts.items(), key=lambda kv: kv[1])[0]
            maj_kind = (
                gt_status == "resolved"
                and maj_pred[0] == "resolved"
                and maj_pred[1] == gt_kind
            )
            maj_sub = maj_kind and maj_pred[2] == gt_subtype
            maj_exact = (
                maj_pred[0] == gt_status
                and maj_pred[1] == gt_kind
                and maj_pred[2] == gt_subtype
            )
        else:
            maj_kind = False
            maj_sub = False
            maj_exact = False

        entry: dict[str, Any] = {
            "candidate_id": row["candidate_id"],
            "source": row["source"],
            "gt_status": gt_status,
            "samples": samples,
            "parse_errors": parse_errors,
            "invalid_labels": sum(p.status == "invalid_label" for p in parsed),
            "unique_predictions": len(set(valid)),
            "kind_correct": kind_c,
            "subtype_correct": sub_c,
            "exact_correct": exact_c,
            "maj_kind_correct": maj_kind,
            "maj_subtype_correct": maj_sub,
            "maj_exact_correct": maj_exact,
        }
        if enable_thinking:
            entry["think_closed"] = sum(
                split_thinking_completion(text, enable_thinking=True)[0]
                for text in samples
            )
        scored.append(entry)

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in scored:
        by_source[str(item["source"])].append(item)

    return {
        "schema_version": "event_vlm.pass_at_k.v1",
        "overall": _aggregate_group(scored, ks),
        "by_source": {
            src: _aggregate_group(items, ks) for src, items in sorted(by_source.items())
        },
    }
