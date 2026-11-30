"""Validate the score totals against clip-level evidence and export the split tables."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.utils.checksum import dual_sha256

SPLITS = ("train", "val", "train_val")
SCORE_FIELDS = ("references", "decided", "correct", "false_confirmed", "unverifiable")
DECISIONS = ("terminal_cause", "winner_team")


def tally(rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> dict[str, int]:
    return {key: sum(row[key] for row in rows) for key in fields}


def check_summary(
    summary: Mapping[str, Any],
    clips: Sequence[Mapping[str, Any]],
    label: str,
) -> None:
    rules = summary["rules"]
    per_clip = [clip["rules"] for clip in clips]
    for field in DECISIONS:
        actual = tally([row[field] for row in per_clip], SCORE_FIELDS)
        if actual != {k: rules[field][k] for k in SCORE_FIELDS}:
            raise ValueError(f"{label}: {field} totals differ from clip evidence")
        holds = sum(summary["holds"][field].values())
        unmatched = sum(row["point_iou"] is None for row in per_clip)
        decided = rules[field]["decided"]
        if not unmatched <= holds <= len(clips) or not len(clips) - holds <= decided:
            raise ValueError(f"{label}: {field} has incompatible point and hold counts")
    for field in SCORE_FIELDS:
        if rules["terminal_and_winner"][field] != sum(
            rules[key][field] for key in DECISIONS
        ):
            raise ValueError(f"{label}: combined point score differs from its columns")
    if (
        summary["clips"] != len(clips)
        or rules["attempts"]["matched"]
        != sum(row["matched_attempts"] for row in per_clip)
        or rules["attempts"]["references"]
        != sum(row["reference_attempts"] for row in per_clip)
        or summary["placed_gaps"] != sum(clip["placed_gaps"] for clip in clips)
    ):
        raise ValueError(
            f"{label}: clip, serve, or placed-gap totals differ from evidence"
        )
    for field, totals in summary["holds"].items():
        holds_by_reason: Counter[str] = Counter()
        for clip in clips:
            holds_by_reason.update(clip["holds"][field])
        if dict(holds_by_reason) != totals:
            raise ValueError(f"{label}: {field} hold reasons differ from clip evidence")


def decisions_row(
    spec: Mapping[str, Any], split: str, summary: Mapping[str, Any]
) -> dict[str, Any]:
    rules = summary["rules"]
    row = {
        "condition": spec["name"],
        "family": spec["family"],
        "value": spec["value"],
        "seed": spec["seed"],
        "track": spec["track"],
        "placement": spec["placement"],
        "event": spec["event"],
        "split": split,
        "clips": summary["clips"],
        "points_matched": rules["points"]["matched"],
        "points_predicted": rules["points"]["predicted"],
        "attempts_matched": rules["attempts"]["matched"],
        "attempts_reference": rules["attempts"]["references"],
        "attempts_predicted": rules["attempts"]["predicted"],
    }
    row.update(
        {
            f"{kind}_{field}": rules[kind][field]
            for kind in DECISIONS
            for field in SCORE_FIELDS
        }
    )
    return {
        **row,
        "combined_false_confirmed_rate": rules["terminal_and_winner"][
            "false_confirmed_rate"
        ],
        "retains_decisions": int(summary["retains_decisions"]),
        "placed_gaps": summary["placed_gaps"],
        "terminal_holds": json.dumps(
            summary["holds"]["terminal_cause"], separators=(",", ":")
        ),
        "winner_holds": json.dumps(
            summary["holds"]["winner_team"], separators=(",", ":")
        ),
        "all_point_holds": json.dumps(
            summary["holds"]["all_predicted_points"], separators=(",", ":")
        ),
    }


def coverage_rows(
    name: str, scopes: Sequence[str], summary: Mapping[str, Any]
) -> list[dict[str, Any]]:
    rows = []
    for scope in ("clip", *scopes):
        ball = summary["coverage"][scope]
        observed = ball["observed"]
        spans = summary["continuity"].get(scope, {})
        rows.append(
            {
                "condition": name,
                "scope": scope,
                "reference_frames": ball["reference_frames"],
                "recalled_frames": observed["recalled_frames"],
                "recall": observed["recall"],
                "position_error_median_m": observed["position_error_median_m"],
                "position_error_p90_m": observed["position_error_p90_m"],
                "spans": spans.get("spans"),
                "continuous_spans": spans.get("continuous_spans"),
                "longest_gap_p90_frames": spans.get("longest_gap_p90_frames"),
                "longest_gap_frames": spans.get("longest_gap_frames"),
            }
        )
    return rows


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    evidence = output / "per-clip.json"
    if dual_sha256(evidence) != report["per_clip_sha256"]:
        raise ValueError("Clip-level scoring evidence differs from its SHA-256")
    clips = json.loads(evidence.read_text(encoding="utf-8"))
    if Counter(item["split"] for item in clips.values()) != report["clip_counts"]:
        raise ValueError("Clip evidence does not match the registered split")
    grouped = {
        split: [
            item["conditions"]
            for item in clips.values()
            if split == "train_val" or item["split"] == split
        ]
        for split in SPLITS
    }
    scores: list[dict[str, Any]] = []
    coverage: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    for spec in report["design"]:
        key = spec["name"]
        for split, group in grouped.items():
            summary = report["conditions"][key][split]
            check_summary(summary, [item[key] for item in group], f"{key}/{split}")
            scores.append(decisions_row(spec, split, summary))
            coverage[split].extend(coverage_rows(key, report["c9_windows"], summary))
    write_csv(output / "condition-results.csv", scores)
    for split, rows in coverage.items():
        write_csv(output / f"coverage-{split}.csv", rows)
    print(
        f"Verified and exported {len(scores)} condition/split rows and {sum(map(len, coverage.values()))} coverage rows",
        flush=True,
    )


if __name__ == "__main__":
    main()
