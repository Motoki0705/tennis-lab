"""Export seed-level development or fixed-test results from verified batch files."""

from __future__ import annotations

import argparse
import csv
import json
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import median
from typing import Any

FACTS = (
    "winner_side",
    "terminal_cause",
    "server_side",
    "score_before",
    "score_after",
    "scored_transition",
)
DETECTIONS = ("point_detection", "game_boundaries", "serve_detections")
METHODS = ("baseline", "connected_dp")


def _candidates(
    rows: list[dict[str, Any]], field: str
) -> dict[str, int | float | None]:
    counts = sorted(row[field] for row in rows)
    return {
        f"{field}_median": median(counts) if counts else None,
        f"{field}_p90": counts[ceil(0.9 * len(counts)) - 1] if counts else None,
        f"{field}_max": max(counts, default=None),
    }


def _metrics(
    case: dict[str, Any], receipt: dict[str, Any], method: str, split: str
) -> dict[str, Any]:
    report = case[method]
    group = report["groups"][split]
    rows = [
        row for row in report["rows"] if split == "overall" or row["split"] == split
    ]
    gaps = [
        gap
        for gap in case["progress"][method]["gaps"]
        if split == "overall" or gap["split"] == split
    ]
    edited = case["edits"]
    scored = report["groups"].keys() - {"overall"} if split == "overall" else {split}
    decision = receipt["decisions"][split] if method == "connected_dp" else {}
    return {
        "edited": len(edited),
        "edited_in_split": sum(
            bool(scored & {item["split"], item.get("next_split")}) for item in edited
        ),
        "eligible_edits": case["eligible"],
        "stops": len(gaps),
        "resume_eligible": sum(gap["eligible"] for gap in gaps),
        "resumed": sum(gap["resumed_at"] is not None for gap in gaps),
        "longest_gap": max((gap["length"] for gap in gaps), default=0),
        "whole_score_path_included": report.get("whole_score_path_included")
        if split == "overall"
        else None,
        "wrong_point_facts": sum(item["wrong"] for item in group["facts"].values()),
        "wrong_serve_facts": sum(
            item["wrong"] for item in group["serve_attempts"].values()
        ),
        **{
            f"{fact}_{metric}": group["facts"][fact][metric]
            for fact in FACTS
            for metric in (
                "eligible",
                "decided",
                "correct",
                "included",
                "wrong",
                "accuracy",
                "coverage",
                "false_confirmation_rate",
            )
        },
        **{
            f"{detection}_{metric}": group[detection][metric]
            for detection in DETECTIONS
            for metric in ("matched", "predicted", "reference", "precision", "recall")
        },
        **_candidates(rows, "score_after_candidates"),
        **_candidates(rows, "scored_transition_candidates"),
        "new_wrong_dp": len(decision["new_wrong"]) if decision else None,
        "passes": decision.get("passes"),
        "superior": decision.get("superior"),
    }


def export(batch_dir: Path, destination: Path, selected: tuple[str, ...] = ()) -> None:
    batch = json.loads((batch_dir / "batch.json").read_bytes())
    rows = []
    for name, receipt in batch["cases"].items():
        raw = (batch_dir / f"{name}.json").read_bytes()
        if sha256(raw).hexdigest() != receipt["report_sha256"]:
            raise ValueError(f"Case does not match batch receipt: {name}")
        case = json.loads(raw)
        for split in case["connected_dp"]["groups"]:
            if selected and split not in selected:
                continue
            for method in METHODS:
                rows.append(
                    {
                        "condition": name,
                        **case["condition"],
                        "split": split,
                        "method": method,
                        **_metrics(case, receipt, method, split),
                        **{
                            metric: case["execution"][metric]
                            for metric in (
                                "wall_seconds",
                                "cpu_seconds",
                                "peak_rss_kib",
                                "arcs",
                                "states",
                            )
                        },
                    }
                )
    if not rows or set(selected) - {row["split"] for row in rows}:
        raise ValueError(f"Split not scored in {batch_dir}: {selected}")
    with destination.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {
                key: f"{value:.6f}" if isinstance(value, float) else value
                for key, value in row.items()
            }
            for row in rows
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--split",
        choices=("overall", "train", "val", "test"),
        action="append",
        default=[],
    )
    args = parser.parse_args()
    export(args.batch, args.destination, tuple(args.split))
