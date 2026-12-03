"""Store the comparison receipts and compact metrics from the saved reports."""

from __future__ import annotations

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any

METHODS = ("baseline", "forward_dp", "connected_dp")
CONDITIONS = {
    (boundaries, opening, identity)
    for boundaries, opening in (
        ("observed", "unknown"),
        ("observed", "c2"),
        ("oracle_clip", "c2"),
    )
    for identity in ("match_default", "gt_id")
}
FACT_FIELDS = (
    "population",
    "eligible",
    "emitted",
    "with_candidates",
    "decided",
    "correct",
    "wrong",
    "included",
    "accuracy",
    "coverage",
    "output_coverage",
    "false_confirmation_rate",
    "wrong_fraction",
    "single_correct_rate",
    "candidate_inclusion_rate",
)
CLIP_FIELDS = (
    "clip_id",
    "split",
    "predicted_points",
    "matched_point",
    "matched_attempts",
    "score_after_candidates",
    "rule_only_score_after_candidates",
    "score_after_ratio",
    "score_after_bounds",
    "score_after_included",
    "score_after_unique",
    "scored_transition_candidates",
    "reference_transition_included",
    "scored_transition_included",
    "winner_side_correct",
    "winner_side_held",
    "connected_score_edges",
    "score_edges",
    "holds",
    "point_holds",
    "score_holds",
    "wrong",
    "reference_provenance",
    "reference_confidence",
)


def _read(path: Path) -> tuple[dict[str, Any], str]:
    data = path.read_bytes()
    return json.loads(data), sha256(data).hexdigest()


def _condition(report: dict[str, Any]) -> tuple[str, str, str]:
    row = report["condition"]
    return row["boundaries"], row["opening"], row["identity"]


def _facts(group: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    rows = [
        (section, key, fact)
        for section in ("facts", "serve_attempts", "terminal_cause_by_provenance")
        for key, fact in group.get(section, {}).items()
    ]
    rows.append(
        (
            "confidence",
            "high_confidence_terminal_cause",
            group["high_confidence_terminal_cause"],
        )
    )
    return rows


def summarize(
    development: Path, final: Path, output: Path, selection_file: Path
) -> None:
    dev, dev_digest = _read(development)
    selection = json.loads(selection_file.read_text())
    if (
        dev["scope"] != "development"
        or dev["source_head"] != selection["development_head"]
        or dev_digest != selection["development_report_sha256"]
        or any(row["split"] == "test" for name in METHODS for row in dev[name]["rows"])
    ):
        raise ValueError("The development receipt disagrees with the frozen selection")
    reports = [_read(path) for path in sorted(final.glob("*.json"))]
    if (
        len(reports) != len(CONDITIONS)
        or {_condition(report) for report, _ in reports} != CONDITIONS
    ):
        raise ValueError("Provide exactly the six final condition receipts")
    if len({report["source_head"] for report, _ in reports}) != 1:
        raise ValueError("The final condition receipts must share one source revision")
    summary: dict[str, Any] = {
        "development": {
            "source_head": dev["source_head"],
            "sha256": dev_digest,
            "execution": dev["execution"],
            "adoption": dev["adoption"],
            "weighted": [
                {key: value for key, value in item.items() if key != "rows"}
                for item in dev["weighted"]
            ],
        },
        "conditions": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    with (
        (output / "facts.csv").open("w", newline="", encoding="utf-8") as fact_file,
        (output / "points.csv").open("w", newline="", encoding="utf-8") as points_file,
    ):
        facts = csv.writer(fact_file, lineterminator="\n")
        points = csv.writer(points_file, lineterminator="\n")
        facts.writerow(
            ("condition", "method", "split", "section", "metric", *FACT_FIELDS)
        )
        points.writerow(("condition", "method", *CLIP_FIELDS))
        for report, digest in reports:
            key = "-".join(_condition(report))
            if (
                report["scope"] != "final"
                or report["plan_commit"] != selection["plan_commit"]
                or any(len(report[name]["rows"]) != 69 for name in METHODS)
                or [
                    (item["player_weight"], item["repair_weight"])
                    for item in report["weighted"]
                ]
                != [(selection["player_weight"], selection["repair_weight"])]
            ):
                raise ValueError(
                    f"{key}: final condition differs from the frozen selection"
                )
            comparison = {}
            for name in METHODS:
                result = report[name]
                comparison[name] = {
                    "whole_score_path_included": result["whole_score_path_included"],
                    "median_score_after_candidates": median(
                        row["score_after_candidates"] for row in result["rows"]
                    ),
                    "max_score_after_candidates": max(
                        row["score_after_candidates"] for row in result["rows"]
                    ),
                    "groups": {},
                }
                if "timing" in result:
                    comparison[name]["timing"] = result["timing"]
                for split, group in result["groups"].items():
                    for section, metric, fact in _facts(group):
                        facts.writerow(
                            (
                                key,
                                name,
                                split,
                                section,
                                metric,
                                *(fact.get(field) for field in FACT_FIELDS),
                            )
                        )
                    comparison[name]["groups"][split] = {
                        metric: value
                        for metric, value in group.items()
                        if metric
                        in (
                            "clips",
                            "game_boundaries",
                            "ledger",
                            "point_detection",
                            "serve_detections",
                            "median_score_after_candidate_ratio",
                            "score_after_candidate_ratio_points",
                        )
                    }
                for row in result["rows"]:
                    points.writerow(
                        (
                            key,
                            name,
                            *(
                                json.dumps(value, sort_keys=True, separators=(",", ":"))
                                if isinstance(value := row.get(field), (dict, list))
                                else value
                                for field in CLIP_FIELDS
                            ),
                        )
                    )
            summary["conditions"][key] = {
                "raw_sha256": digest,
                **{
                    field: report[field]
                    for field in (
                        "source_head",
                        "plan_commit",
                        "input_sha256",
                        "reference_audit",
                        "condition",
                        "execution",
                        "graph",
                        "adoption",
                    )
                },
                "weighted": {
                    field: value
                    for field, value in report["weighted"][0].items()
                    if field != "rows"
                },
                "methods": comparison,
            }
    (output / "metrics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    parser.add_argument("final", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--selection",
        type=Path,
        default=Path(__file__).with_name("selection-after-review.json"),
    )
    args = parser.parse_args()
    summarize(args.development, args.final, args.output, args.selection)


if __name__ == "__main__":
    main()
