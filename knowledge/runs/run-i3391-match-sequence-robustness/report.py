"""Export seed-level development or fixed-test results from verified batch files."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Iterator
from fractions import Fraction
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
FACT_SECTIONS = (
    "facts",
    "serve_attempts",
    "terminal_cause_by_provenance",
    "serve_result_by_basis",
)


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


def _verified_cases(
    batch_dir: Path, batch: dict[str, Any]
) -> Iterator[tuple[str, dict[str, Any], dict[str, Any]]]:
    for name, receipt in batch["cases"].items():
        raw = (batch_dir / f"{name}.json").read_bytes()
        if sha256(raw).hexdigest() != receipt["report_sha256"]:
            raise ValueError(f"Case does not match batch receipt: {name}")
        case = json.loads(raw)
        if (
            case["degraded_input_sha256"] != receipt["input_sha256"]
            or case["input_sha256"] != batch["pins"]
        ):
            raise ValueError(f"Case inputs do not match batch receipt: {name}")
        yield name, case, receipt


def export(batch_dir: Path, destination: Path, selected: tuple[str, ...] = ()) -> None:
    batch = json.loads((batch_dir / "batch.json").read_bytes())
    rows = []
    for name, case, receipt in _verified_cases(batch_dir, batch):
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


def _rate(numerator: int, denominator: int) -> str | None:
    return f"{numerator}/{denominator}" if denominator else None


def _fact(fact: dict[str, Any]) -> dict[str, int | str | None]:
    return {
        "eligible": fact["eligible"],
        "decided": fact["decided"],
        "accuracy": _rate(fact["correct"], fact["decided"]),
        "coverage": _rate(fact["decided"], fact["eligible"]),
        "wrong": fact["wrong"],
        "false_confirmation_rate": _rate(fact["wrong"], fact["decided"]),
        "candidate_inclusion_rate": _rate(fact["included"], fact["eligible"]),
        "with_candidates": fact["with_candidates"],
    }


def _all_metrics(report: dict[str, Any], split: str) -> dict[str, Any]:
    group = report["groups"][split]
    facts = {
        f"{section}.{name}": result
        for section in FACT_SECTIONS
        for name, result in group.get(section, {}).items()
    }
    facts["high_confidence_terminal_cause"] = group["high_confidence_terminal_cause"]
    rows = [
        row for row in report["rows"] if split == "overall" or row["split"] == split
    ]
    values = {
        f"{section}.{field}": value
        for section, fact in facts.items()
        for field, value in _fact(fact).items()
    }
    for name in DETECTIONS:
        result = group[name]
        matched, predicted, reference = (
            result[field] for field in ("matched", "predicted", "reference")
        )
        values.update(
            {
                f"{name}.matched": matched,
                f"{name}.predicted": predicted,
                f"{name}.reference": reference,
                f"{name}.false_positive": predicted - matched,
                f"{name}.precision": _rate(matched, predicted),
                f"{name}.recall": _rate(matched, reference),
            }
        )
    return {
        **values,
        **_candidates(rows, "score_after_candidates"),
        **_candidates(rows, "scored_transition_candidates"),
    }


def _write_table(
    destination: Path, rows: list[dict[str, Any]], keys: tuple[str, ...]
) -> None:
    fields = dict.fromkeys(field for row in rows for field in row if field not in keys)
    with destination.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=(*keys, *fields), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def _differences(merged: dict[str, Any], gap: dict[str, Any]) -> dict[str, str | None]:
    return {
        field: str(Fraction(merged[field]) - Fraction(gap[field]))
        if merged.get(field) is not None and gap.get(field) is not None
        else None
        for field in dict.fromkeys((*merged, *gap))
    }


def export_facts(batch_dir: Path, destination: Path) -> None:
    raw = (batch_dir / "batch.json").read_bytes()
    batch = json.loads(raw)
    scope = batch["scope"]
    receipt = Path(__file__).resolve().parent / "receipts" / f"{scope}.json"
    if raw != receipt.read_bytes() or len(batch["cases"]) != 85:
        raise ValueError(f"Expected the published 85-condition receipt for {scope}")
    tables: dict[str, list[dict[str, Any]]] = {}
    merge: dict[tuple[str, str, int, int], dict[str, dict[str, Any]]] = {}
    keys = ("condition", "axis", "level", "seed", "method", "split")
    raw_edits: dict[tuple[int, int], dict[str, list[dict[str, Any]]]] = {}
    for name, case, _ in _verified_cases(batch_dir, batch):
        condition = case["condition"]
        axis, level, seed = (condition[field] for field in ("axis", "level", "seed"))
        paired = axis in {"merged_boundary", "merge_gap_control"}
        if paired:
            raw_edits.setdefault((level, seed), {})[axis] = case["edits"]
        for method in METHODS:
            report = case[method]
            for split in report["groups"]:
                metrics = _all_metrics(report, split)
                tables.setdefault(split, []).append(
                    {
                        "condition": name,
                        **condition,
                        "method": method,
                        "split": split,
                        **metrics,
                    }
                )
                if paired:
                    merge.setdefault((split, method, level, seed), {})[axis] = metrics
    for edits in raw_edits.values():
        if edits["merged_boundary"] != edits["merge_gap_control"]:
            raise ValueError(
                "Boundary merge and padded control must edit the same clip pairs"
            )
    destination.mkdir(parents=True, exist_ok=False)
    for split, rows in tables.items():
        _write_table(destination / f"{split}.csv", rows, keys)
    deltas = [
        {
            "split": split,
            "method": method,
            "level": level,
            "seed": seed,
            **_differences(items["merged_boundary"], items["merge_gap_control"]),
        }
        for (split, method, level, seed), items in sorted(merge.items())
    ]
    _write_table(
        destination / "boundary-merge-vs-gap.csv",
        deltas,
        ("split", "method", "level", "seed"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--facts",
        action="store_true",
        help="Export all saved fact metrics and merge deltas to a directory",
    )
    parser.add_argument(
        "--split",
        choices=("overall", "train", "val", "test"),
        action="append",
        default=[],
    )
    args = parser.parse_args()
    if args.facts:
        if args.split:
            parser.error("--facts exports all saved splits")
        export_facts(args.batch, args.destination)
    else:
        export(args.batch, args.destination, tuple(args.split))
