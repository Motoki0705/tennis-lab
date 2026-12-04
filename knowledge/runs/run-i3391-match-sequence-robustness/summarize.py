"""Compare paired results using the preregistered per-field thresholds."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

PRIMARY = (
    ("winner_side", "correct"),
    ("score_after", "included"),
    ("scored_transition", "included"),
)


def _errors(report: dict[str, Any], split: str) -> set[tuple[str, str, str, int]]:
    return {
        key
        for row in report["rows"]
        if split == "overall" or row["split"] == split
        for key in (
            *((row["clip_id"], "facts", name, -1) for name in row["wrong"]),
            *(
                (row["clip_id"], "serve_attempts", name, index)
                for index, name in row.get("wrong_attempt_rows", ())
            ),
        )
    }


def decide(
    case: dict[str, Any], clean: dict[str, Any], split: str, retained_percent: int
) -> dict[str, Any]:
    baseline = case["baseline"]["groups"][split]
    joint = case["connected_dp"]["groups"][split]
    original = clean["connected_dp"]["groups"][split]
    safety_failures = []
    for section in ("facts", "serve_attempts"):
        for name, current in joint[section].items():
            prior = baseline[section][name]
            wrong, old_wrong = current["wrong"], prior["wrong"]
            if (
                wrong > old_wrong
                or wrong * prior["decided"] > old_wrong * current["decided"]
            ):
                safety_failures.append(f"{section}.{name}")
    new_wrong = sorted(
        _errors(case["connected_dp"], split) - _errors(clean["connected_dp"], split)
    )
    comparisons = {
        name: {
            "c15": baseline["facts"][name][metric],
            "dp": joint["facts"][name][metric],
            "unperturbed_dp": original["facts"][name][metric],
            "required": (original["facts"][name][metric] * retained_percent + 99)
            // 100,
        }
        for name, metric in PRIMARY
    }
    passed = (
        not safety_failures
        and not new_wrong
        and all(
            entry["dp"] >= max(entry["required"], entry["c15"])
            for entry in comparisons.values()
        )
    )
    return {
        "passes": passed,
        "superior": passed
        and any(entry["dp"] > entry["c15"] for entry in comparisons.values()),
        "safety_failures": safety_failures,
        "new_wrong": new_wrong,
        "primary": comparisons,
    }


def score_gaps(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Follow the original chronology even when scoring a subset of its clips."""
    timeline = tuple(rows)
    gaps = []
    current = []
    for row in timeline:
        if row["observed_edges"]:
            if current:
                gaps.append(_gap(current, row["clip_id"], timeline[-1]["clip_id"]))
                current = []
        else:
            current.append(row)
    if current:
        gaps.append(_gap(current, None, timeline[-1]["clip_id"]))
    return gaps


def _gap(
    rows: list[dict[str, Any]], resumed_at: str | None, last_clip: str
) -> dict[str, Any]:
    first = rows[0]
    return {
        "clip_id": first["clip_id"],
        "split": first["split"],
        "length": len(rows),
        "reasons": first["reasons"],
        "eligible": first["clip_id"] != last_clip,
        "resumed_at": resumed_at,
    }
