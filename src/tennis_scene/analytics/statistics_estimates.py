"""Trace the inputs admitted by explicit estimation rules and compare cell coverage."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

from src.tennis_scene.analytics.statistics_attribution import Row


@dataclass(frozen=True)
class EstimatedInput:
    """One substituted field on a persisted input, independent of its metric uses."""

    table: str
    row_id: int
    field: str
    reason: str
    rule: str
    value: Any

    def __post_init__(self) -> None:
        if not all((self.table, self.field, self.reason, self.rule)) or self.value is None:
            raise ValueError("An estimated input requires a field, hold reason, rule and value")


def estimate_records(estimates: Iterable[EstimatedInput]) -> list[Row]:
    """A repeated use of the same input counts once, including across samples."""
    unique: dict[tuple[str, int, str], EstimatedInput] = {}
    for item in estimates:
        key = (item.table, item.row_id, item.field)
        if unique.setdefault(key, item) != item:
            raise ValueError(f"Conflicting estimates for {key}")
    return [asdict(unique[key]) for key in sorted(unique)]


def contact_estimates(event: Row) -> tuple[EstimatedInput, ...]:
    assignment = event.get("assignment_estimate")
    inputs = (assignment,) if assignment is not None else ()
    status = event.get("estimated_from_status")
    if status is None:
        return inputs
    return (*inputs, EstimatedInput("ball_events", event["id"], "contact", "contact_not_certain",
                           "count_annotated_shot", {"kind": "shot", "status": status}),)


def inactive_support(clip: Row, start: int, end: int) -> tuple[EstimatedInput, ...]:
    """Trace only gaps or omitted events in the inclusive span used by this decision."""
    if not clip.get("outside_play"):
        return ()
    inputs: list[EstimatedInput] = []
    gaps = clip["metadata_json"].get("unlabelable_intervals")
    for item in clip["outside_play"]:
        lo, stop = item.value
        left, right = max(lo, start), min(stop - 1, end)
        if left <= right and (
            any(left <= frame <= right for frame in clip["omitted_contact_frames"])
            or (isinstance(gaps, list) and any(gap["start"] <= right and left <= gap["end"] for gap in gaps))
        ):
            inputs.append(item)
    return tuple(inputs)


def compare_holds(strict: Row, best: Row) -> Row:
    """Count cells, including each reason at most once per cell."""
    for key in ("mode", "manifest_sha256", "clip_count", "identity_manifest_sha256", "outcome_gt_policy",
                "projects_json_sha256", "manual_supplement_sha256"):
        if strict.get(key) != best.get(key):
            raise ValueError(f"Statistics reports disagree on {key}")
    if not strict.get("manifest_sha256") or not strict.get("mode") or not strict.get("clip_count"):
        raise ValueError("Expected two statistics reports with match, mode and clip count")
    if strict.get("input_policy", {}) != {
        key: value for key, value in best.get("input_policy", {}).items() if key != "best_estimate"
    }:
        raise ValueError("Statistics reports disagree on the input policy")
    totals: dict[str, int] = {}
    held: dict[str, int] = {}
    statuses: dict[str, Counter[str]] = {}
    reasons: dict[str, Counter[str]] = {}
    for mode, report in (("strict", strict), ("best_estimate", best)):
        if report.get("estimation_mode", "strict") != mode or report.get("fact_policy_sha256") is not None:
            raise ValueError(f"Expected a {mode} statistics report")
        cells = report["metric_snapshots"]
        totals[mode] = len(cells)
        held[mode] = sum(bool(cell["unknown_by_reason"]) for cell in cells)
        statuses[mode] = Counter(cell["status"] for cell in cells)
        reasons[mode] = Counter(reason for cell in cells for reason in cell["unknown_by_reason"])
    return {
        "mode": strict["mode"],
        "clip_count": strict["clip_count"],
        "cell_count": totals,
        "held_cell_count": held,
        "by_status": {
            status: {mode: counts[status] for mode, counts in statuses.items()}
            for status in ("complete", "partial", "unavailable")
        },
        "by_reason": {
            reason: {mode: counts[reason] for mode, counts in reasons.items()}
            for reason in sorted(reasons["strict"].keys() | reasons["best_estimate"].keys())
        },
    }
