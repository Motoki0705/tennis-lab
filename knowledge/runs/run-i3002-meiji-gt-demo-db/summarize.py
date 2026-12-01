"""Summarize both generations using their common match and subject IDs."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

KINDS = ("exact", "reference", "bounds", "unavailable")
SCOPE_FIELDS = {"generation", "mode", "input_policy", "confirmation_evidence"}


def references(row):
    return row["filters"]["confirmation_evidence"].get("outcome_gt_labels", [])


def cell_key(row):
    filters = {name: value for name, value in row["filters"].items() if name not in SCOPE_FIELDS}
    return (
        row["metric_id"], row["subject_type"], row["subject_id"], row["bin_version"],
        json.dumps(filters, sort_keys=True),
    )


def estimate_counts(rows):
    counts = Counter(row["estimate_kind"] for row in rows)
    return {kind: counts[kind] for kind in KINDS}


def summarize(high, maximum):
    scopes = {"high": high, "maximum": maximum}
    rows = {key: scope["metric_snapshots"] for key, scope in scopes.items()}
    indexed = {key: {cell_key(row): row for row in values} for key, values in rows.items()}
    for key, index in indexed.items():
        if len(index) != len(rows[key]):
            raise ValueError(f"Duplicate cell keys in {key}")
    if indexed["high"].keys() != indexed["maximum"].keys():
        raise ValueError("The two generations have different cell inventories")

    metrics = defaultdict(lambda: defaultdict(list))
    for key, values in rows.items():
        for row in values:
            metrics[row["metric_id"]][key].append(row)
    unavailable = defaultdict(Counter)
    for row in rows["maximum"]:
        if row["estimate_kind"] == "unavailable":
            # A reason count is a count of cells containing that reason.
            reasons = row["unknown_by_reason"] or {"no_eligible_units": 1}
            unavailable[row["metric_id"]].update(reasons.keys())
    transitions = Counter(
        (before["estimate_kind"], indexed["maximum"][key]["estimate_kind"])
        for key, before in indexed["high"].items()
    )
    lower_gt = [
        row for row in rows["maximum"]
        if any(ref["confidence"] in ("low", "medium") for ref in references(row))
    ]
    result = {
        "clip_count": maximum["clip_count"],
        "clips_by_split": maximum["clips_by_split"],
        "generation": {key: scope["generation"] for key, scope in scopes.items()},
        "input_policy": {key: scope["input_policy"] for key, scope in scopes.items()},
        "all_cells": {key: estimate_counts(values) for key, values in rows.items()},
        "by_metric": {
            metric: {key: estimate_counts(values[key]) for key in scopes}
            for metric, values in sorted(metrics.items())
        },
        "changed_estimate_kind": {
            f"{before}_to_{after}": count
            for (before, after), count in sorted(transitions.items()) if before != after
        },
        "maximum_cells_citing_medium_or_low_gt": estimate_counts(lower_gt),
        "maximum_unavailable_cells_by_reason": {
            metric: dict(sorted(counts.items())) for metric, counts in sorted(unavailable.items())
        },
        "point_results": {
            key: {
                "terminal_cause_resolved": sum(point["terminal_cause"] is not None for point in scope["point_results"]),
                "rally_contacts_resolved": sum(point["rally_contact_ids"] is not None for point in scope["point_results"]),
            }
            for key, scope in scopes.items()
        },
    }
    return result


if __name__ == "__main__":
    high_path, maximum_path = map(Path, sys.argv[1:])
    high = json.loads(high_path.read_text(encoding="utf-8"))
    maximum = json.loads(maximum_path.read_text(encoding="utf-8"))
    print(json.dumps(summarize(high, maximum), indent=2, ensure_ascii=False))
