"""Compare corrected GT scopes with the same cells in the pinned v2 database."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from summarize import cell_key, estimate_counts

MISSING_LANDING = "geometry_landing_outcome_dependent_missing"
FIRST_SERVE_CONFLICT = "geometry_first_serve_conflicts_with_confirmed_second"
COMPARED_FIELDS = (
    "estimate_kind", "value", "lower_bound", "upper_bound", "status",
    "numerator", "denominator", "candidate_count", "resolved_count", "unknown_count",
    "excluded_by_reason", "source_ids",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def payload(row):
    return (
        *(row[key] for key in COMPARED_FIELDS),
        row["filters"]["confirmation_evidence"],
    )


def prior_scope(row):
    policy = row["filters"]["input_policy"]
    if policy.get("geometry_line_call_reference"):
        return "geometry"
    return "high" if policy["outcome_gt"]["min_confidence"] == "high" else "maximum"


def summarize(out):
    reports = {name: read(out / path) for name, path in (
        ("high", "high.json"), ("maximum", "max.json"), ("geometry", "v3.json"),
    )}
    previous = defaultdict(dict)
    for row in read(out / "v2-prior-snapshots.json"):
        scope = previous[prior_scope(row)]
        key = cell_key(row)
        if key in scope:
            raise ValueError("Duplicate cell key in the pinned v2 database")
        scope[key] = row

    by_metric = defaultdict(lambda: defaultdict(list))
    geometry = reports["geometry"]
    differences = {}
    affected = defaultdict(Counter)
    changed_by_metric = defaultdict(Counter)
    estimates_changed_by_metric = defaultdict(Counter)
    held_geometry_ids = {
        row_id for entry in geometry["geometry_line_call_comparison"]["serve_sequence_conflicts"]
        for row_id in entry["shot_geometry_ids"]
    }
    for name, report in reports.items():
        cells = {cell_key(row): row for row in report["metric_snapshots"]}
        if cells.keys() != previous[name].keys() or len(cells) != len(report["metric_snapshots"]):
            raise ValueError(f"Cell keys disagree in {name}")
        kinds = Counter()
        for key, row in cells.items():
            before = previous[name][key]
            metric = row["metric_id"]
            by_metric[metric][name].append(row)
            if payload(row) != payload(before):
                changed_by_metric[name][metric] += 1
            if before["estimate_kind"] != row["estimate_kind"]:
                kinds[f'{before["estimate_kind"]}_to_{row["estimate_kind"]}'] += 1
                estimates_changed_by_metric[name][metric] += 1
            if row["excluded_by_reason"].get(MISSING_LANDING):
                affected["M0"][name] += 1
            if (row["unknown_by_reason"].get(FIRST_SERVE_CONFLICT) or
                held_geometry_ids.intersection(
                    before["source_ids"].get("denominator_support_shot_geometry_ids", ())
                )):
                affected["M1"][name] += 1
            if row["filters"]["confirmation_evidence"].get("legal_serve_gt_label_ids"):
                affected["M2"][name] += 1
        differences[name] = dict(sorted(kinds.items()))

    return {
        "generation": {name: report["generation"] for name, report in reports.items()},
        "clip_count": geometry["clip_count"],
        "all_cells": {
            name: estimate_counts(report["metric_snapshots"]) for name, report in reports.items()
        },
        "by_metric": {
            metric: {name: estimate_counts(rows[name]) for name in reports}
            for metric, rows in sorted(by_metric.items())
        },
        "v2_to_v3_changes_by_scope": dict(changed_by_metric),
        "v2_to_v3_kind_changes_by_metric": dict(estimates_changed_by_metric),
        "v2_to_v3_kind_transitions": differences,
        "cells_affected_by_review": {key: dict(affected[key]) for key in ("M0", "M1", "M2")},
        "geometry_line_call_comparison": geometry["geometry_line_call_comparison"],
    }


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, ensure_ascii=False, sort_keys=True))
