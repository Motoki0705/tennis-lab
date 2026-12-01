"""Compare the pinned C2 Auto report and the two boundary modes' Auto reports."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_DROP_FILTERS = {"generation", "mode", "input_policy", "confirmation_evidence"}
_VALUES = ("status", "estimate_kind", "numerator", "denominator", "value", "lower_bound", "upper_bound")
CellKey = tuple[str, str, str, str]


def _cells(report: dict[str, Any]) -> dict[CellKey, dict[str, Any]]:
    counts: Counter[tuple[str, ...]] = Counter()
    point_keys = {}
    for point in report.get("coverage", ()):
        if point["point_id"] is not None:
            clips = tuple(point["clip_ids"])
            point_keys[str(point["point_id"])] = json.dumps((clips, counts[clips]))
            counts[clips] += 1
    cells = {}
    for row in report["metric_snapshots"]:
        subject_type, subject = row["subject_type"], row["subject_id"]
        if subject_type == "point":
            subject = point_keys[subject]
        filters = {key: value for key, value in row["filters"].items() if key not in _DROP_FILTERS}
        key = row["metric_id"], subject_type, subject, json.dumps(filters, sort_keys=True)
        if key in cells:
            raise ValueError(f"Duplicate cell {key}")
        cells[key] = row
    return cells


def _counts(cells: dict[CellKey, dict[str, Any]]) -> dict[str, Any]:
    return {
        "cells": len(cells),
        "status": dict(Counter(row["status"] for row in cells.values())),
        "estimate_kind": dict(Counter(row["estimate_kind"] for row in cells.values())),
        "played_count": {
            name: row["value"]
            for (metric, subject, name, _), row in cells.items()
            if (metric, subject) == ("point.played_count", "team")
        },
    }


def _changes(
    before: dict[CellKey, dict[str, Any]], after: dict[CellKey, dict[str, Any]],
) -> dict[str, Any]:
    shared = before.keys() & after.keys()
    return {
        "shared": len(shared),
        "only_before": len(before.keys() - after.keys()),
        "only_after": len(after.keys() - before.keys()),
        "status_transitions": dict(
            Counter(f"{before[key]['status']}->{after[key]['status']}" for key in shared)
        ),
        "estimate_transitions": dict(
            Counter(f"{before[key]['estimate_kind']}->{after[key]['estimate_kind']}" for key in shared)
        ),
        "changed_shared_by_metric": dict(Counter(
            key[0] for key in shared
            if any(before[key][field] != after[key][field] for field in _VALUES)
        )),
    }


def main(c2_auto: str, c3_oracle: str, c3_observed: str) -> None:
    docs = {
        name: json.loads(Path(path).read_text())
        for name, path in (("c2_auto", c2_auto), ("c3_oracle", c3_oracle), ("c3_observed", c3_observed))
    }
    baseline = docs["c2_auto"]
    for doc in docs.values():
        if doc["mode"] != "auto" or any(
            doc[key] != baseline[key] for key in ("manifest_sha256", "clips_by_split")
        ):
            raise ValueError("Cell comparison requires matching Auto manifests and splits")
    if baseline["statistics_version"] != "analytics_statistics.v7":
        raise ValueError("Expected the C1-integrated C2 baseline (statistics v7)")

    cells = {name: _cells(doc) for name, doc in docs.items()}
    before, oracle, observed = (cells[name] for name in ("c2_auto", "c3_oracle", "c3_observed"))
    json.dump(
        {
            "statistics_versions": {name: doc["statistics_version"] for name, doc in docs.items()},
            "counts": {name: _counts(rows) for name, rows in cells.items()},
            "c2_to_oracle": _changes(before, oracle),
            "c2_to_observed": _changes(before, observed),
            "oracle_to_observed": _changes(oracle, observed),
        },
        sys.stdout, indent=2, sort_keys=True,
    )
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
