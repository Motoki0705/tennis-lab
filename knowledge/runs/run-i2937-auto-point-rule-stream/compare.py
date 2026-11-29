"""Compare statistics cell states of C2 Auto, C3 Auto and GT (#2937)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_DROP = ("generation", "mode", "input_policy", "confirmation_evidence")


def _cells(path: Path) -> dict[tuple[str, ...], dict[str, Any]]:
    doc = json.loads(path.read_text())
    cells = {}
    for cell in doc["metric_snapshots"]:
        filters = {k: v for k, v in cell["filters"].items() if k not in _DROP}
        key = (
            cell["metric_id"],
            cell["subject_type"],
            cell["subject_id"],
            json.dumps(filters, sort_keys=True),
        )
        cells[key] = cell
    return cells


def _routes(cell: dict[str, Any]) -> list[str]:
    evidence = cell["filters"].get("confirmation_evidence") or {}
    return sorted(
        route
        for route, row in evidence.get("by_route", {}).items()
        if row.get("adopted")
    )


def _status_counts(cells: dict[tuple[str, ...], dict[str, Any]]) -> dict[str, Any]:
    return {
        "cells": len(cells),
        "status": dict(Counter(cell["status"] for cell in cells.values())),
        "estimate_kind": dict(Counter(cell["estimate_kind"] for cell in cells.values())),
    }


def _by_metric(cells: dict[tuple[str, ...], dict[str, Any]], subject: str) -> dict[str, dict[str, int]]:
    table: dict[str, Counter[str]] = {}
    for key, cell in cells.items():
        if key[1] == subject:
            table.setdefault(key[0], Counter())[cell["status"]] += 1
    return {metric: dict(counts) for metric, counts in sorted(table.items())}


def main(c2_auto: str, c3_auto_c2side: str, c3_auto: str, gt: str) -> None:
    sets = {
        "c2_auto": _cells(Path(c2_auto)),
        "c3_auto_c2_side": _cells(Path(c3_auto_c2side)),
        "c3_auto": _cells(Path(c3_auto)),
        "gt": _cells(Path(gt)),
    }
    report: dict[str, Any] = {
        "counts": {name: _status_counts(cells) for name, cells in sets.items()},
        "team_status_by_metric": {
            name: _by_metric(cells, "team") for name, cells in sets.items()
        },
    }
    # Same match settings and inputs: the change is the C3 code alone.
    before, after = sets["c2_auto"], sets["c3_auto_c2_side"]
    shared = before.keys() & after.keys()
    report["c2_to_c3_status_transitions"] = dict(
        Counter(f"{before[k]['status']}->{after[k]['status']}" for k in shared)
    )
    report["c2_to_c3_cells_only_in"] = {
        "c2": len(before.keys() - after.keys()),
        "c3": len(after.keys() - before.keys()),
    }
    # Team cells share subject IDs (A/B) with GT once the A side matches.
    auto, truth = sets["c3_auto"], sets["gt"]
    rows = []
    for key in sorted(auto.keys() & truth.keys()):
        if key[1] != "team":
            continue
        a, g = auto[key], truth[key]
        rows.append(
            {
                "metric_id": key[0],
                "subject_id": key[2],
                "filters": json.loads(key[3]),
                "auto_status": a["status"],
                "gt_status": g["status"],
                "auto_value": a["value"],
                "gt_value": g["value"],
                "auto_numerator": a["numerator"],
                "auto_denominator": a["denominator"],
                "gt_numerator": g["numerator"],
                "gt_denominator": g["denominator"],
                "auto_routes": _routes(a),
                "auto_unknown_by_reason": a["unknown_by_reason"],
            }
        )
    report["team_cells_auto_vs_gt"] = {
        "shared": len(rows),
        "auto_only": sum(1 for k in auto.keys() - truth.keys() if k[1] == "team"),
        "gt_only": sum(1 for k in truth.keys() - auto.keys() if k[1] == "team"),
        "status_pairs": dict(
            Counter(f"{row['auto_status']}|{row['gt_status']}" for row in rows)
        ),
        "auto_reported_value_equal_gt": sum(
            row["auto_value"] is not None and row["auto_value"] == row["gt_value"]
            for row in rows
        ),
        "auto_reported_value_differs": sum(
            row["auto_value"] is not None
            and row["gt_value"] is not None
            and row["auto_value"] != row["gt_value"]
            for row in rows
        ),
        "routes_of_reported_auto_cells": dict(
            Counter(
                "+".join(row["auto_routes"]) or "none"
                for row in rows
                if row["auto_value"] is not None
            )
        ),
        "rows": [row for row in rows if row["auto_value"] is not None],
    }
    json.dump(report, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(*sys.argv[1:5])
