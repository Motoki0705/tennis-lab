"""Compare the three GT scopes by their shared physical statistic cells."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from summarize import cell_key, estimate_counts


def summarize(high, v1, v2):
    reports = {"high": high, "v1": v1, "v2": v2}
    scopes = {
        name: {cell_key(row): row for row in report["metric_snapshots"]}
        for name, report in reports.items()
    }
    for name, report in reports.items():
        index = scopes[name]
        if len(index) != len(report["metric_snapshots"]) or index.keys() != scopes["high"].keys():
            raise ValueError(f"Cell keys disagree in {name}")

    by_metric = defaultdict(lambda: defaultdict(list))
    for name, rows in scopes.items():
        for row in rows.values():
            by_metric[row["metric_id"]][name].append(row)
    transitions = defaultdict(Counter)
    using_geometry = defaultdict(list)
    unavailable = defaultdict(Counter)
    for key, row in scopes["v2"].items():
        before = scopes["v1"][key]
        metric = row["metric_id"]
        kind = row["estimate_kind"]
        if before["estimate_kind"] != kind:
            transitions[metric][f'{before["estimate_kind"]}_to_{kind}'] += 1
        if row["filters"]["confirmation_evidence"].get("geometry_line_calls"):
            using_geometry[metric].append(row)
        if kind == "unavailable":
            unavailable[metric].update(row["unknown_by_reason"].keys() or ("no_eligible_units",))
    return {
        "generation": {name: report["generation"] for name, report in reports.items()},
        "clip_count": v2["clip_count"],
        "clips_by_split": v2["clips_by_split"],
        "all_cells": {
            name: estimate_counts(rows.values()) for name, rows in scopes.items()
        },
        "by_metric": {
            metric: {name: estimate_counts(rows[name]) for name in reports}
            for metric, rows in sorted(by_metric.items())
        },
        "v1_to_v2_estimate_kind": dict(sorted(transitions.items())),
        "v2_cells_using_geometry": {
            metric: estimate_counts(rows) for metric, rows in sorted(using_geometry.items())
        },
        "v2_unavailable_cells_by_reason": dict(sorted(unavailable.items())),
        "geometry_line_call_comparison": v2["geometry_line_call_comparison"],
    }


if __name__ == "__main__":
    high, v1, v2 = [json.loads(Path(path).read_text(encoding="utf-8")) for path in sys.argv[1:]]
    print(json.dumps(summarize(high, v1, v2), indent=2, ensure_ascii=False, sort_keys=True))
