"""Compare the reviewed reports and count annotated cell states and reasons."""

import argparse
import json
from collections import Counter
from pathlib import Path


def summary(cells: list[dict]) -> dict:
    return {
        "cells": len(cells),
        "with_value": sum(cell["value"] is not None for cell in cells),
        "with_bounds": sum(
            cell["lower_bound"] is not None and cell["upper_bound"] is not None
            for cell in cells
        ),
        "with_zero_or_missing_denominator": sum(
            not cell["denominator"] for cell in cells
        ),
        "uncertainty_cells_by_reason": Counter(
            reason for cell in cells for reason in cell["unknown_by_reason"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed", type=Path)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("annotated", type=Path)
    args = parser.parse_args()
    reviewed = json.loads(args.reviewed.read_bytes())
    legacy = json.loads(args.legacy.read_bytes())
    annotated = json.loads(args.annotated.read_bytes())
    assert reviewed.pop("fact_policy_selection") == "derive"
    left, right = reviewed["metric_snapshots"], legacy["metric_snapshots"]
    matching = sum(first == second for first, second in zip(left, right))
    annotated_by_status = {
        status: summary([
            cell for cell in annotated["metric_snapshots"] if cell["status"] == status
        ])
        for status in sorted(annotated["cell_status_counts"])
    }
    print(json.dumps({
        "reviewed_comparison": {
            "cells_per_report": [len(left), len(right)],
            "matching_cells": matching,
            "differing_or_missing_cells": max(len(left), len(right)) - matching,
            "reports_equal_after_removing_policy_selection": reviewed == legacy,
        },
        "annotated_by_status": annotated_by_status,
        "annotated_policy": annotated["input_policy"],
    }, indent=2, sort_keys=True))
    assert reviewed == legacy
    assert {
        status: row["cells"] for status, row in annotated_by_status.items()
    } == annotated["cell_status_counts"]


if __name__ == "__main__":
    main()
