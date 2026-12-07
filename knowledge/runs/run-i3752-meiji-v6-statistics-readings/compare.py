"""Compare fixed V6 snapshots and report measured effects of practical policy changes."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

MODES = ("reviewed_sequence", "annotated_sequence", "auto")


def read(path):
    return json.loads(path.read_bytes())


def key(row):
    filters = {
        key: value
        for key, value in row["filters"].items()
        if key
        not in (
            "generation",
            "confirmation_evidence",
            "fact_policy_sha256",
            "fact_policy",
        )
    }
    return (
        row["metric_id"],
        row["subject_type"],
        row["subject_id"],
        json.dumps(filters, sort_keys=True),
    )


def evidence(row):
    return row["filters"]["confirmation_evidence"]["practical_estimate"]


def classification(before, after):
    if before == after:
        return "same"
    if after is None:
        return "value_to_missing"
    if before is None:
        return "missing_to_value"
    return "changed_value"


def categories(cells):
    def practical_kind(row):
        item = evidence(row)
        if item["value"] is None:
            return "bounds" if item.get("lower_bound") is not None else "unavailable"
        if (
            item["estimated_count"]
            or item["unknown_count"]
            or row["estimate_kind"] != "exact"
            or item["value"] != row["value"]
        ):
            return "reference"
        return "exact"

    return {
        "strict": dict(Counter(row["estimate_kind"] for row in cells)),
        "practical": dict(Counter(practical_kind(row) for row in cells)),
    }


def compare(old, new, out):
    out.mkdir(parents=True, exist_ok=True)
    overall = {}
    with (out / "practical-cell-diff.csv").open("w", newline="") as csv_stream:
        csv_rows = csv.writer(csv_stream)
        csv_rows.writerow(
            (
                "mode",
                "metric",
                "subject_type",
                "subject",
                "filters",
                "change",
                "before_value",
                "after_value",
                "before_denominator",
                "after_denominator",
                "fact_groups",
                "interventions",
            )
        )
        for mode in MODES:
            before = read(old / f"{mode}-statistics.json")
            after = read(new / f"{mode}-statistics.json")
            measured = read(new / f"{mode}-interventions.json")
            cells = []
            rate_intervals = []
            changes = Counter()
            groups = Counter()
            missing_classifications = Counter()
            for index, (a, b) in enumerate(zip(before, after, strict=True)):
                assert key(a) == key(b)
                av, bv = evidence(a), evidence(b)
                change = classification(av["value"], bv["value"])
                changes[change] += 1
                interventions = measured.pop(str(index), [])
                reasons = {
                    tuple(group) for trial in interventions for group in trial["groups"]
                }
                if change != "same" and not reasons:
                    missing_classifications[change] += 1
                for reason in reasons:
                    groups[(change, reason)] += 1
                if bv.get("lower_bound") is not None:
                    rate_intervals.append(
                        {
                            "cell": key(b),
                            "value": bv["value"],
                            "lower": bv["lower_bound"],
                            "upper": bv["upper_bound"],
                            "unresolved_points": bv["unresolved_point_count"],
                        }
                    )
                cell = {
                    "cell": key(a),
                    "change": change,
                    "before_value": av["value"],
                    "after_value": bv["value"],
                    "before_denominator": av["denominator"],
                    "after_denominator": bv["denominator"],
                    "before_sources": av["by_source"],
                    "after_sources": bv["by_source"],
                    "fact_groups": sorted(reasons, key=repr),
                    "has_reject": any(group[-1] == "reject" for group in reasons),
                    "interventions": interventions,
                }
                cells.append(cell)
                csv_rows.writerow(
                    (
                        mode,
                        *cell["cell"],
                        change,
                        av["value"],
                        bv["value"],
                        av["denominator"],
                        bv["denominator"],
                        json.dumps(
                            cell["fact_groups"],
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                        json.dumps(
                            interventions, ensure_ascii=False, separators=(",", ":")
                        ),
                    )
                )
            assert not measured, mode
            (out / f"{mode}-practical-cells.json").write_text(
                json.dumps(cells, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            overall[mode] = {
                "before": categories(before),
                "after": categories(after),
                "changes": dict(changes),
                "changes_without_measured_policy_cause": dict(missing_classifications),
                "causes": [
                    {"change": change, "group": group, "cells": count}
                    for (change, group), count in sorted(
                        groups.items(), key=lambda item: repr(item[0])
                    )
                ],
                "value_to_missing_from_reject": sum(
                    cell["change"] == "value_to_missing" and cell["has_reject"]
                    for cell in cells
                ),
                "value_to_missing_cells": [
                    cell for cell in cells if cell["change"] == "value_to_missing"
                ],
                "point_rate_intervals": rate_intervals,
            }
    (out / "practical-summary.json").write_text(
        json.dumps(overall, ensure_ascii=False, indent=2) + "\n"
    )
    files = sorted(out.glob("*.json")) + [out / "practical-cell-diff.csv"]
    (out / "sha256sums.txt").write_text(
        "".join(
            f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in files
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("old", "new", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    compare(args.old, args.new, args.output)
