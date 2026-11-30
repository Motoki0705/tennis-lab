"""Write the fixed-input report as compact, readable tables for the run bundle."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

CELL_FIELDS = (
    "value",
    "lower_bound",
    "upper_bound",
    "status",
    "estimate_kind",
    "numerator",
    "denominator",
    "candidate_count",
    "unknown_count",
)


def write_tables(
    output: Path,
    prefix: str,
    sections: dict[str, Any],
    cases: list[str],
) -> None:
    header = [
        "metric",
        "definition_version",
        "unit",
        "subject_type",
        "subject_id",
        "filters",
        "bin_version",
    ]
    header += [f"{case}.{field}" for case in cases for field in CELL_FIELDS]
    rows = []
    for metric, definition in sections.items():
        for cell in definition["cells"]:
            values = [
                metric,
                definition["definition_version"],
                definition["unit"],
                cell["subject_type"],
                cell["subject_id"],
                json.dumps(cell["filters"], ensure_ascii=False, separators=(",", ":")),
                cell["bin_version"],
            ]
            for case in cases:
                selected = cell["cells"][case]
                values.extend(selected.get(field) for field in CELL_FIELDS)
            rows.append(values)
    # Chunk wide CSVs for the run artifact size limit.
    per_file = 400
    for start in range(0, len(rows), per_file):
        path = output / f"{prefix}-{start // per_file + 1:02}.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows[start : start + per_file])


def write_population(
    path: Path, rows: list[dict[str, Any]], *, transitions: bool = False
) -> None:
    columns = [
        "metric_id",
        "subject_type",
        "subject_id",
        "filters",
        "bin_version",
        "present_in",
        "absent_by_scope",
    ]
    if transitions:
        columns[:0] = ["case", "change"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow(
                [
                    json.dumps(row[name], ensure_ascii=False, separators=(",", ":"))
                    if isinstance(row[name], (dict, list))
                    else row[name]
                    for name in columns
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_bytes())
    oracle = report["oracle"]
    args.output.mkdir(parents=True, exist_ok=True)
    write_tables(args.output, "modes", oracle.pop("metrics"), ["gt", "hybrid", "auto"])
    write_tables(
        args.output,
        "geometry",
        oracle.pop("diagnostic_metrics"),
        ["gt", "hybrid", "auto"],
    )
    extra = oracle.pop("non_common_cells")
    write_population(args.output / "modes-non-common.csv", extra)
    oracle["non_common_cell_counts"] = dict(
        sorted(Counter("+".join(row["present_in"]) for row in extra).items())
    )
    substitutions = oracle["substitutions"]
    metrics = {
        **substitutions.pop("metrics"),
        **substitutions.pop("diagnostic_metrics"),
    }
    write_population(
        args.output / "substitutions-non-common.csv",
        substitutions.pop("non_common_cells"),
    )
    transitions = []
    for direction, steps in substitutions["paths"].items():
        write_tables(args.output, direction, metrics, [step["case"] for step in steps])
        for step in steps:
            transitions.extend(
                {"case": step["case"], **row}
                for row in step.pop("population_changes_from_previous")
            )
    write_population(
        args.output / "substitution-population-changes.csv",
        transitions,
        transitions=True,
    )
    (args.output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
