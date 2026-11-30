"""Write the fixed-input report as compact, readable tables for the run bundle."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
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
CellKey = tuple[str, str, str, str, str | None]
RouteEvidence = tuple[str, str, str, str]


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_csv(path: Path, columns: list[str], rows: Iterable[Iterable[Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def write_chunks(
    output: Path, prefix: str, header: list[str], rows: list[list[Any]], per_file: int
) -> None:
    for start in range(0, len(rows), per_file):
        path = output / f"{prefix}-{start // per_file + 1:02}.csv"
        write_csv(path, header, rows[start : start + per_file])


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
                compact(cell["filters"]),
                cell["bin_version"],
            ]
            for case in cases:
                selected = cell["cells"][case]
                values.extend(selected.get(field) for field in CELL_FIELDS)
            rows.append(values)
    # Chunk wide CSVs for the run artifact size limit.
    write_chunks(output, prefix, header, rows, 400)


def outcome_gt_evidence(
    cells: Iterable[tuple[str, dict[str, Any]]], *, prefix: str = ""
) -> Iterable[tuple[CellKey, str, RouteEvidence]]:
    for metric, cell in cells:
        identity = (
            metric, cell["subject_type"], cell["subject_id"], compact(cell["filters"]),
            cell["bin_version"],
        )
        for case, value in cell["cells"].items():
            evidence = value["confirmation_evidence"]
            for name, route in evidence["by_route"].items():
                if "outcome_gt_sources" not in route:
                    continue
                yield identity, f"{prefix}{case}", (
                    evidence["unit"],
                    name,
                    compact(route["outcome_gt_sources"]),
                    compact(route["draft_unit_ids"]),
                )


def write_outcome_gt_evidence(
    output: Path, entries: Iterable[tuple[CellKey, str, RouteEvidence]]
) -> None:
    cases: dict[str, int] = {}
    routes: dict[RouteEvidence, int] = {}
    by_cell: dict[CellKey, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    for cell, case, evidence in entries:
        case_id = cases.setdefault(case, len(cases) + 1)
        route_id = routes.setdefault(evidence, len(routes) + 1)
        by_cell[cell][route_id].add(case_id)
    write_csv(
        output / "outcome-gt-cells.csv",
        ["metric", "subject_type", "subject_id", "filters", "bin_version", "cases_by_route_id"],
        (
            (*cell, compact({route: sorted(ids) for route, ids in assigned.items()}))
            for cell, assigned in by_cell.items()
        ),
    )
    write_csv(
        output / "outcome-gt-routes.csv",
        ["id", "unit", "route", "outcome_gt_sources", "draft_unit_ids"],
        ((route_id, *evidence) for evidence, route_id in routes.items()),
    )
    write_csv(
        output / "outcome-gt-cases.csv",
        ["id", "case"],
        ((case_id, case) for case, case_id in cases.items()),
    )


def compared_cells(sections: dict[str, Any]) -> Iterable[tuple[str, dict[str, Any]]]:
    for metric, section in sections.items():
        for cell in section["cells"]:
            yield metric, cell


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
                    compact(row[name])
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
    modes = oracle.pop("metrics")
    geometry = oracle.pop("diagnostic_metrics")
    mode_cases = ["gt", "hybrid", "auto"]
    write_tables(args.output, "modes", modes, mode_cases)
    write_tables(args.output, "geometry", geometry, mode_cases)
    extra = oracle.pop("non_common_cells")
    write_population(args.output / "modes-non-common.csv", extra)
    evidence = list(outcome_gt_evidence(compared_cells({**modes, **geometry})))
    evidence.extend(outcome_gt_evidence((row["metric_id"], row) for row in extra))
    oracle["non_common_cell_counts"] = dict(
        sorted(Counter("+".join(row["present_in"]) for row in extra).items())
    )
    substitutions = oracle["substitutions"]
    metrics = {
        **substitutions.pop("metrics"),
        **substitutions.pop("diagnostic_metrics"),
    }
    extra = substitutions.pop("non_common_cells")
    write_population(args.output / "substitutions-non-common.csv", extra)
    evidence.extend(outcome_gt_evidence(compared_cells(metrics)))
    evidence.extend(outcome_gt_evidence((row["metric_id"], row) for row in extra))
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
    for direction in ("gt_to_auto", "auto_to_gt"):
        hitter = substitutions["hitter"][direction]
        sections = hitter.pop("metrics")
        write_tables(args.output, f"hitter-{direction}", sections, ["before", "after"])
        evidence.extend(outcome_gt_evidence(compared_cells(sections), prefix=f"hitter.{direction}."))
    write_outcome_gt_evidence(args.output, evidence)
    (args.output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
