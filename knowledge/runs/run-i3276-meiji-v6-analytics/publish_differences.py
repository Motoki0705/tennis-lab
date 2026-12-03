"""Tabulate C5 cross-release cells and C8 demo generations."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

MODES = ("gt", "hybrid", "auto")
FIELDS = (
    "value",
    "lower_bound",
    "upper_bound",
    "numerator",
    "denominator",
    "candidate_count",
    "unknown_count",
    "status",
    "estimate_kind",
)
REASONS = ("unknown_by_reason", "excluded_by_reason")
KINDS = ("exact", "reference", "bounds", "unavailable")
CellKey = tuple[str, str, str, str, str]


def compact(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def write_csv(path: Path, header: Iterable[str], rows: Iterable[Iterable[Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def load(path: Path) -> Any:
    return json.loads(path.read_bytes())


def cells(oracle: dict[str, Any], mode: str) -> dict[CellKey, dict[str, Any]]:
    indexed: dict[CellKey, dict[str, Any]] = {}
    groups = {**oracle["metrics"], **oracle["diagnostic_metrics"]}
    rows = [(metric, row) for metric, group in groups.items() for row in group["cells"]]
    rows.extend((row["metric_id"], row) for row in oracle["non_common_cells"])
    for metric, row in rows:
        if mode not in row["cells"]:
            continue
        key = (
            metric,
            row["subject_type"],
            row["subject_id"],
            compact(row["filters"]),
            row["bin_version"] or "",
        )
        if key in indexed:
            raise ValueError(f"Duplicate C5 cell in {mode}: {key}")
        indexed[key] = row["cells"][mode]
    if len(indexed) != oracle["cell_counts"][mode]["total"]:
        raise ValueError(f"C5 cell count mismatch in {mode}")
    return indexed


def availability(
    rows: list[dict[str, Any]],
) -> tuple[int, int, int, int, int, int, int, float | None]:
    kinds = Counter(row["estimate_kind"] for row in rows)
    available = sum(row["status"] != "unavailable" for row in rows)
    return (
        len(rows),
        *(kinds[kind] for kind in KINDS),
        sum(row["denominator"] for row in rows),
        available,
        available / len(rows) if rows else None,
    )


def delta(left: int | float | None, right: int | float | None) -> int | float | None:
    return right - left if left is not None and right is not None else None


def publish_c5(before: dict[str, Any], after: dict[str, Any], out: Path) -> None:
    if before["statistics_version"] != after["statistics_version"]:
        raise ValueError("The V5 and V6 statistics versions must match")
    old, new = before["oracle"], after["oracle"]
    if old["inputs"] != new["inputs"]:
        raise ValueError("The V5 and V6 C5 input policies must match")
    identity = ("metric", "subject_type", "subject_id", "filters", "bin_version")
    summaries = []
    reasons: dict[tuple[str, ...], int] = {}
    for mode in MODES:
        a, b = cells(old, mode), cells(new, mode)
        all_keys = sorted(a.keys() | b.keys())
        rows = []
        changes: Counter[str] = Counter()
        value_changes: Counter[str] = Counter()
        for key in all_keys:
            values = []
            signatures = []
            for index in (a, b):
                entry = index.get(key)
                if entry is None:
                    values.extend([None] * (len(FIELDS) + 1))
                    signatures.append(None)
                    continue
                reason = tuple(compact(entry[field]) for field in REASONS)
                reason_id = reasons.setdefault(reason, len(reasons) + 1)
                signature = tuple(entry[field] for field in FIELDS) + (reason_id,)
                values.extend(signature)
                signatures.append(signature)
            changes[key[0]] += signatures[0] != signatures[1]
            left_fields, right_fields = (
                signature[:-1] if signature is not None else None
                for signature in signatures
            )
            value_changes[key[0]] += left_fields != right_fields
            left, right = a.get(key, {}), b.get(key, {})
            rows.append(
                (
                    *key,
                    *values,
                    delta(left.get("value"), right.get("value")),
                    delta(left.get("denominator"), right.get("denominator")),
                )
            )

        columns = [
            *identity,
            *(
                f"{version}.{field}"
                for version in ("v5", "v6")
                for field in (*FIELDS, "reason_id")
            ),
            "delta.value",
            "delta.denominator",
        ]
        for first in range(0, len(rows), 450):
            write_csv(
                out / f"v5-v6-{mode}-{first // 450 + 1:02}.csv",
                columns,
                rows[first : first + 450],
            )
        for metric in sorted({*old["metrics"], *old["diagnostic_metrics"]}):
            a_rows = [value for key, value in a.items() if key[0] == metric]
            b_rows = [value for key, value in b.items() if key[0] == metric]
            a_stats, b_stats = availability(a_rows), availability(b_rows)
            summaries.append(
                (
                    mode,
                    metric,
                    *a_stats,
                    *b_stats,
                    delta(a_stats[-1], b_stats[-1]),
                    value_changes[metric],
                    changes[metric],
                )
            )
    fields = (
        "cells",
        *KINDS,
        "denominator_sum",
        "denominator_available_cells",
        "denominator_available_rate",
    )
    write_csv(
        out / "v5-v6-by-metric.csv",
        [
            "mode",
            "metric",
            *(f"{version}.{field}" for version in ("v5", "v6") for field in fields),
            "delta.denominator_available_rate",
            "changed_cells_excluding_reasons",
            "changed_cells",
        ],
        summaries,
    )
    rows = [(key, *reason) for reason, key in reasons.items()]
    for first in range(0, len(rows), 600):
        write_csv(
            out / f"cell-reasons-{first // 600 + 1:02}.csv",
            ("reason_id", *REASONS),
            rows[first : first + 600],
        )


def publish_c8(demo: Path, out: Path) -> None:
    rows = []
    for policy in ("high", "max", "geometry-max"):
        report = load(demo / f"{policy}.json")
        snapshots = report["metric_snapshots"]
        metrics = sorted({row["metric_id"] for row in snapshots})
        if len(metrics) != 32:
            raise ValueError(f"Expected 32 C8 metrics in {policy}, got {len(metrics)}")
        for metric in metrics:
            selected = [row for row in snapshots if row["metric_id"] == metric]
            kinds = Counter(row["estimate_kind"] for row in selected)
            holds: Counter[str] = Counter()
            for row in selected:
                if row["estimate_kind"] == "unavailable":
                    holds.update(row["unknown_by_reason"])
                    holds.update(row["excluded_by_reason"])
            rows.append(
                (
                    policy,
                    report["generation"],
                    metric,
                    *(kinds[name] for name in KINDS),
                    compact(holds),
                )
            )
    write_csv(
        out / "demo-by-metric.csv",
        ("policy", "generation", "metric", *KINDS, "unavailable_reasons"),
        rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v5", "v6", "demo", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    publish_c5(
        load(args.v5 / "comparison.json"), load(args.v6 / "comparison.json"), args.out
    )
    publish_c8(args.demo, args.out)


if __name__ == "__main__":
    main()
