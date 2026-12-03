"""Compare B conditions, retaining evidence content across PostgreSQL runs."""

from __future__ import annotations

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from typing import Any

SECTIONS = (
    "condition",
    "fixed_inputs",
    "score_gap_before_clip",
    "diagnostic_by_clip",
    "reports",
    "indexes",
    "comparison",
)


def canonical(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def normalize(value: Any) -> Any:
    if isinstance(value, list):
        return [normalize(item) for item in value]
    if not isinstance(value, dict):
        return value
    return {
        key: sorted((normalize(item) for item in field.values()), key=canonical)
        if key == "excluded_units"
        else normalize(field)
        for key, field in value.items()
    }


def first_difference(a: Any, b: Any, prefix: tuple[str, ...] = ()) -> tuple[str, ...]:
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for key in a:
            if a[key] != b[key]:
                return first_difference(a[key], b[key], (*prefix, key))
    return prefix


def score_by_case(path: Path) -> dict[tuple[str, str, str, str], dict[str, str]]:
    with path.open(newline="") as file:
        return {
            (row["axis"], row["strength"], row["seed"], row["boundary"]): {
                key: value for key, value in row.items() if key != "raw_result_sha256"
            }
            for row in csv.DictReader(file)
            if row["axis"].startswith("B")
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot_before", "pilot_after", "report_before", "report_after"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()

    cases = sorted(path.name for path in args.pilot_before.glob("B*.json"))
    if len(cases) != 19 or cases != sorted(
        path.name for path in args.pilot_after.glob("B*.json")
    ):
        raise ValueError("Expected the same 19 B cases in both runs")
    verified = {}
    for label in cases:
        old = json.loads((args.pilot_before / label).read_bytes())
        new = json.loads((args.pilot_after / label).read_bytes())
        sections = {}
        for field in SECTIONS:
            old_value, new_value = normalize(old[field]), normalize(new[field])
            if old_value != new_value:
                where = first_difference(old_value, new_value)
                raise ValueError(f"B result changed: {label} {field} {where}")
            sections[field] = sha256(canonical(new_value).encode()).hexdigest()
        verified[label] = sections

    old_scores = score_by_case(args.report_before / "misconfirmation.csv")
    new_scores = score_by_case(args.report_after / "misconfirmation.csv")
    if len(old_scores) != 38 or old_scores != new_scores:
        raise ValueError("B winner or terminal-cause scoring changed")
    (args.report_after / "b-invariance.json").write_text(
        json.dumps(verified, indent=2) + "\n"
    )
    print(
        f"Identical B observations, rule streams, C5 cells and scoring for {len(verified)} cases"
    )


if __name__ == "__main__":
    main()
