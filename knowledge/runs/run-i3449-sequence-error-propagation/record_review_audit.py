"""Publish the verified C23 audit receipts and a compact table of changed cells."""

from __future__ import annotations

import argparse
import csv
import json
from hashlib import sha256
from io import StringIO
from pathlib import Path
from typing import Any

RUN = Path(__file__).resolve().parent
IDENTITY = (
    "phase",
    "case",
    "method",
    "split",
    "metric",
    "cell_key",
    "subject_type",
    "subject_id",
    "filters",
    "bin_version",
)
VALUES = (
    "status",
    "value",
    "denominator",
    "candidate_count",
    "unknown_count",
    "unknown_by_reason",
)


def _csv_value(value: Any) -> str:
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return "" if value is None else str(value)


def cell_table(differences: list[dict[str, Any]]) -> bytes:
    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        (
            *IDENTITY,
            *(f"{value}_{side}" for value in VALUES for side in ("before", "after")),
        )
    )
    for row in differences:
        writer.writerow(
            (
                *(_csv_value(row[key]) for key in IDENTITY),
                *(
                    _csv_value(record.get(value))
                    for value in VALUES
                    for record in (row["before"] or {}, row["after"] or {})
                ),
            )
        )
    return output.getvalue().encode()


def records(source: Path) -> dict[str, bytes]:
    reported = (source / "summary.json").read_bytes()
    summary = json.loads(reported)
    if (
        summary["status"] != "passed"
        or any(summary["changed_decisions"].values())
        or not summary["frozen_union_matches"]
        or summary["test_reference_batches"] != 0
        or summary["replays"] != 0
        or summary["freeze_sha256"]
        != sha256((RUN / "freeze.json").read_bytes()).hexdigest()
    ):
        raise ValueError("The frozen C23 audit has not passed")
    files = {"summary.json": reported}
    for name, expected in summary["outputs_sha256"].items():
        content = (source / name).read_bytes()
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"Audit output changed: {name}")
        files[name] = content
    rows = json.loads(files.pop("changed-cells.json"))
    if len(rows) != summary["changed_cells"]:
        raise ValueError("The number of changed statistics cells differs")
    files["changed-cells.csv"] = cell_table(rows)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files = records(args.source)
    destination = RUN / "review-audit"
    if args.check:
        if {path.name for path in destination.iterdir()} != files.keys():
            raise ValueError("The published audit file set differs")
        for name, content in files.items():
            if content != (destination / name).read_bytes():
                raise ValueError(f"Published audit evidence differs: {name}")
    else:
        destination.mkdir()
        for name, content in files.items():
            (destination / name).write_bytes(content)
    print(f"{len(files)} audit files match the saved output")


if __name__ == "__main__":
    main()
