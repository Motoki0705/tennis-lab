"""Measure the round-one repair and explain the earlier Auto cell-count change."""

import argparse
import json
from collections import Counter
from pathlib import Path

from verify import INFEASIBLE, MODES, Record, digest, legacy, load, timing_checks

CellKey = tuple[str, str, str, tuple[tuple[str, str], ...], str, str, str, str]


def cell_keys(cells: list[Record]) -> Counter[CellKey]:
    return Counter(
        (
            row["metric_id"], row["subject_type"], row["subject_id"],
            tuple(sorted(row["filters"].get("bins", {}).items())),
            row["filters"].get("shot_role", ""),
            row["filters"].get("landing_result", ""),
            row["filters"].get("terminal_cause", ""),
            row["filters"].get("shot_subtype", ""),
        )
        for row in cells
    )


def changed_height_cells(difference: Counter[CellKey]) -> list[Record]:
    grouped: Counter[tuple[str, str, str]] = Counter()
    for (metric, _, _, bins, role, _, _, _), count in difference.items():
        [(axis, height)] = bins
        assert axis == "contact_height"
        grouped[height, metric, role] += count
    return [
        {"bin": height, "metric_id": metric, "shot_role": role or None, "cells": count}
        for (height, metric, role), count in sorted(grouped.items())
    ]


def decision_row(record: Record) -> Record:
    result = legacy(record)
    if record["source"]["table"] == "player_position_samples" and record["metadata"]:
        result["metadata"] = {
            key: value for key, value in record["metadata"].items()
            if key != "input_sha256"
        }
    return result


def compare_repair(before: Path, after: Path) -> Record:
    modes = {}
    for mode in MODES:
        paths = [folder / f"{mode}-facts.json" for folder in (before, after)]
        old, fixed = (load(path)["records"] for path in paths)
        assert [decision_row(row) for row in old] == [decision_row(row) for row in fixed]
        audits = [load(folder / f"{mode}-audit.json") for folder in (before, after)]
        assert all(
            audits[0][key] == audits[1][key]
            for key in ("held_prediction_groups", "groups", "roots", "qa_exclusions")
        )
        statistics = [digest(folder / f"{mode}-statistics.json") for folder in (before, after)]
        assert statistics[0] == statistics[1]
        timing: Counter[str] = Counter()
        for record in fixed:
            if record["hold_reason"] == "trajectory_time_unresolved":
                field = "contact" if record["kind"] == "contact_zone" else "first_bounce_evidence"
                timing[" + ".join(timing_checks(record["hold_origin"], field))] += 1
        modes[mode] = {
            "raw_timing_conditions": dict(timing),
            "statistics_sha256": statistics[0],
            "facts_sha256": [digest(path) for path in paths],
            "infeasible_series_facts": [
                sum(row["hold_reason"] == INFEASIBLE for row in records)
                for records in (old, fixed)
            ],
            "server_cause_groups": [
                [
                    {key: row[key] for key in ("split", "count", "upstream_reason_code")}
                    for row in audit["held_origin_groups"]
                    if row["kind"] == "point_server_team"
                ]
                for audit in audits
            ],
        }
    return modes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statistics_3752", type=Path)
    parser.add_argument("original_after", type=Path)
    parser.add_argument("repaired_after", type=Path)
    args = parser.parse_args()
    earlier = load(args.statistics_3752)
    repaired_path = args.repaired_after / "auto-statistics.json"
    repaired = load(repaired_path)
    old_keys, repaired_keys = cell_keys(earlier), cell_keys(repaired)
    differences = {
        "earlier": {"cells": len(earlier), "sha256": digest(args.statistics_3752)},
        "round_one_repair": {"cells": len(repaired), "sha256": digest(repaired_path)},
        "earlier_only": changed_height_cells(old_keys - repaired_keys),
        "round_one_repair_only": changed_height_cells(repaired_keys - old_keys),
    }
    report = {
        "historical_auto_statistics": differences,
        "round_one_before_after": compare_repair(args.original_after, args.repaired_after),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
