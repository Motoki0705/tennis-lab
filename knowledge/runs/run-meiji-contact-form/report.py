"""Summarise how well disjoint camera pairs agree on each contact form candidate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

GROUPS = {
    "all": None, "forehand": ("groundstroke_forehand",), "serve": ("serve_overhead",),
    "volley": ("volley_forehand", "volley_backhand", "volley_center"),
}
MIN_CONTACTS = 10


def ranks(values: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(values)).astype(float)


def summary(rows: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    values = np.array([row["all"][name] for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < MIN_CONTACTS:
        return None
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    differences, correlations, pairs = [], [], []
    for split in range(3):
        first, second = (np.array([row["splits"][split][half][name] for row in rows], dtype=float) for half in (0, 1))
        both = np.isfinite(first) & np.isfinite(second)
        if both.sum() < MIN_CONTACTS:
            continue
        pairs.append(int(both.sum()))
        differences.append(round(float(np.median(np.abs(first[both] - second[both]))), 3))
        correlations.append(round(float(np.corrcoef(ranks(first[both]), ranks(second[both]))[0, 1]), 2))
    return {
        "contacts": len(values), "median": round(float(median), 3), "iqr": round(float(q3 - q1), 3),
        "pair_contacts": pairs, "pair_median_abs_difference": differences, "pair_rank_correlation": correlations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.measures.read_text(encoding="utf-8"))
    report: dict[str, Any] = {"contacts": len(rows), "groups": {}}
    for group, subtypes in GROUPS.items():
        members = [row for row in rows if subtypes is None or row["subtype"] in subtypes]
        found = {name: summary(members, name) for name in rows[0]["all"]}
        report["groups"][group] = {
            "contacts": len(members), "measures": {name: value for name, value in found.items() if value is not None},
        }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for group, found in report["groups"].items():
        print(f"== {group} ({found['contacts']})")
        for name, value in found["measures"].items():
            print(f"{name:28s} n={value['contacts']:3d} median {value['median']:7.2f} IQR {value['iqr']:6.2f} "
                  f"| pairs |d| {value['pair_median_abs_difference']} r {value['pair_rank_correlation']}")


if __name__ == "__main__":
    main()
