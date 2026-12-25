"""Summarize scored views per region; also the source of the E003 allocation.

The synthetic images of the allocation trajectories chose the ``weak`` subsets, so only
the other held-out trajectories (``synthetic-final``) may compare trained conditions.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

AZIMUTH = (0, 15, 30, 45, 60, 75, 90)
ELEVATION = (0, 10, 20, 30, 90)


def bin_of(value: float, edges: tuple[int, ...]) -> int:
    return min(int(np.searchsorted(edges, value, side="right")) - 1, len(edges) - 2)


def errors(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.array([e for row in rows for e in row["kp"] if e is not None])


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool all visible points: typical error, misses beyond 5 px, and usable H."""
    kp = errors(rows)
    if not len(kp):
        return {"images": len(rows), "points": 0}
    return {
        "images": len(rows), "points": len(kp),
        "median": round(float(np.median(kp)), 3), "mean": round(float(kp.mean()), 3),
        "miss5": round(float((kp > 5).mean()), 4),
        "h_ok": round(float(np.mean([r["h_ok"] for r in rows])), 4),
    }  # fmt: skip


def allocation_groups(views: list[dict[str, Any]]) -> set[str]:
    """Every other held-out trajectory per scene; the rest is final evaluation only."""
    groups = defaultdict(set)
    for view in views:
        if view["split"] == "val":
            groups[view["scene"]].add(view["group"])
    return {group for names in groups.values() for group in sorted(names)[::2]}


def final_only(
    rows: list[dict[str, Any]], views: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Drop the synthetic images whose scores chose the ``weak`` subsets."""
    groups = allocation_groups(views)
    group_of = {view["id"]: view["group"] for view in views}
    return [row for row in rows if group_of[row["id"]] not in groups]


def grid(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    cells: list[list[list[dict[str, Any]]]] = [
        [[] for _ in AZIMUTH[:-1]] for _ in ELEVATION[:-1]
    ]
    for row in rows:
        cells[bin_of(row["elevation"], ELEVATION)][
            bin_of(row["azimuth"], AZIMUTH)
        ].append(row)
    return [[summary(cell) for cell in line] for line in cells]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, nargs="+")
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    views = json.loads((args.campaign / "synthetic-views.json").read_text())
    for path in args.scores:
        sets = json.loads(path.read_text())["sets"]
        sets["synthetic-final"] = final_only(sets["synthetic"], views)
        print(f"== {path.stem}")
        for name, rows in sets.items():
            print(name, summary(rows))
        for camera in sorted({row["camera"] for row in sets["meiji"]}):
            print(
                " ",
                camera,
                summary([r for r in sets["meiji"] if r["camera"] == camera]),
            )
        for line, low in zip(grid(sets["synthetic"]), ELEVATION, strict=False):
            print(
                f"  el{low:>2}+ "
                + " ".join(
                    f"{c.get('median', 0):6.2f}/{c.get('miss5', 0):4.0%}/{c['images']:<4}"
                    for c in line
                )
            )


if __name__ == "__main__":
    main()
