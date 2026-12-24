"""Freeze equally sized training subsets that differ only in which views they hold.

- ``even``: a uniform draw from the training trajectories.
- ``weak``: half uniform; half in proportion to the error of each region of the view
  grid, measured on the allocation trajectories. It knows nothing about real cameras.
- ``near``: half uniform; half from the views closest to the four Meiji cameras. It
  uses their position and lens only, never an error measured on their images.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from report import AZIMUTH, ELEVATION, bin_of, errors

from src.utils.data.image_record_store import file_sha256
from src.utils.io import write_json_atomic

# One unit of difference between two views: deg behind baseline, deg down, deg lens, m.
VIEW_SCALE = {"azimuth": 10.0, "elevation": 3.0, "hfov": 15.0, "distance": 4.0}
NEAR_POOL = 0.75  # draw from the closest views, keeping several trajectories per court
SHRINK_POINTS = 500  # a region with few scored points stays close to the overall error
MISS_PX = 5.0
MIN_VISIBLE = 4  # fewer points cannot define a court, so such regions are not favoured


def distance_to_cameras(
    views: list[dict[str, Any]], cameras: list[dict[str, Any]]
) -> np.ndarray:
    def table(rows: list[dict[str, Any]]) -> np.ndarray:
        return np.array([[r[k] / s for k, s in VIEW_SCALE.items()] for r in rows])

    gaps = table(views)[:, None] - table(cameras)[None]
    return np.asarray(np.linalg.norm(gaps, axis=2).min(axis=1))


def allocation_groups(views: list[dict[str, Any]]) -> set[str]:
    """Every other held-out trajectory per scene; the rest is final evaluation only."""
    groups = defaultdict(set)
    for view in views:
        if view["split"] == "val":
            groups[view["scene"]].add(view["group"])
    return {group for names in groups.values() for group in sorted(names)[::2]}


def region(view: dict[str, Any]) -> tuple[int, int]:
    return bin_of(view["elevation"], ELEVATION), bin_of(view["azimuth"], AZIMUTH)


def error_by_region(
    rows: list[dict[str, Any]],
) -> tuple[dict[tuple[int, int], float], float]:
    cells = defaultdict(list)
    for row in rows:
        cells[region(row)].append(row)
    overall = float((errors(rows) > MISS_PX).mean())
    result = {}
    for cell, members in cells.items():
        misses = errors(members) > MISS_PX
        result[cell] = float(
            (misses.sum() + SHRINK_POINTS * overall) / (len(misses) + SHRINK_POINTS)
        )
    return result, overall


def draw(
    views: list[dict[str, Any]],
    weights: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> list[int]:
    if (weights > 0).sum() < count:
        raise ValueError(f"Only {(weights > 0).sum()} views can be drawn, not {count}.")
    chosen = rng.choice(
        len(views), size=count, replace=False, p=weights / weights.sum()
    )
    return [int(i) for i in chosen]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--images", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    views = json.loads((args.campaign / "synthetic-views.json").read_text())
    scored = json.loads(args.scores.read_text())["sets"]["synthetic"]
    groups = allocation_groups(views)
    group_of = {view["id"]: view["group"] for view in views}
    rows = [row for row in scored if group_of[row["id"]] in groups]
    if not rows or any(row["split"] != "val" for row in rows):
        raise ValueError("The allocation must use held-out trajectories only.")
    train = [view for view in views if view["split"] == "train"]
    pool = args.campaign / "inputs/pool"
    template = json.loads((pool / "scene-4.train.subset.json").read_text())

    by_region, overall = error_by_region(rows)
    usable = {
        cell: np.median([v["visible"] for v in train if region(v) == cell])
        >= MIN_VISIBLE
        for cell in {region(v) for v in train}
    }
    weak = np.array([
        by_region.get(region(v), overall) if usable[region(v)] else 0.0 for v in train
    ])  # fmt: skip
    meiji = json.loads((args.campaign / "meiji-views.json").read_text())
    cameras = list({row["camera"]: row for row in meiji}.values())
    closeness = distance_to_cameras(train, cameras)
    near = np.zeros(len(train))
    near[np.argsort(closeness, kind="stable")[: round(args.images * NEAR_POOL)]] = 1.0

    half = args.images // 2
    report: dict[str, Any] = {
        "scores_sha256": file_sha256(args.scores), "images": args.images, "seed": args.seed,
        "allocation_groups": sorted(groups), "allocation_images": len(rows),
        "miss_by_region": {str(k): v for k, v in sorted(by_region.items())},
        "subsets": {},
    }  # fmt: skip
    # The trainer accepts a pair of subsets only if both carry the same selection seed.
    validation = json.loads((pool / "scene-4.val.subset.json").read_text())
    write_json_atomic(
        pool / f"val-s{args.seed}.subset.json",
        {**validation, "selection_seed": args.seed},
    )
    ones = np.ones(len(train))
    for name, focus in (("even", None), ("weak", weak), ("near", near)):
        rng = np.random.default_rng(args.seed)
        base = draw(train, ones, args.images if focus is None else half, rng)
        if focus is not None:
            focus = focus.copy()
            focus[base] = 0.0
            base += draw(train, focus, args.images - half, rng)
        rng.shuffle(base)
        chosen = [train[i] for i in base]
        path = pool / f"{name}-{args.images}-s{args.seed}.subset.json"
        if path.exists():
            raise FileExistsError(path)
        write_json_atomic(path, {
            **template, "selection_seed": args.seed,
            "samples": [{"sample_id": v["id"], "scene_id": v["scene"]} for v in chosen],
        })  # fmt: skip
        table = np.zeros((len(ELEVATION) - 1, len(AZIMUTH) - 1), dtype=int)
        for view in chosen:
            table[region(view)] += 1
        report["subsets"][name] = {
            "sha256": file_sha256(path), "grid": table.tolist(),
            "near_cameras": int(near[base].sum()),
            "scenes": {s: sum(v["scene"] == s for v in chosen) for s in ("B00", "B01", "B02", "B03")},
        }  # fmt: skip
        print(
            name,
            report["subsets"][name]["near_cameras"],
            report["subsets"][name]["scenes"],
            table.tolist(),
        )
    print({k: v for k, v in report.items() if k.startswith("miss")})
    write_json_atomic(
        args.campaign / f"allocation-{args.images}-s{args.seed}.json", report
    )


if __name__ == "__main__":
    main()
