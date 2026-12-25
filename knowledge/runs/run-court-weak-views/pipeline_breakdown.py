"""Explain the E005 pipeline scores: why courts were refused, and what the count hides.

``adopt_reconstruction.py`` applies the rule. This looks at the same files afterwards and
decides nothing. The standard court step accepts only courts whose 14 points are all
inside the image. Where the image cuts off a point of the real court, it therefore
accepts only courts that pull this point inwards; ``h_ok`` does not see that, because it
scores the visible points.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from adopt_reconstruction import BLOCK, MODELS
from evaluate import TEMPLATE

from src.tasks.court_detection.inference.regions import CourtRegionSearchConfig

GATE = CourtRegionSearchConfig()  # pipeline.yaml keeps these two defaults
OUTCOMES = ("correct", "wrong", "refused: outside image only", "refused: other")


def true_margin(view: dict[str, Any]) -> float:
    """Distance in pixels from the image edge to the real court's outermost point.

    Negative when a point lies outside. The unseen point comes from the seen ones.
    """
    seen = [p is not None for p in view["uv"]]
    image_points = np.array([p for p in view["uv"] if p is not None], float)
    template = np.asarray(TEMPLATE, float)
    matrix, _ = cv2.findHomography(template[seen], image_points)
    points = np.column_stack((template, np.ones(len(template)))) @ matrix.T
    points = points[:, :2] / points[:, 2:]
    limit = np.array([view["width"], view["height_px"]]) - 1
    return float(min(points.min(), (limit - points).min()))


def outcome(row: dict[str, Any]) -> str:
    if row["h_px"] is not None:
        return "correct" if row["h_ok"] else "wrong"
    regions = ast.literal_eval(row["error"].split("requirements: ", 1)[1])
    only_outside = any(
        r["status"] == "ok" and r["convex"] and not r["inside_content"]
        and r["area_ratio"] >= GATE.min_area_ratio and r["inliers"] >= GATE.min_inliers
        for r in regions
    )  # fmt: skip
    return OUTCOMES[2] if only_outside else OUTCOMES[3]


def paired_medians(
    base: dict[str, dict[str, Any]], other: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Compare the errors on every image where both models had a court accepted.

    Wrong courts count too: dropping them would hide what made a model less accurate.
    The interval resamples runs of neighbouring clips, as the acceptance rule does.
    """
    clips = sorted({row["clip"] for row in base.values()})
    pairs: list[list[tuple[float, float]]] = [[] for _ in clips]
    for i, row in base.items():
        if row["h_px"] is not None and other[i]["h_px"] is not None:
            pairs[clips.index(row["clip"])].append((row["h_px"], other[i]["h_px"]))
    table = [np.array(pair).reshape(-1, 2) for pair in pairs]
    rng = np.random.default_rng(0)
    starts = rng.integers(len(clips), size=(4000, -(-len(clips) // BLOCK)))
    picks = ((starts[..., None] + np.arange(BLOCK)) % len(clips)).reshape(4000, -1)
    medians = np.array(
        [np.median(np.concatenate([table[c] for c in pick]), 0) for pick in picks[:, : len(clips)]]
    )  # fmt: skip
    low, high = np.percentile(medians[:, 1] - medians[:, 0], [2.5, 97.5])
    both = np.concatenate(table)
    return {
        "images": len(both), "larger": int((both[:, 1] > both[:, 0]).sum()),
        "medians": np.median(both, axis=0).tolist(), "interval": (float(low), float(high)),
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "campaign"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    views = {
        view["id"]: view
        for view in json.loads((args.campaign / "meiji-views.json").read_text())
    }
    models = {}
    for name in MODELS:
        path = args.scores / f"e005-pipeline-{name}.json"
        models[name] = {r["id"]: r for r in json.loads(path.read_text())["rows"]}
    first = models[MODELS[0]]
    for camera in sorted({row["camera"] for row in first.values()}):
        ids = [i for i, row in first.items() if row["camera"] == camera]
        margins = [true_margin(views[i]) for i in ids]
        print(f"{camera}: real court {min(margins):+.1f} px inside the image edge")
        for name, rows in models.items():
            found = [outcome(rows[i]) for i in ids]
            print(f"  {name}:", ", ".join(f"{o} {found.count(o)}" for o in OUTCOMES))
    for name in MODELS[1:]:
        rows = models[name]
        pair = paired_medians(first, rows)
        wrong = sorted(round(r["h_px"], 1) for r in rows.values() if outcome(r) == "wrong")  # fmt: skip
        print(
            f"{name}: both accepted {pair['images']} images, median "
            "{:.2f} -> {:.2f} px [{:+.2f}, {:+.2f}] over clips".format(
                *pair["medians"], *pair["interval"]
            ),
            f"larger in {pair['larger']}; wrong courts are off by {wrong} px",
            sep=", ",
        )


if __name__ == "__main__":
    main()
