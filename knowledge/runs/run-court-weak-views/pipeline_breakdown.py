"""Explain the E005 pipeline scores: why courts were refused, and what the count hides.

``adopt_reconstruction.py`` applies the rule. This looks at the same files afterwards and
decides nothing. The standard court step accepts only courts whose 14 points are all
inside the image, so a camera that cuts off a point of the real court cannot be right.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from adopt_reconstruction import MODELS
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
    common = [i for i in first if all(rows[i]["h_ok"] for rows in models.values())]
    for name, rows in models.items():
        error = np.array([rows[i]["h_px"] for i in common])
        base = np.array([first[i]["h_px"] for i in common])
        wrong = sorted(round(r["h_px"], 1) for r in rows.values() if outcome(r) == "wrong")  # fmt: skip
        print(
            f"{name}: median {np.median(error):.2f} px on the {len(common)} images that "
            f"all models place correctly, larger than {MODELS[0]} in "
            f"{(error > base).sum()}; wrong courts are off by {wrong} px"
        )


if __name__ == "__main__":
    main()
