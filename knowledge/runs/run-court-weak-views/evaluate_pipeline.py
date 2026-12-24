"""Score a checkpoint on Meiji through the court step of scene reconstruction.

This adds what the raw score leaves out: the search for a crop and the fit of the court
to keypoints and lines, with the settings of ``src/tennis_scene/configs/pipeline.yaml``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from evaluate import LONG_SIDE, TEMPLATE, _read_rgb, open_model, resolver_for

from src.tasks.court_detection.geometry.hybrid_homography import HybridHomographyConfig
from src.tasks.court_detection.geometry.paint_observations import PaintConfig
from src.tasks.court_detection.inference.regions import (
    CourtRegionSearchConfig,
    CourtRegionUnavailable,
)
from src.tennis_scene.pipeline.components.court.court_kp import (
    CourtKPConfig,
    CourtKPModule,
)
from src.utils.data.image_record_store import file_sha256
from src.utils.io import write_json_atomic


def score(matrix: Any, row: dict[str, Any]) -> dict[str, Any]:
    if matrix is None:
        return {"h_px": None, "h_ok": False}
    seen = np.array([p is not None for p in row["uv"]])
    target = np.array([p for p in row["uv"] if p is not None])
    points = np.column_stack((TEMPLATE, np.ones(len(TEMPLATE)))) @ np.asarray(matrix).T
    error = np.linalg.norm(points[seen, :2] / points[seen, 2:] - target, axis=1).mean()
    size = row["width"], row["height_px"]
    return {
        "h_px": float(error * LONG_SIDE / max(size)),
        "h_ok": bool(error <= 0.01 * math.hypot(*size)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "checkpoint", "main-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--clips", type=int, help="evenly spaced clips, four images each"
    )
    args = parser.parse_args()
    if os.environ.get("TENNIS_RUN_ID") is None:
        raise RuntimeError("GPU evaluation must run through the training queue.")
    if args.output.exists():
        raise FileExistsError(args.output)
    cv2.setNumThreads(4)
    torch.set_float32_matmul_precision("high")
    settings = yaml.safe_load(
        Path("src/tennis_scene/configs/pipeline.yaml").read_text()
    )["court_kp"]
    region = {
        **settings["region_search"],
        "paint": PaintConfig(**settings["region_search"]["paint"]),
    }
    checkpoint = args.checkpoint.resolve(strict=True)
    config = CourtKPConfig(
        checkpoint=checkpoint, device="cuda", subpixel_refine=settings["subpixel_refine"],
        postprocess=HybridHomographyConfig(**settings["postprocess"]),
        region_search=CourtRegionSearchConfig(**region),
        resolver=resolver_for(checkpoint, args.main_root),
    )  # fmt: skip
    predictor = open_model(
        checkpoint, args.main_root, subpixel_refine=config.subpixel_refine,
        hybrid_config=config.postprocess,
    )  # fmt: skip
    module = CourtKPModule(config)
    rows = json.loads((args.campaign / "meiji-views.json").read_text())
    if args.clips is not None:
        names = sorted({row["clip"] for row in rows})
        kept = {names[i * len(names) // args.clips] for i in range(args.clips)}
        rows = [row for row in rows if row["clip"] in kept]
    started, scored = time.monotonic(), []
    for row in rows:
        try:
            prediction = module.predict_image(_read_rgb(row), predictor)
        except CourtRegionUnavailable as error:
            result: dict[str, Any] = {**score(None, row), "error": str(error)}
        else:
            matrix = prediction.diagnostics["homography_court_metres_to_image_pixels"]
            chosen = prediction.region_selection
            result = {**score(matrix, row), "status": prediction.diagnostics.get("status"),
                      "region": None if chosen is None else chosen["region_xyxy"]}  # fmt: skip
        print(
            f"{row['id']} {result['h_px']} {time.monotonic() - started:.1f} s",
            flush=True,
        )
        scored.append(
            {"id": row["id"], "camera": row["camera"], "clip": row["clip"], **result}
        )
    found = [r["h_px"] for r in scored if r["h_px"] is not None]
    print(
        f"meiji pipeline: {len(scored)} images, found {len(found)}, "
        f"H<=1% {np.mean([r['h_ok'] for r in scored]):.3f}, median {np.median(found):.2f} px512, "
        f"{time.monotonic() - started:.0f} s"
    )
    write_json_atomic(args.output, {
        "checkpoint": str(checkpoint), "checkpoint_sha256": file_sha256(checkpoint),
        "queue_run_id": os.environ["TENNIS_RUN_ID"], "clips": args.clips, "rows": scored,
    })  # fmt: skip


if __name__ == "__main__":
    main()
