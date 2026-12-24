"""Score one checkpoint on every frozen view and keep one row per image."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from itertools import islice
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.synthetic_data_generation.dataset.court.sample_store import open_court_store
from src.tasks.court_detection.configuration import TennisCourtEvaluationSourceConfig
from src.tasks.court_detection.geometry.confidence_homography import (
    estimate_confidence_homography,
)
from src.tasks.court_detection.geometry.homography import court_template_xy
from src.tasks.court_detection.inference.predictor import CourtPredictor
from src.tasks.court_detection.model_io.contracts import CourtKeypointPrediction
from src.tasks.court_detection.scaling.real_split import TennisCourtEvaluationInput
from src.utils.configuration import PathResolver, PathRole, RuntimePathRoots
from src.utils.data.image_record_store import ImageRecordStore, file_sha256
from src.utils.io import write_json_atomic
from src.utils.schema.court import GROUND_COURT_KP_NAMES

LONG_SIDE = 512
BATCH_SIZE = 8
H_INLIER_RATIO = 0.005  # of the image diagonal, as in #2633
H_MIN_SCORE = 0.05
TEMPLATE = court_template_xy().astype(np.float64)
IDENTITY_KEYS = (
    "scene", "split", "camera", "clip", "visible",
    "azimuth", "elevation", "height", "distance", "hfov",
)  # fmt: skip


def score(
    points: np.ndarray, scores: np.ndarray, truth: list[list[float] | None],
    width: int, height: int,
) -> dict[str, Any]:  # fmt: skip
    """Measure raw peaks and a fitted homography on the visible labels only."""
    if points.shape != (14, 2) or not np.isfinite(points).all():
        raise ValueError("Scoring needs one finite peak for each of the 14 channels.")
    seen = np.array([p is not None for p in truth])
    target = np.array([p if p is not None else (np.nan, np.nan) for p in truth])
    scale = LONG_SIDE / max(width, height)
    errors = np.linalg.norm(points[seen] - target[seen], axis=1) * scale
    diagonal = math.hypot(width, height)
    fit = estimate_confidence_homography(
        TEMPLATE, points, scores,
        reprojection_threshold_px=H_INLIER_RATIO * diagonal, min_score=H_MIN_SCORE,
    )  # fmt: skip
    fitted = None
    if fit.matrix is not None and seen.any():
        error = np.linalg.norm(fit.projected[seen] - target[seen], axis=1).mean()
        fitted = float(error * scale)
    return {
        "kp": [None if not s else float(e) for s, e in _pair(seen, errors)],
        "h_px": fitted,
        "h_ok": fitted is not None and fitted / scale <= 0.01 * diagonal,
    }


def _pair(seen: np.ndarray, errors: np.ndarray) -> Iterator[tuple[bool, float]]:
    values = iter(errors)
    for flag in seen:
        yield bool(flag), next(values) if flag else math.nan


@cache
def _store(root: str) -> ImageRecordStore:
    return open_court_store(Path(root))


def _read_rgb(row: dict[str, Any]) -> np.ndarray:
    image = cv2.imread(row["image"])
    if image is None:
        raise OSError(f"Could not read {row['image']}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def image_sets(
    campaign: Path, tcd: Path, registry: Path, names: list[str], limit: int | None
) -> Iterator[tuple[str, list[dict[str, Any]], Callable[[dict[str, Any]], Any]]]:
    for name in names:
        if name == "synthetic":
            rows = json.loads((campaign / "synthetic-views.json").read_text())
            rows = [row for row in rows if row["split"] == "val"]
            load = lambda row: _store(row["store"]).rgb(row["index"])  # noqa: E731
        elif name == "meiji":
            rows = json.loads((campaign / "meiji-views.json").read_text())
            load = _read_rgb
        else:
            source = TennisCourtEvaluationInput(
                TennisCourtEvaluationSourceConfig(
                    "tennis_court_evaluation", tcd, registry
                )
            )
            rows = []
            for record in source.records("test" if name == "tcd-test" else "val"):
                width, height = record.payload["width"], record.payload["height"]
                points = np.asarray(record.payload["keypoints"], dtype=np.float64)
                seen = ((points >= 0) & (points < [width, height])).all(axis=1)
                rows.append(
                    {"id": record.sample_id, "width": width, "height_px": height,
                     "uv": [p.tolist() if s else None for p, s in zip(points, seen.tolist(), strict=True)],
                     "visible": int(seen.sum()), "record": record}
                )  # fmt: skip
            load = lambda row, source=source: source.load(row["record"]).image  # noqa: E731
        if limit is not None:
            rows = rows[:: max(1, len(rows) // limit)][:limit]
        yield name, rows, load


def evaluate(
    model: CourtPredictor, rows: list[dict[str, Any]], load: Callable
) -> list[dict[str, Any]]:
    shapes: dict[tuple[int, int], list[int]] = defaultdict(list)
    for position, row in enumerate(rows):
        shapes[model.batch_image_size(row["height_px"], row["width"])].append(position)
    scored: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for positions in shapes.values():
            cursor = iter(positions)
            while batch := list(islice(cursor, BATCH_SIZE)):
                images = list(
                    pool.map(lambda i: model.prepare_batch_image(load(rows[i])), batch)
                )
                predictions = model.predict_prepared(
                    images, postprocess="none", heads=("kp",)
                )
                for position, prediction in zip(batch, predictions, strict=True):
                    if isinstance(prediction, ValueError):
                        raise prediction
                    row, head = rows[position], prediction.raw_heads["kp"]
                    if not isinstance(head, CourtKeypointPrediction):
                        raise TypeError("The kp head did not return keypoints.")
                    points = head.keypoints[:, 0].numpy()
                    scored[position] = {
                        "id": row["id"],
                        **{key: row[key] for key in IDENTITY_KEYS if key in row},
                        **score(
                            points,
                            head.scores[:, 0].numpy(),
                            row["uv"],
                            row["width"],
                            row["height_px"],
                        ),
                        "pred": np.round(points, 2).tolist(),
                        "conf": np.round(head.scores[:, 0].numpy(), 4).tolist(),
                    }
    return [scored[position] for position in range(len(rows))]


def resolver_for(checkpoint: Path, main_root: Path) -> PathResolver:
    main_root = main_root.resolve(strict=True)
    return PathResolver(
        RuntimePathRoots(
            project_root=Path.cwd(), data_root=main_root / "data",
            checkpoint_root=main_root / "ckpt",
            external_asset_root=main_root / "third_party",
            artifact_root=checkpoint.parent, output_root=checkpoint.parent,
            cache_root=Path.cwd() / ".cache",
        )
    )  # fmt: skip


def open_model(checkpoint: Path, main_root: Path, **options: Any) -> CourtPredictor:
    return CourtPredictor.load_from_checkpoint(
        checkpoint, device="cuda", resolver=resolver_for(checkpoint, main_root),
        checkpoint_role=PathRole.ARTIFACT, **options,
    )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "checkpoint", "tcd", "registry", "main-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--sets", nargs="+", default=["synthetic", "meiji", "tcd-val"],
                        choices=["synthetic", "meiji", "tcd-val", "tcd-test"])  # fmt: skip
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if os.environ.get("TENNIS_RUN_ID") is None:
        raise RuntimeError("GPU evaluation must run through the training queue.")
    if args.output.exists():
        raise FileExistsError(args.output)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    checkpoint = args.checkpoint.resolve(strict=True)
    model = open_model(checkpoint, args.main_root, peak_threshold=0.0, nms_kernel=1)
    kp = model.adapter.spec.target_bundle.targets["kp"]
    if tuple(kp.channel_names) != GROUND_COURT_KP_NAMES:
        raise ValueError("The checkpoint does not predict camera-view KP14.")
    if model.short_side != LONG_SIDE or not model.adapter.spec.pose_long_side:
        print(
            f"note: input size {model.short_side}, long side {model.adapter.spec.pose_long_side}"
        )
    result: dict[str, Any] = {
        "checkpoint": str(checkpoint), "checkpoint_sha256": file_sha256(checkpoint),
        "input_size": model.short_side, "long_side": bool(model.adapter.spec.pose_long_side),
        "queue_run_id": os.environ["TENNIS_RUN_ID"], "limit": args.limit, "sets": {},
    }  # fmt: skip
    for name, rows, load in image_sets(
        args.campaign, args.tcd, args.registry, args.sets, args.limit
    ):
        started = time.monotonic()
        scored = evaluate(model, rows, load)
        result["sets"][name] = scored
        errors = np.array([e for row in scored for e in row["kp"] if e is not None])
        print(
            f"{name}: {len(scored)} images, KP mean {errors.mean():.2f} median "
            f"{np.median(errors):.2f} px512, H<=1% {np.mean([r['h_ok'] for r in scored]):.3f}, "
            f"{time.monotonic() - started:.0f} s",
            flush=True,
        )
    write_json_atomic(args.output, result)


if __name__ == "__main__":
    main()
