"""One fixed camera from three frames, by the method and limits of the E026 Web clips.

The limits were set on 1280x720 pictures, so pixels are compared at that width. They
are not relaxed: a video that misses one is reported and gets no later stage.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

from src.tasks.court_detection.geometry.homography import court_template_xy
from src.tasks.court_detection.inference.predictor import CourtPredictor
from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.geometry.planar_camera import PlanarCameraFitError, fit_planar_camera
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

from ..features.inputs import Row
from ..web.segments import COURT_LINES, MAX_LINE_OFFSET, line_offsets

WIDTH = 1280
MIN_SCORE, MIN_POINTS = 0.3, 8
MAX_RMSE_PX, MAX_DRIFT_PX = 8.0, 5.0
MAX_CENTRE_M, MAX_FOCAL = 0.5, 0.05
Array: TypeAlias = NDArray[np.float64]


def pictures(video: Path, chosen: list[int]) -> list[NDArray[np.uint8]]:
    """BGR pictures of the original file at the chosen frame numbers."""
    capture, found, index = cv2.VideoCapture(str(video)), [], 0
    while index <= chosen[-1]:
        ok, picture = capture.read()
        if not ok:
            raise ValueError(f"{video}: no frame {index}")
        if index in chosen:
            found.append(np.asarray(picture, np.uint8))
        index += 1
    return found


def rms(error: Array) -> float:
    """Over points and both axes, as in E026."""
    return float(np.sqrt(np.mean(np.square(error))))


def fit(predictor: Any, picture: NDArray[np.uint8]) -> Row:
    height, width = picture.shape[:2]
    rgb = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
    found = predictor.predict(rgb, postprocess="hybrid", heads=("kp", "line"))
    raw = found.raw_heads["kp"].keypoints[:, 0].numpy().astype(float)
    score = found.raw_heads["kp"].scores[:, 0].numpy().astype(float)
    with np.errstate(invalid="ignore"):
        inside = ((raw >= 0) & (raw < [width, height])).all(-1)
    good = (score >= MIN_SCORE) & np.isfinite(raw).all(-1) & inside
    row: Row = dict(status=found.homography.status, points=int(good.sum()))
    if row["status"] != "ok" or not good.any():
        return row
    world = np.c_[court_template_xy(14).astype(float), np.zeros(14)]
    projected = np.asarray(found.homography.projected, float)
    try:
        camera = fit_planar_camera(
            world, projected, np.ones(14), (width, height), require_in_image=False
        )
    except PlanarCameraFitError as error:
        return dict(row, status=f"no camera: {error}")
    pixels = (world @ camera.R.T + camera.t) @ camera.K.T
    pixels = pixels[:, :2] / pixels[:, 2:]
    return dict(
        row,
        rmse=rms((pixels - raw)[good]),
        court=pixels.tolist(),
        K=camera.K.tolist(),
        R=camera.R.tolist(),
        t=camera.t.tolist(),
        centre=camera.center.tolist(),
    )


def judge(rows: list[Row], width: int) -> Row:
    """Every number beside its limit. ``accepted`` needs all of them."""
    points = min(row["points"] for row in rows)
    checks: Row = dict(points=dict(value=points, at_least=MIN_POINTS))
    valid = all(row["status"] == "ok" for row in rows)
    if valid:
        scale = WIDTH / width
        pairs = list(combinations(rows, 2))
        values = {
            "rmse_px": (scale * max(row["rmse"] for row in rows), MAX_RMSE_PX),
            "drift_px": (
                scale * max(rms(np.subtract(a["court"], b["court"])) for a, b in pairs),
                MAX_DRIFT_PX,
            ),
            "centre_m": (
                max(
                    np.linalg.norm(np.subtract(a["centre"], b["centre"]))
                    for a, b in pairs
                ),
                MAX_CENTRE_M,
            ),
            "focal": (
                np.ptp([row["K"][0][0] for row in rows]) / rows[1]["K"][0][0],
                MAX_FOCAL,
            ),
        }
        for name, (value, limit) in values.items():
            checks[name] = dict(value=float(value), at_most=limit)
    passed = valid and all(
        c["value"] >= c["at_least"] if "at_least" in c else c["value"] <= c["at_most"]
        for c in checks.values()
    )
    return dict(checks=checks, accepted=passed)


def draw(picture: NDArray[np.uint8], camera: PinholeCamera) -> NDArray[np.uint8]:
    """Dashed court lines at three times the size, for the check by eye."""
    big = cv2.resize(picture, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    for start, stop in COURT_LINES:
        xy = np.linspace(start, stop, 20)
        uv, _ = camera.project(np.c_[xy, np.zeros(len(xy))])
        dots = np.rint(((uv + 0.5) * 3 - 0.5) * 16).astype(int).tolist()
        for a, b in zip(dots[::2], dots[1::2], strict=True):
            cv2.line(big, tuple(a), tuple(b), (0, 0, 255), 1, cv2.LINE_AA, 4)
    return np.asarray(big, np.uint8)


def calibrate(video: Path, record: Row, checkpoint: Path, output: Path) -> Row:
    """``output`` gets court.json and a picture of the lines in each tested frame."""
    count, (width, height) = record["num_frames"], record["size"]
    frames = [0, (count - 1) // 2, count - 1]
    images = pictures(FileRef(video, record["source_sha256"]).verify(), frames)
    predictor = CourtPredictor.load_from_checkpoint(checkpoint, device="cpu")
    rows = [
        dict(fit(predictor, image), frame=i)
        for i, image in zip(frames, images, strict=True)
    ]
    result: Row = dict(
        source_sha256=record["source_sha256"],
        detector_sha256=file_sha256(checkpoint),
        size=[width, height],
        frames=rows,
        **judge(rows, width),
    )
    if rows[1]["status"] == "ok":
        middle = PinholeCamera("cam0", *(np.array(rows[1][k]) for k in "KRt"))
        lines = []
        for i, image in zip(frames, images, strict=True):
            gray = np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), np.uint8)
            lines.append(dict(frame=i, **line_offsets(gray, middle)))
            cv2.imwrite(str(output / f"court-{i:06d}.png"), draw(image, middle))
        near = bool(middle.center[1] < 0)
        moved = WIDTH / width * max(row["median_px"] for row in lines)
        result["checks"]["lines_px"] = dict(value=moved, at_most=MAX_LINE_OFFSET)
        result.update(
            lines=lines,
            near_side=near,
            accepted=bool(result["accepted"] and near and moved <= MAX_LINE_OFFSET),
            camera={k: rows[1][k] for k in "KRt"},
        )
    save_json(result, output / "court.json")
    return result
