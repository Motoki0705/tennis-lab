"""Small, numbered JPEGs from the A1 camera at source presentation times."""

from __future__ import annotations

from math import ceil
from pathlib import Path
from typing import Any, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import file_sha256

from ..configuration.generation import TossSettings
from ..generate_dataset.dataset import Inputs
from ..generate_dataset.inputs import CAMERAS, SOURCE_SIZE
from ..generate_dataset.scene import Scene
from ..generate_dataset.sheets import source_frames

Image: TypeAlias = NDArray[np.uint8]


def _crop(image: Image, points: NDArray[np.float64], size: int) -> Image:
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Missing crop coordinates")
    low, high = points.min(0), points.max(0)
    side = max(96, ceil(float((high - low).max())) + 56)
    if side > min(SOURCE_SIZE) or (low < 0).any() or (high >= SOURCE_SIZE).any():
        raise ValueError(f"Out-of-image crop: {points}")
    x, y = np.clip(
        np.rint((low + high - side) / 2), 0, np.array(SOURCE_SIZE) - side
    ).astype(int)
    return np.asarray(
        cv2.resize(
            image[y : y + side, x : x + side],
            (size, size),
            interpolation=cv2.INTER_CUBIC if size > side else cv2.INTER_AREA,
        )
    )


def _label(tile: Image, text: str, y: int) -> None:
    scale = min(0.63, len(tile) / 260)
    for color, width in [((0, 0, 0), 4), ((255, 255, 255), 1)]:
        cv2.putText(
            tile,
            text,
            (6, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            width,
            cv2.LINE_AA,
        )


def render(
    path: Path,
    scene: Scene,
    inputs: Inputs,
    task: dict[str, Any],
    frames: list[int],
    cfg: TossSettings,
    *,
    review: bool = False,
    highlight: int | None = None,
) -> dict[str, Any]:
    if (
        not frames
        or frames != sorted(set(frames))
        or (highlight is not None and highlight not in frames)
    ):
        raise ValueError("Invalid montage frames")
    camera = task["camera"]
    cam = CAMERAS.index(camera)
    data = scene.arrays
    server = data["player_track_ids"].tolist().index(task["server_track_id"])
    hands = [9, 10] if task["wrist"] is None else [task["wrist"]]
    pts = int(inputs.load(scene.clip, camera)["pts"][0])
    video = scene.clip.video(camera).verify()
    cols = min(
        len(frames), 7 if review else max(cfg.columns, ceil((len(frames) * 1.5) ** 0.5))
    )
    size = (
        cfg.review_tile
        if review
        else max(96, min(cfg.tile, cfg.columns * cfg.tile // cols))
    )
    sheet: Image = np.zeros((ceil(len(frames) / cols) * size, cols * size, 3), np.uint8)
    projected, front = scene.clip.camera(camera).project(data["ball_3d"])
    projected_frames = []
    offscreen = []
    missing_wrist = []
    for f, frame in source_frames(video, pts, frames[0], frames[-1]):
        if f not in frames:
            continue
        if data["ball_vis"][cam, f]:
            ball = data["ball_uv"][cam, f] * SOURCE_SIZE
        else:
            if not front[f]:
                raise ValueError(f"{path}: no ball location at f{f}")
            ball = projected[f]
            if (ball < 0).any() or (ball >= SOURCE_SIZE).any():
                offscreen.append(f)
                ball = np.clip(ball, 0, np.array(SOURCE_SIZE) - 1)
            projected_frames.append(f)
        joints = [j for j in hands if data["human_kp_vis"][server, cam, f, j] > 0]
        if len(joints) != len(hands):
            missing_wrist.append(f)
        wrists = data["human_kp_2d"][server, cam, f, joints] * SOURCE_SIZE
        points = np.vstack([ball, wrists])
        tile = _crop(
            np.asarray(frame.to_ndarray(format="bgr24"), dtype=np.uint8), points, size
        )
        idx = frames.index(f)
        _label(tile, f"f{f}", max(17, size // 9))
        if idx == 0:
            _label(tile, task["task_id"], size - 9)
        if f == highlight:
            cv2.rectangle(tile, (2, 2), (size - 3, size - 3), (0, 215, 255), 5)
        row, col = divmod(idx, cols)
        sheet[row * size : (row + 1) * size, col * size : (col + 1) * size] = tile
    for quality in [90, 82, 72, 60, 45] if review else [92]:
        ok, encoded = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise OSError(path)
        if not review or encoded.nbytes <= 200_000:
            break
    with path.open("xb") as target:
        target.write(encoded.tobytes())
    height, width = sheet.shape[:2]
    return dict(
        file=path.name,
        sha256=file_sha256(path),
        frames=frames,
        width=width,
        height=height,
        bytes=path.stat().st_size,
        projected_ball=projected_frames,
        offscreen=offscreen,
        missing_wrist=missing_wrist,
    )
