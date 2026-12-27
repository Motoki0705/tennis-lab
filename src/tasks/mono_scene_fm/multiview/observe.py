"""Slow image work, resumable per clip: stills, then paint offsets near one seed rig."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef, decode_json
from src.utils.atomic_rename import RENAME_NOREPLACE, renameat2
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.schema.court import (
    NUM_GROUND_COURT_KP,
    STANDARD_COURT_CONFIG,
    court_keypoints_3d,
)

from .lens import Array, LensCamera
from .paint import Paint, court_paint, curve, measure, still
from .solve import LENSES, fit
from .source import CAMERAS, SIZE, VIDEOS, Clip

# Hand-placed ground points of video_000/clip_000, only to start the search.
MANUAL = VIDEOS / "video_000/clips/clip_000/annotations/manual_court_kp_result.json"
MANUAL_SHA = "4b55bb9a857f55285e2aa2d33163d349d33e1affcd1eee618e9ac1dff6bd6a5b"
FOCAL = (640.0, 1050.0, 1050.0)  # GoPro wide 4:3 at 1080 rows, then linear 16:9
HALF_TURN = (False, False, True)  # cam2 labels run from its own near baseline


def still_path(work: Path, clip: str, camera: str) -> Path:
    return work / "stills" / f"{clip.replace('/', '-')}-{camera}.png"


def load_still(work: Path, clip: str, camera: str) -> np.ndarray:
    image: np.ndarray | None = cv2.imread(str(still_path(work, clip, camera)))
    if image is None:
        raise FileNotFoundError(still_path(work, clip, camera))
    return image


def _save_still(work: Path, task: tuple[str, str, FileRef, int]) -> None:
    clip, camera, video, count = task
    cv2.setNumThreads(1)
    path = still_path(work, clip, camera)
    pending = path.with_suffix(".tmp.png")
    if not cv2.imwrite(str(pending), still(video, count)):
        raise OSError(pending)
    renameat2(pending, path, flags=RENAME_NOREPLACE)


def make_stills(work: Path, clips: Sequence[Clip], workers: int) -> int:
    (work / "stills").mkdir(parents=True, exist_ok=True)
    tasks = [
        (clip.name, camera, video, clip.uv.shape[1])
        for clip in clips
        for camera, video in zip(CAMERAS, clip.media, strict=True)
        if not still_path(work, clip.name, camera).exists()
    ]
    with ProcessPoolExecutor(workers) as pool:
        for _ in pool.map(partial(_save_still, work), tasks):
            pass
    return len(tasks)


def manual_points(root: Path) -> list[tuple[Array, Array]]:
    """Per camera: world and pixel of the 14 hand-placed ground points."""
    doc = decode_json(
        FileRef(root / MANUAL, MANUAL_SHA).verify().read_bytes(), "manual"
    )
    pixels = np.array(doc["keypoints"], np.float64)[:, 0] * SIZE
    world = court_keypoints_3d(STANDARD_COURT_CONFIG)[:NUM_GROUND_COURT_KP].double()
    if pixels.shape != (len(CAMERAS), NUM_GROUND_COURT_KP, 2):
        raise ValueError("Unexpected manual court points")
    return [
        (world.numpy() * ([-1, -1, 1] if turned else [1, 1, 1]), uv)
        for uv, turned in zip(pixels, HALF_TURN, strict=True)
    ]


def rough_cameras(manual: list[tuple[Array, Array]]) -> list[LensCamera]:
    """Pose from the manual points under nominal lenses without distortion terms."""
    cameras = []
    for name, f, model, (world, uv) in zip(CAMERAS, FOCAL, LENSES, manual, strict=True):
        K = np.array([[f, 0, SIZE[0] / 2], [0, f, SIZE[1] / 2], [0, 0, 1]])
        flat = PinholeCamera(name, K, np.eye(3), np.zeros(3))
        ideal = LensCamera(flat, model, (0.0, 0.0)).ideal(uv)
        ok, r, t = cv2.solvePnP(world, ideal, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise ValueError(f"{name}: no pose from the manual points")
        pose = PinholeCamera(name, K, cv2.Rodrigues(r)[0], t.ravel())
        cameras.append(LensCamera(pose, model, (0.0, 0.0)))
    return cameras


def _measure_clip(
    work: Path, cameras: Sequence[LensCamera], radius: float, clip: str
) -> Array:
    cv2.setNumThreads(1)
    images = [load_still(work, clip, camera) for camera in CAMERAS]
    return np.stack(
        [measure(i, c, radius) for i, c in zip(images, cameras, strict=True)]
    )


def measure_paint(
    work: Path,
    clips: Sequence[str],
    cameras: Sequence[LensCamera],
    radius: float,
    workers: int,
) -> Paint:
    curves = [curve(camera) for camera in cameras]
    with ProcessPoolExecutor(workers) as pool:
        offsets = list(pool.map(partial(_measure_clip, work, cameras, radius), clips))
    return Paint(
        np.stack([uv for uv, _ in curves]),
        np.stack([normal for _, normal in curves]),
        dict(zip(clips, offsets, strict=True)),
    )


def observe(root: Path, work: Path, clips: Sequence[Clip], workers: int) -> Paint:
    """Manual points place the first rig; its paint places the final search curves."""
    manual = manual_points(root)
    first = [c for c in clips if c.recording == "video_000"]
    names = [c.name for c in first]
    points = [
        (np.r_[w, w], np.r_[uv, uv], np.repeat(np.eye(2), len(w), 0))
        for w, uv in manual
    ]
    seed, _ = fit(first, {"video_000": points}, rough_cameras(manual))
    paint = measure_paint(work, names, seed.cameras, 14.0, workers)
    rig, _ = fit(first, {"video_000": paint.pool(names)}, seed.cameras)
    return measure_paint(work, [c.name for c in clips], rig.cameras, 8.0, workers)


def save_paint(paint: Paint, path: Path) -> None:
    np.savez(
        path,
        world=court_paint()[0],
        line=court_paint()[1],
        uv=paint.uv,
        normal=paint.normal,
        clips=np.array(list(paint.offset)),
        offset=np.stack(list(paint.offset.values())),
    )


def load_paint(path: Path) -> Paint:
    with np.load(path, allow_pickle=False) as doc:
        if not np.array_equal(doc["world"], court_paint()[0]):
            raise ValueError("Paint was measured on another court")
        offset = dict(zip(doc["clips"].tolist(), doc["offset"], strict=True))
        return Paint(doc["uv"], doc["normal"], offset)
