"""Walking players and cameras that fire at different fractions of a frame.

Two players and three cameras, or four of each, or one player against two.
"""

from pathlib import Path

import numpy as np

from src.tasks.mono_scene_fm.multiview.players import Views
from src.tasks.mono_scene_fm.multiview.pose_scores import VITPOSE_H
from src.tasks.mono_scene_fm.multiview.rectify import level
from src.tasks.mono_scene_fm.multiview.source import FPS
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.utils.geometry.triangulation import PinholeCamera

FRAMES = 60
DELAY = np.array([0.0, 1.4, -0.3])  # own frame minus the frame of cam0
DELAYS = np.r_[DELAY, 0.6]  # of four cameras
# COCO17 of a standing person: x across, z up.
SHAPE = np.array(
    [[0, 1.60], [0.03, 1.63], [-0.03, 1.63], [0.07, 1.60], [-0.07, 1.60],
     [0.18, 1.40], [-0.18, 1.40], [0.24, 1.12], [-0.24, 1.12], [0.26, 0.88],
     [-0.26, 0.88], [0.11, 0.90], [-0.11, 0.90], [0.12, 0.48], [-0.12, 0.48],
     [0.13, 0.10], [-0.13, 0.10]]
)  # fmt: skip


def cameras(count: int = 3) -> tuple[PinholeCamera, ...]:
    result = []
    for name, centre, turn, focal in (
        ("cam0", (8.7, -18.6, 2.8), (-31.5, 9), 1000),
        ("cam1", (-6.9, -18.6, 2.9), (21, 8), 1050),
        ("cam2", (0.5, 19.2, 2.7), (180, 6), 1050),
        ("cam3", (-7.5, 18.9, 2.6), (158, 7), 1040),
    )[:count]:
        R = level(*turn)
        K = np.array([[focal, 0, 960], [0, focal, 540], [0, 0, 1.0]])
        result.append(PinholeCamera(name, K, R, -R @ np.array(centre)))
    return tuple(result)


def joints(time: np.ndarray, speed: float = 5.0, players: int = 2) -> np.ndarray:
    """[time, player, 17, 3]. ``speed`` in m/s along X, in opposite directions.

    The partners of the first two players stay closer to the net.
    """
    walked = speed * np.asarray(time)[:, None] / FPS
    xyz = np.zeros((len(time), players, 17, 3))
    xyz[..., 0] = SHAPE[:, 0]
    xyz[..., 2] = SHAPE[:, 1]
    xyz[:, 0, :, 0] += walked - 2.5
    xyz[:, 1, :, 0] += 2.0 - walked
    xyz[:, 0, :, 1], xyz[:, 1, :, 1] = -12.0, 11.5
    if players == 4:
        xyz[:, 2, :, 0] += 3.0 - walked / 4
        xyz[:, 3, :, 0] += walked / 4 - 3.0
        xyz[:, 2, :, 1], xyz[:, 3, :, 1] = -6.0, 5.5
    return xyz


def observations(
    missing: tuple[int, int],
    *,
    alone: bool = False,
    frames: int = FRAMES,
    speed: float = 5.0,
    count: int = 3,
    repeat: tuple[int, int] = (-1, -1),
    who: tuple[int, ...] | None = None,
) -> Views:
    """The players change places in the lists. One detection of player 0 is missing.

    ``alone`` leaves the others out. Four players play before ``count`` 4 cameras.
    ``repeat`` is a view and an own frame that shows the picture before it once more.
    ``who`` names other players of :func:`joints`: (0, 1, 3) is one against two.
    """
    detections, poses, views = [], [], cameras(count)
    who = who or tuple(range(4 if count == 4 else 2))
    everybody = len(who)
    for v, camera in enumerate(views):
        time = np.arange(frames)
        if v == repeat[0]:
            time = time - (time >= repeat[1])
        found = joints(time - DELAYS[v], speed, 4)[:, who]
        uv, front = camera.project(found.reshape(-1, 3))
        assert front.all()
        uv = uv.reshape(frames, everybody, 17, 2)
        boxes, points, counts = [], [], []
        for t in range(frames):
            people = [0] if alone else np.roll(range(everybody), t).tolist()
            if (v, t) == missing:
                people.remove(0)
            counts.append(len(people))
            for p in people:
                low, high = uv[t, p].min(0) - 8, uv[t, p].max(0) + 8
                boxes.append([*low, *high])
                points.append(np.c_[uv[t, p], np.full(17, 0.9)])
        offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
        rows = np.arange(len(boxes))
        table = np.array(boxes, np.float32)
        score: np.ndarray = np.full(len(boxes), 0.9, np.float32)
        detections.append(
            PersonDetectionOutput(camera.camera_id, offsets, table, score, rows)
        )
        poses.append(
            PersonPoseFeaturesOutput(
                camera.camera_id,
                offsets,
                rows,
                np.array(points, np.float32),
                VITPOSE_H,
                "2" * 64,
            )
        )
    source = ClipSource(
        "video_001-clip_000",
        tuple(
            SourceVideo(name, Path(f"{name}.mp4"), "0" * 64, frames, FPS, 1920, 1080)
            for name in (c.camera_id for c in views)
        ),
    )
    return Views(source, views, tuple(detections), tuple(poses))
