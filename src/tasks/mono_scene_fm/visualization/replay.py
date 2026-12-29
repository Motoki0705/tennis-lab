"""Synchronized 30 Hz RGB overlay and orthographic court replays."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from src.utils.schema.court import (
    COURT_SKELETON,
    STANDARD_COURT_CONFIG,
    court_keypoints_3d,
)
from src.utils.schema.player import SMPLH_SKELETON
from src.utils.video.writer import VideoWriter

from ..evaluation.body import Motion
from ..evaluation.metrics import correspondence, present_slots
from ..training.data import Example

Color = tuple[int, int, int]
TRUTH = (73, 232, 215)
PRED = (255, 162, 71)
INK = (15, 26, 43)
WHITE = (230, 239, 248)
Project = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def label(image: np.ndarray, text: str, x: int, y: int, color: Color = WHITE) -> None:
    cv2.putText(
        image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA
    )


def court_view(side: bool) -> Project:
    def project(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u: np.ndarray = 576 + 30 * points[..., 1]
        v: np.ndarray = 790 - 30 * points[..., 2] if side else 300 + 30 * points[..., 0]
        inside = (v >= 565) & (v < 836) if side else (v >= 50) & (v < 540)
        return np.stack((u, v), -1), inside

    return project


def court_background() -> np.ndarray:
    frame: np.ndarray = np.full((844, 1152, 3), INK, np.uint8)
    frame[50:540] = (24, 62, 72)
    frame[565:836] = (24, 45, 65)
    court = court_keypoints_3d(STANDARD_COURT_CONFIG).numpy()
    for side in (False, True):
        points = np.rint(court_view(side)(court)[0]).astype(int)
        for a, b in COURT_SKELETON:
            cv2.line(
                frame,
                tuple(points[a]),
                tuple(points[b]),
                (141, 171, 191),
                2,
                cv2.LINE_AA,
            )
    for z in (2, 4, 6):
        y = 790 - 30 * z
        cv2.line(frame, (60, y), (1120, y), (54, 74, 93), 1)
        label(frame, f"{z}m", 16, y + 5)
    label(frame, "TOP    Y right / X down", 18, 77)
    label(frame, "SIDE   Y right / Z up", 18, 591)
    return frame


def draw(
    image: np.ndarray,
    motion: Motion,
    index: int,
    project: Project,
    color: Color,
    valid: np.ndarray,
    active: np.ndarray,
    *,
    far_color: Color | None = None,
    ball_color: Color | None = None,
) -> None:
    joints = motion.pelvis[index, :, None, :] + motion.relative[index]
    xy, front = project(joints)
    # Clipping protects OpenCV's int coordinates near the camera plane.
    points = np.rint(xy.clip(-1e6, 1e6)).astype(np.int32)
    near = color
    for player in np.flatnonzero(valid[index]):
        color = far_color if player >= 2 and far_color is not None else near
        pose = points[player]
        for a, b in SMPLH_SKELETON:
            if front[player, a] and front[player, b]:
                cv2.line(image, tuple(pose[a]), tuple(pose[b]), color, 2, cv2.LINE_AA)
        for joint in pose[front[player]]:
            cv2.circle(image, tuple(joint), 2, color, -1, cv2.LINE_AA)
        if front[player, 0]:
            center = tuple(pose[0])
            cv2.circle(image, center, 5, INK, -1, cv2.LINE_AA)
            cv2.circle(image, center, 4, color, -1, cv2.LINE_AA)
            label(
                image, str(player + 1), int(pose[0, 0]) + 6, int(pose[0, 1]) - 5, color
            )

    color = ball_color or near
    trail = slice(max(0, index - 7), index + 1)
    xy, front = project(motion.ball[trail])
    keep = front & active[trail]
    balls = np.rint(xy.clip(-1e6, 1e6)).astype(np.int32)
    for j in range(1, len(keep)):
        if keep[j] and keep[j - 1]:
            cv2.line(image, tuple(balls[j - 1]), tuple(balls[j]), color, 1, cv2.LINE_AA)
    if keep[-1]:
        point = tuple(balls[-1])
        cv2.circle(image, point, 7, INK, 2, cv2.LINE_AA)
        cv2.circle(image, point, 6, color, 2, cv2.LINE_AA)


def replay(
    example: Example, rgb: np.ndarray, truth: Motion, prediction: Motion, output: Path
) -> None:
    if rgb.shape != (example.frames, 448, 768, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected all RGB input frames at 768x448")
    active = example.teacher["ball_weight"].astype(bool)
    valid = example.teacher["player_smpl_valid"]
    order, _ = correspondence(
        prediction.pelvis, truth.pelvis, valid, present_slots(example)
    )
    pred = prediction.ordered(order)
    camera = example.camera()
    template = court_background()
    with (
        VideoWriter(output / "input.mp4", fps=30) as overlay,
        VideoWriter(output / "court.mp4", fps=30) as court,
    ):
        for i, frame in enumerate(rgb):
            image: np.ndarray = np.full((498, 768, 3), INK, dtype=np.uint8)
            image[50:] = frame
            field = template.copy()
            for view in (image, field):
                label(
                    view,
                    f"{example.name}   {i / 30:05.2f}s   {i + 1}/{example.frames}",
                    16,
                    31,
                )
                label(view, "Teacher", 441, 31, TRUTH)
                label(view, "FM seed 0", 538, 31, PRED)
                if not active[i]:
                    label(view, "Ball off", 666, 31)
            for motion, color in ((truth, TRUTH), (pred, PRED)):
                draw(image[50:], motion, i, camera.project, color, valid, active)
                for side in (False, True):
                    draw(field, motion, i, court_view(side), color, valid, active)
            overlay.write_frame(image)
            court.write_frame(field)
