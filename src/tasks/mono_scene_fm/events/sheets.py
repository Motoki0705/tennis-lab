"""Strips of the videos around a contact, for an AI that looks at the pictures.

The sheets show the pictures alone. What the lists or the rules say about a contact is not
drawn, and players carry letters in an order that is drawn anew for every shot.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import FileRef

from ..allmatch.inputs import AllMatchInputs
from ..features.inputs import Row
from ..generate_dataset.inputs import IMAGE_SIZE

Picture: TypeAlias = NDArray[np.uint8]
Vector: TypeAlias = NDArray[np.float64]
FILMED = np.array([1920, 1080])
TIMING = (-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 7)  # frames of cam0 as filmed
AFTER = (0, 1, 2, 4, 6, 7)
WHITE, YELLOW = (255, 255, 255), (0, 255, 255)


@dataclass(frozen=True)
class Task:
    tag: str
    clip: str
    frame: int  # of cam0 as filmed


class Scene:
    """The adopted 3D of a clip and its videos. Frames are those of cam0."""

    def __init__(
        self, inputs: AllMatchInputs, teacher: Path, media: dict[str, str], row: Row
    ):
        native = teacher / "native" / row["match"]
        name = f"{row['clip']}.npz"
        with np.load(native / "support" / name) as z:
            self.ball, self.direct = z["xyz"].astype(np.float64), z["direct"]
            self.observed = z["observed"]
        with np.load(native / "balls" / name) as z:
            self.clock: Vector = z["view_frame"][0]
        with np.load(native / "placed" / name) as z:
            self.players, self.placed = z["position"], z["position_valid"]
        self.rows = [r for r in inputs.rows if r["clip"] == row["clip"]]
        self.cameras = [inputs.read(r) for r in self.rows]
        self.videos = [media[r["file"]] for r in self.rows]
        for r, video in zip(self.rows, self.videos, strict=True):
            FileRef(Path(video), r["media_sha256"]).verify()

    def ball_at(self, frame: float) -> Vector:
        seen = np.flatnonzero(self.direct)
        return np.array([np.interp(frame, seen, self.ball[seen, k]) for k in range(3)])

    def project(self, view: int, point: Vector) -> tuple[Vector, float]:
        """The pixel as filmed, and the metres that one pixel covers there."""
        c = self.cameras[view]
        turned = point * (-1, -1, 1) if c["half_turn"] else point
        p = c["K"] @ (c["R"] @ turned + c["t"])
        scale = np.array(IMAGE_SIZE) / FILMED
        return (p[:2] / p[2] + 0.5) / scale - 0.5, p[2] / c["K"][0, 0] * scale[0]

    def views(self, frame: int, point: Vector) -> list[int]:
        """Where the ball was seen first, then where it is larger."""
        near = self.observed[:, max(0, frame - 4) : frame + 5].sum(1)
        found = []
        for view in range(len(self.rows)):
            (u, v), metres = self.project(view, point)
            if metres > 0 and 0 < u < FILMED[0] and 0 < v < FILMED[1]:
                found.append((near[view] < 3, metres, view))
        return [view for *_, view in sorted(found)]

    def frames(
        self, view: int, frame: int, offsets: Iterable[int]
    ) -> list[tuple[float, Picture | None]]:
        """The nearest picture of each offset, with its own time after ``frame``."""
        clock = self.clock[view]
        steps = np.arange(len(clock))
        wanted = []
        for offset in offsets:
            at = np.interp(frame + offset, steps, clock)
            index = int(round(at))
            inside = 0 <= frame + offset < len(clock) and index >= 0
            wanted.append((offset + index - at, index if inside else -1))
        chosen = {index for _, index in wanted if index >= 0}
        found: dict[int, Picture] = {}
        video = cv2.VideoCapture(self.videos[view])
        if chosen:
            video.set(cv2.CAP_PROP_POS_FRAMES, min(chosen))
            for index in range(min(chosen), max(chosen) + 1):
                read, picture = video.read()
                if read and index in chosen:
                    found[index] = picture
        video.release()
        return [(float(late), found.get(index)) for late, index in wanted]


def crop(picture: Picture | None, centre: Vector, pixels: float, size: int) -> Picture:
    if picture is None:
        return np.zeros((size, size, 3), np.uint8)
    scale = size / pixels
    move = np.array([[scale, 0, size / 2 - centre[0] * scale]])
    move = np.vstack([move, [0, scale, size / 2 - centre[1] * scale]])
    result: Picture = cv2.warpAffine(
        picture,
        move,
        (size, size),
        flags=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
    )
    return result


def write(
    picture: Picture, text: str, at: tuple[int, int], colour: tuple[int, ...]
) -> None:
    cv2.putText(picture, text, at, 0, 0.42, (0, 0, 0), 3)
    cv2.putText(picture, text, at, 0, 0.42, colour, 1)


def title(text: str, width: int) -> Picture:
    line: Picture = np.zeros((18, width, 3), np.uint8)
    write(line, text, (4, 13), WHITE)
    return line


def timing_strip(
    scene: Scene,
    task: Task,
    offsets: Sequence[int] = TIMING,
    *,
    views: Sequence[int] | None = None,
    metres: float = 1.7,
    size: int = 130,
) -> Picture:
    """Two cameras, one row each. A tile names its time after the frame of the task."""
    point = scene.ball_at(task.frame)
    chosen = list(views or scene.views(task.frame, point)[:2])
    rows = []
    for view in chosen:
        centre, scale = scene.project(view, point)
        tiles = []
        for late, picture in scene.frames(view, task.frame, offsets):
            tile = crop(picture, centre, metres / scale, size)
            write(tile, f"{late:+.1f}", (2, 12), YELLOW)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    while len(rows) < 2:
        rows.append(np.zeros((size, size * len(offsets), 3), np.uint8))
    names = "+".join(scene.rows[v]["camera"] for v in chosen)
    text = f"{task.tag}  {task.clip} f{task.frame} {names}"
    return np.vstack([title(text, size * len(offsets)), *rows])


def letters(seed: str, players: int) -> list[str]:
    """The letter of each player. It says nothing about the player's place in the lists."""
    names = list("PQRS"[:players])
    random.Random(seed).shuffle(names)
    return names


def hitter_strip(
    scene: Scene,
    task: Task,
    *,
    views: Sequence[int] | None = None,
    metres: float = 3.6,
    size: int = 300,
) -> Picture:
    """All players at the contact, then the ball at three times, then another camera."""
    point = scene.ball_at(task.frame)
    seen = list(views or scene.views(task.frame, point)[:2])
    first, second = seen[0], seen[-1]
    names = letters(task.tag + task.clip, len(scene.players))
    frame = task.frame

    def tile(view: int, late: float, picture: Picture | None, wide: bool) -> Picture:
        centre, scale = scene.project(view, point)
        pixels = metres / scale
        if wide:
            centre, pixels = FILMED / 2 - 0.5, float(FILMED[0])
        result = crop(picture, centre, pixels, size)
        # The picture shows this time, so the letters stand where the players are then.
        at = int(np.clip(round(frame + late), 0, scene.players.shape[1] - 1))
        for name, player, placed in zip(
            names, scene.players, scene.placed, strict=True
        ):
            if placed[at]:
                # Above the head of a standing player.
                (u, v), _ = scene.project(view, player[at] * (1, 1, 0) + (0, 0, 2.0))
                x, y = (np.array([u, v]) - centre) * size / pixels + size / 2
                if 0 <= x < size and -40 <= y < size:
                    write(result, name, (int(x) - 4, max(24, int(y))), WHITE)
        write(result, f"{late:+.1f}", (2, 12), YELLOW)
        return result

    early, now, after = scene.frames(first, frame, (-8, 0, 8))
    other = scene.frames(second, frame, (0,))[0]
    tiles = [
        tile(first, *now, True),
        tile(first, *early, False),
        tile(first, *now, False),
        tile(first, *after, False),
        tile(second, *other, False),
    ]
    text = f"{task.tag}  {scene.rows[first]['camera']}+{scene.rows[second]['camera']}"
    return np.vstack([title(text, size * len(tiles)), np.hstack(tiles)])


def media_of(teacher: Path, digest: str) -> dict[str, str]:
    """The video of every view, as the adopted labels name it."""
    doc = FileRef(teacher / "teacher/manifest.json", digest).read_json()
    return {r["file"]: r["media"] for r in doc["examples"]}


def save(strips: Sequence[Picture], path: Path) -> None:
    width = max(s.shape[1] for s in strips)
    padded = [np.pad(s, ((0, 0), (0, width - s.shape[1]), (0, 0))) for s in strips]
    if not cv2.imwrite(str(path), np.vstack(padded), [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f"{path}: not written")


def read_tasks(path: Path) -> list[Task]:
    return [Task(**json.loads(line)) for line in path.read_text().splitlines()]
