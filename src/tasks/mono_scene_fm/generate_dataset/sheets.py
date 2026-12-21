"""Decode contiguous source frames for human/AI toss inspection."""

from __future__ import annotations

from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.io import save_json

from .dataset import Inputs, provenance, publish
from .inputs import SOURCE_SIZE, STEP, TIME_BASE
from .source import Match
from .tasks import TASKS

COLS, ROWS = 5, 5
WIDTH, HEIGHT = 240, 300
CAPTION = 24


def source_frames(
    path: Path, first_pts: int, start: int, end: int
) -> Iterator[tuple[int, av.VideoFrame]]:
    with av.open(str(path)) as container:
        (stream,) = container.streams.video
        stream.thread_count = 2
        if stream.time_base is None or stream.time_base * TIME_BASE != 1:
            raise ValueError(f"Unexpected video time base: {path}")
        container.seek(first_pts + start * STEP, stream=stream, backward=True)
        expected = start
        for frame in container.decode(stream):
            if frame.pts is None or (frame.pts - first_pts) % STEP:
                raise ValueError(f"Invalid display PTS in {path}")
            number = (frame.pts - first_pts) // STEP
            if number < start:
                continue
            if number != expected:
                raise ValueError(f"{path}: expected f{expected}, got f{number}")
            yield number, frame
            if number == end:
                return
            expected += 1
    raise ValueError(f"{path}: missing frame {expected}")


def _tiles(
    path: Path, first_pts: int, start: int, end: int, box: list[int]
) -> Iterator[tuple[int, NDArray[np.uint8]]]:
    x, y, width, height = box
    if not (
        0 <= x < x + width <= SOURCE_SIZE[0]
        and 0 <= y < y + height <= SOURCE_SIZE[1]
        and 5 * width == 4 * height
    ):
        raise ValueError(f"Invalid server crop {box}")
    for number, frame in source_frames(path, first_pts, start, end):
        crop = frame.to_ndarray(format="bgr24")[y : y + height, x : x + width]
        tile: NDArray[np.uint8] = np.zeros((HEIGHT + CAPTION, WIDTH, 3), np.uint8)
        tile[CAPTION:] = cv2.resize(crop, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        cv2.putText(
            tile,
            f"f{number}",
            (6, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        yield number, tile


def _sheets(
    directory: Path, tiles: Iterator[tuple[int, NDArray[np.uint8]]]
) -> list[dict[str, Any]]:
    directory.mkdir()
    sheet: NDArray[np.uint8] = np.zeros(
        (ROWS * (HEIGHT + CAPTION), COLS * WIDTH, 3), np.uint8
    )
    pages = []
    used = 0
    first = 0

    def write() -> None:
        rows = (used + COLS - 1) // COLS
        page = directory / f"{first:04d}-{first + used - 1:04d}.jpg"
        if not cv2.imwrite(
            str(page),
            sheet[: rows * (HEIGHT + CAPTION)],
            [cv2.IMWRITE_JPEG_QUALITY, 94],
        ):
            raise OSError(f"Could not write {page}")
        pages.append(
            dict(
                file=f"{directory.name}/{page.name}",
                start=first,
                frames=used,
                sha256=file_sha256(page),
            )
        )

    for number, tile in tiles:
        if not used:
            sheet.fill(0)
            first = number
        row, col = divmod(used, COLS)
        y, x = row * (HEIGHT + CAPTION), col * WIDTH
        sheet[y : y + HEIGHT + CAPTION, x : x + WIDTH] = tile
        used += 1
        if used == ROWS * COLS:
            write()
            used = 0
    if used:
        write()
    return pages


def render_tasks(
    match: Match, dataset: Path, inputs: Inputs, destination: Path
) -> dict[str, int]:
    path = dataset / TASKS
    raw = path.read_bytes()
    document = json_object(raw, TASKS)
    tasks = document["tasks"]
    if (
        document["schema_version"] != 1
        or document["version"] != dataset.name
        or document["inputs_sha256"] != inputs.sha256
        or len(tasks) != document["tasks_count"]
        or {t["clip"] for t in tasks} != set(match.selected)
    ):
        raise ValueError("Tasks disagree with selected clips or inputs")
    rows = []
    with publish(destination) as directory:
        for task in tasks:
            clip = match.clip(task["clip"])
            camera = task["camera"]
            table = inputs.load(clip, camera)
            start, end = task["start_frame"], task["serve_frame"]
            if not (0 <= end < clip.count and start == max(0, end - 120)):
                raise ValueError(f"{clip.name}: invalid annotation window")
            name = f"{clip.name}-r{task['run']:02d}-{camera}"
            media = clip.video(camera).verify()
            tiles = _tiles(media, int(table["pts"][0]), start, end, task["crop_xywh"])
            pages = _sheets(directory / name, tiles)
            rows.append(
                dict(
                    clip=clip.name,
                    serve_id=task["serve_id"],
                    camera=camera,
                    pages=pages,
                )
            )
        summary = dict(
            tasks=len(rows),
            sheets=sum(len(r["pages"]) for r in rows),
            frames=sum(p["frames"] for r in rows for p in r["pages"]),
        )
        save_json(
            {
                **provenance(dataset.name),
                "tasks_sha256": sha256(raw).hexdigest(),
                "counts": summary,
                "sheets": rows,
            },
            directory / "manifest.json",
        )
    return summary
