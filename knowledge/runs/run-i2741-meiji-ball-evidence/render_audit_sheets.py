"""Render anonymous source-video audit sheets with the fixed crop and time axes."""

from __future__ import annotations

import argparse
import math
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, TypeAlias, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from src.utils.checksum import dual_sha256
from src.utils.io import load_json, write_json_atomic

Box = tuple[int, int, int, int]
Image: TypeAlias = NDArray[np.uint8]
MARGIN = 48
SCALE = 2
TILE_SIZE = (320, 240)
OFFSETS = (-2, -1, 0, 1, 2)
INK = (32, 223, 255)


def bounds(marks: list[dict[str, Any]], size: tuple[int, int]) -> Box:
    x, y = zip(*(mark["xy_px"] for mark in marks), strict=True)
    return (
        max(0, math.floor(min(x)) - MARGIN),
        max(0, math.floor(min(y)) - MARGIN),
        min(size[0], math.ceil(max(x)) + MARGIN + 1),
        min(size[1], math.ceil(max(y)) + MARGIN + 1),
    )


def tile_groups(
    marks: list[dict[str, Any]], size: tuple[int, int],
) -> list[tuple[Box, list[dict[str, Any]]]]:
    groups = [[mark] for mark in marks]
    while True:
        merge = None
        for i, left in enumerate(groups):
            for j in range(i + 1, len(groups)):
                x0, y0, x1, y1 = bounds(left + groups[j], size)
                width, height = x1 - x0, y1 - y0
                if width <= TILE_SIZE[0] and height <= TILE_SIZE[1]:
                    candidate = width * height, i, j
                    if merge is None or candidate < merge:
                        merge = candidate
        if merge is None:
            break
        _, i, j = merge
        groups[i].extend(groups.pop(j))
    return [(bounds(group, size), group) for group in groups]


def put_text(image: Image, value: str, position: tuple[int, int], *, scale: float = 0.55) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, value, position, font, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, value, position, font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def zoom(frame: Image, tile: Box) -> Image:
    x0, y0, x1, y1 = tile
    return cast(Image, cv2.resize(frame[y0:y1, x0:x1], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST))


def marked_zoom(frame: Image, tile: Box, marks: list[dict[str, Any]]) -> Image:
    image = zoom(frame, tile)
    centers = [(round(SCALE * (x - tile[0])), round(SCALE * (y - tile[1])))
               for x, y in (mark["xy_px"] for mark in marks)]
    height, width = image.shape[:2]
    used: list[tuple[int, int]] = []
    for (x, y), mark in zip(centers, marks, strict=True):
        cv2.circle(image, (x, y), 12, INK, 1, cv2.LINE_AA)
        options = [
            (x + dx, y + dy)
            for distance in (20, 35, 53, 73)
            for dx, dy in ((distance, -distance), (-distance, -distance),
                           (distance, distance), (-distance, distance),
                           (0, -distance), (0, distance))
            if 10 <= x + dx < width - 10 and 10 <= y + dy < height - 10
        ]
        occupied = centers + used
        tx, ty = (
            max(options, key=lambda point: min(math.dist(point, other) for other in occupied))
            if options else (max(10, x), max(10, y))
        )
        used.append((tx, ty))
        distance = math.hypot(tx - x, ty - y)
        start = (round(x + (tx - x) * 12 / distance), round(y + (ty - y) * 12 / distance)) if distance > 12 else (tx, ty)
        cv2.line(image, start, (tx, ty), INK, 1, cv2.LINE_AA)
        put_text(image, mark["label"], (tx - 5, ty + 5), scale=0.65)
    return image


def panel(canvas: Image, image: Image | None, label: str, x: int, y: int) -> None:
    put_text(canvas, label, (x + 5, y + 17))
    if image is not None:
        height, width = image.shape[:2]
        canvas[y + 24:y + 24 + height, x:x + width] = image


def overview(frames: dict[int, Image], case_id: str, boxes: list[Box]) -> Image:
    cell_w, cell_h = 480, 270
    canvas: Image = np.full((2 * (cell_h + 24), 3 * cell_w, 3), 28, dtype=np.uint8)
    for index, offset in enumerate((0, -2, -1, 1, 2)):
        frame = frames.get(offset)
        label = f"{case_id}  t=0" if offset == 0 else f"t={offset:+d}"
        thumbnail = None
        if frame is not None:
            thumbnail = cv2.resize(frame, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
            if offset == 0:
                height, width = frame.shape[:2]
                for tile, (x0, y0, x1, y1) in enumerate(boxes, 1):
                    start = (round(cell_w * x0 / width), round(cell_h * y0 / height))
                    end = (round(cell_w * x1 / width), round(cell_h * y1 / height))
                    cv2.rectangle(thumbnail, start, end, INK, 1)
                    put_text(thumbnail, str(tile), (start[0] + 3, start[1] + 14))
        panel(canvas, thumbnail, label if frame is not None else f"{label} missing",
              (index % 3) * cell_w, (index // 3) * (cell_h + 24))
    return canvas


def tile_sheet(frames: dict[int, Image], box: Box, marks: list[dict[str, Any]]) -> Image:
    x0, y0, x1, y1 = box
    cell_w, cell_h = SCALE * (x1 - x0), SCALE * (y1 - y0)
    canvas: Image = np.full((2 * (cell_h + 24), 3 * cell_w, 3), 28, dtype=np.uint8)
    for index, offset in enumerate((-2, -1, 0, 1, 2, 0)):
        frame = frames.get(offset)
        label = f"t={offset:+d}" if offset else ("t=0 marks" if index == 5 else "t=0")
        image = None
        if frame is not None:
            image = marked_zoom(frame, box, marks) if index == 5 else zoom(frame, box)
        panel(canvas, image, label if frame is not None else f"{label} missing",
              (index % 3) * cell_w, (index // 3) * (cell_h + 24))
    return canvas


def read_context(
    video: cv2.VideoCapture, center: int, count: int, size: tuple[int, int],
) -> dict[int, Image]:
    first, end = max(0, center - 2), min(count, center + 3)
    if not video.set(cv2.CAP_PROP_POS_FRAMES, first):
        raise ValueError(f"Video rejected the seek to frame {first}")
    frames = {}
    for index in range(first, end):
        ok, image = video.read()
        if not ok or image.shape[:2][::-1] != size or video.get(cv2.CAP_PROP_POS_FRAMES) != index + 1:
            raise ValueError(f"Video frame {index} did not match the pinned source axis")
        frames[index - center] = image
    return frames


def save_png(root: Path, name: str, image: Image) -> dict[str, str]:
    path = root / name
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"Could not write {path}")
    return {"path": name, "sha256": dual_sha256(path)}


def render(manifest_path: Path, render_path: Path, output: Path) -> None:
    cases = load_json(render_path)
    clips = load_json(manifest_path)["clips"]
    if len(cases) != 600 or len({case["case_id"] for case in cases}) != 600:
        raise ValueError("Expected all 600 unique preregistered cases")
    by_video = defaultdict(list)
    for case in cases:
        by_video[case["clip_id"], case["camera"]].append(case)
    receipts = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(prefix=".audit-sheets-", dir=output.parent) as temp:
        staging = Path(temp)
        for (clip_id, camera), rows in sorted(by_video.items()):
            media = clips[clip_id]["media"][camera]
            path = Path(media["path"])
            if dual_sha256(path) != media["sha256"]:
                raise ValueError(f"Source video checksum mismatch: {clip_id}/{camera}")
            size = tuple(media["size_wh"])
            capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
            try:
                if not capture.isOpened() or capture.get(cv2.CAP_PROP_FRAME_COUNT) != media["frames"]:
                    raise ValueError(f"Source video frame count mismatch: {clip_id}/{camera}")
                for row in sorted(rows, key=lambda case: case["frame"]):
                    case_id, frame, marks = row["case_id"], row["frame"], row["marks"]
                    if (not re.fullmatch(r"[a-f0-9]{16}", case_id)
                            or type(frame) is not int or not 0 <= frame < media["frames"]
                            or not 1 <= len(marks) <= 9
                            or [mark["label"] for mark in marks] != list("ABCDEFGHI"[:len(marks)])
                            or any(not (0 <= x < size[0] and 0 <= y < size[1])
                                   for x, y in (mark["xy_px"] for mark in marks))):
                        raise ValueError(f"Invalid anonymous audit case: {case_id}")
                    frames = read_context(capture, frame, media["frames"], size)
                    tiles = tile_groups(marks, size)
                    receipts[case_id] = {
                        "size_wh": size,
                        "missing_offsets": sorted(set(OFFSETS) - frames.keys()),
                        "overview": save_png(staging, f"{case_id}-overview.png",
                                             overview(frames, case_id, [box for box, _ in tiles])),
                        "tiles": [
                            {**save_png(staging, f"{case_id}-tile-{index}.png", tile_sheet(frames, box, group)),
                             "box_xyxy_half_open": box, "scale": SCALE,
                             "marks": [mark["label"] for mark in group]}
                            for index, (box, group) in enumerate(tiles, 1)
                        ],
                    }
            finally:
                capture.release()
        write_json_atomic(staging / "sheets.json", {
            "render_input_sha256": dual_sha256(render_path),
            "input_manifest_sha256": dual_sha256(manifest_path),
            "cases": receipts,
        })
        staging.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--render-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.input_manifest, args.render_input, args.output)


if __name__ == "__main__":
    main()
