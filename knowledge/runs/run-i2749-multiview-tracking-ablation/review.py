"""Render the fixed four views with original detector rows and projected 3D poses."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from benchmark import Clip, input_options, inputs_from_args, read_pinned
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.schema.player import COCO17_BONE_LENGTH_EDGES
from src.utils.video.reader import RandomAccessVideoReader

_COLORS = (
    (255, 210, 20),
    (40, 235, 248),
    (200, 80, 255),
    (110, 250, 80),
    (250, 155, 80),
    (50, 120, 255),
    (255, 255, 255),
    (160, 145, 75),
)
_TORSO = [5, 6, 11, 12]


def cameras(clip: Clip) -> tuple[PinholeCamera, ...]:
    alignment = read_pinned(
        clip.observation_store,
        clip.pins["alignment"],
        clip.source_key,
        CameraAlignmentOutput,
    )
    geometry = alignment.geometry
    if geometry is None or geometry.camera_ids != clip.source.camera_ids:
        raise ValueError(f"{clip.name}: no matched camera geometry")
    return tuple(geometry.cameras)


def draw_skeleton(
    image: NDArray[np.uint8],
    uv: NDArray[np.floating],
    valid: NDArray[np.bool_],
    color: tuple[int, int, int],
    *,
    width: int = 1,
) -> None:
    for src, dst in COCO17_BONE_LENGTH_EDGES:
        if valid[src] and valid[dst]:
            xy = np.clip(np.rint(uv[[src, dst]]), -20_000, 20_000).astype(int)
            cv2.line(image, tuple(xy[0]), tuple(xy[1]), color, width, cv2.LINE_AA)


def text(
    image: NDArray[np.uint8],
    label: str,
    x: int,
    y: int,
    color: tuple[int, int, int] = (255, 255, 255),
) -> None:
    pos = int(x), int(y)
    cv2.putText(
        image, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.47, (0, 0, 0), 3, cv2.LINE_AA
    )
    cv2.putText(
        image, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.47, color, 1, cv2.LINE_AA
    )


def crop_bounds(
    box: NDArray[np.floating], width: int, height: int
) -> tuple[int, int, int, int]:
    centre = (box[:2] + box[2:]) / 2
    span = np.maximum(box[2:] - box[:2], 8)
    span = np.maximum(span, np.array([0.65 * span[1], 1.3 * span[0]])) * 1.17
    low = np.maximum(0, np.rint(centre - span / 2)).astype(int)
    high = np.minimum([width, height], np.rint(centre + span / 2)).astype(int)
    if (low >= high).any():
        raise ValueError(f"Invalid projected crop {(low, high)}")
    return int(low[0]), int(low[1]), int(high[0]), int(high[1])


def render(clip: Clip, frames: list[int], output: Path) -> None:
    candidates = clip.candidates()
    views = clip.observations(candidates)
    geometry = cameras(clip)
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        readers = [
            stack.enter_context(RandomAccessVideoReader(path)) for path in clip.videos
        ]
        for frame in sorted(set(frames)):
            if not 0 <= frame < clip.source.num_frames:
                raise ValueError(f"{clip.name}: frame {frame} is outside the source")
            originals = [reader.read(frame) for reader in readers]
            first, end = candidates.frame_offsets[frame : frame + 2]
            overview = [image.copy() for image in originals]
            crops = []
            for index in range(first, end):
                color = _COLORS[(index - first) % len(_COLORS)]
                xy = candidates.positions_m[index, _TORSO][
                    candidates.joint_valid[index, _TORSO]
                ].mean(axis=0)
                tiles: list[NDArray[np.uint8]] = [np.zeros((146, 117, 3), np.uint8)]
                for v, (camera, vis, image) in enumerate(
                    zip(geometry, views, originals, strict=True)
                ):
                    det, pose = vis
                    row = candidates.source_rows[index, v]
                    projected, depth = camera.project(candidates.positions_m[index])
                    valid = depth & candidates.joint_valid[index]
                    if row >= 0:
                        box = det.boxes_xyxy[row]
                        pts = pose.keypoints[row]
                        draw_skeleton(
                            overview[v], pts[:, :2], pts[:, 2] >= 0.15, color, width=2
                        )
                        text(
                            overview[v],
                            f"{index}/{row}",
                            int(box[0]),
                            int(box[1]),
                            color,
                        )
                    else:
                        points = projected[valid]
                        if not len(points):
                            continue
                        box = np.r_[points.min(axis=0), points.max(axis=0)]
                    draw_skeleton(overview[v], projected, valid, (255, 255, 255))
                    iw, ih = clip.source.size
                    if box[2] <= 0 or box[3] <= 0 or box[0] >= iw or box[1] >= ih:
                        tile: NDArray[np.uint8] = np.zeros((146, 222, 3), np.uint8)
                        text(tile, f"{camera.camera_id} out of image", 5, 138)
                        tiles.append(tile)
                        continue
                    left, top, right, bottom = crop_bounds(box, iw, ih)
                    patch = cv2.resize(image[top:bottom, left:right], (110, 126))
                    marked = patch.copy()
                    shift = np.array([left, top])
                    scale = np.array([110 / (right - left), 126 / (bottom - top)])
                    if row >= 0:
                        pts = pose.keypoints[row]
                        draw_skeleton(
                            marked,
                            (pts[:, :2] - shift) * scale,
                            pts[:, 2] >= 0.15,
                            color,
                        )
                    draw_skeleton(
                        marked, (projected - shift) * scale, valid, (255, 255, 255)
                    )
                    tile = np.zeros((146, 222, 3), np.uint8)
                    tile[0:126, :110] = patch
                    tile[0:126, 112:] = marked
                    text(
                        tile,
                        f"{camera.camera_id}  row {row if row >= 0 else '-'}",
                        5,
                        141,
                    )
                    tiles.append(tile)
                if len(tiles) != 5:
                    raise ValueError(
                        "Review requires each of the four calibrated views"
                    )
                text(tiles[0], f"#{index}", 5, 35, color)
                text(tiles[0], f"x {xy[0]:.2f} m", 5, 63)
                text(tiles[0], f"y {xy[1]:.2f} m", 5, 84)
                text(tiles[0], f"z {xy[2]:.2f} m", 5, 105)
                crops.append(np.hstack(tiles))
            for i, image in enumerate(overview):
                text(
                    image, f"{clip.name}  f{frame}  {clip.source.camera_ids[i]}", 16, 40
                )
            tiles = [
                cv2.resize(image, (720, 405), interpolation=cv2.INTER_AREA)
                for image in overview
            ]
            full = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
            for label, image in (
                ("views", full),
                ("candidates", np.vstack(crops) if crops else full),
            ):
                if not cv2.imwrite(
                    str(output / f"f{frame:04d}_{label}.jpg"),
                    image,
                    [cv2.IMWRITE_JPEG_QUALITY, 88],
                ):
                    raise OSError(
                        f"Could not write review image for {clip.name} f{frame}"
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_options(parser)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--frames", nargs="+", type=int, required=True)
    args = parser.parse_args()
    (clip,) = inputs_from_args(args).clips(names=(args.clip,))
    render(clip, args.frames, Path(args.output) / "review" / clip.name)


if __name__ == "__main__":
    main()
