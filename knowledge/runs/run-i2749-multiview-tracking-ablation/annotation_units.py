"""Prepare reviewable sequences of source detections with the 3D tracker hidden."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from benchmark import (
    DEV,
    DIAGNOSIS,
    TEST,
    Clip,
    input_options,
    inputs_from_args,
    read_json,
    write_json,
)
from numpy.typing import NDArray
from review import crop_bounds, draw_skeleton, text

from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)
from src.utils.video.reader import RandomAccessVideoReader

_MAX_DELTA = 3
_TORSO = [5, 6, 11, 12]


def image_tracks(
    det: PersonDetectionOutput, pose: PersonPoseFeaturesOutput
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Propose single-view segments from mutual, unambiguous local box/pose matches."""
    offsets = det.frame_offsets
    count = int(offsets[-1])
    frames: NDArray[np.int64] = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    result: NDArray[np.int64] = np.full(count, -1, dtype=np.int64)
    box = det.boxes_xyxy.astype(np.float64)
    torso = pose.keypoints[:, _TORSO]
    centre = (box[:, :2] + box[:, 2:]) / 2
    height = np.maximum(12, box[:, 3] - box[:, 1])
    area = np.prod(np.maximum(box[:, 2:] - box[:, :2], 0), axis=1)
    endpoints: NDArray[np.int64] = np.empty(0, dtype=np.int64)
    for frame in range(len(offsets) - 1):
        new: NDArray[np.int64] = np.arange(
            offsets[frame], offsets[frame + 1], dtype=np.int64
        )
        endpoints = endpoints[frames[endpoints] >= frame - _MAX_DELTA]
        if len(endpoints) and len(new):
            left, right = endpoints[:, None], new[None, :]
            scale = (height[left] + height[right]) / 2
            delta = frame - frames[left]
            displacement = np.linalg.norm(centre[left] - centre[right], axis=2) / scale
            intersection = np.maximum(
                0,
                np.minimum(box[left, 2:], box[right, 2:])
                - np.maximum(box[left, :2], box[right, :2]),
            ).prod(axis=2)
            iou = intersection / np.maximum(1, area[left] + area[right] - intersection)
            common = (torso[left, :, 2] >= 0.2) & (torso[right, :, 2] >= 0.2)
            joint_shift = np.linalg.norm(
                torso[left, :, :2] - torso[right, :, :2], axis=3
            )
            joint_error = (
                (joint_shift * common).sum(axis=2)
                / np.maximum(1, common.sum(axis=2))
                / scale
            )
            cost = 0.65 * displacement + 0.25 * (1 - iou) + 0.10 * joint_error
            cost[
                (cost > 0.10 + 0.07 * delta) | (iou < 0.38) | (displacement > 0.16)
            ] = np.inf
            best_new = np.argmin(cost, axis=1)
            best_old = np.argmin(cost, axis=0)
            used = []
            for i, j in enumerate(best_new):
                value = cost[i, j]
                if i != best_old[j] or not np.isfinite(value):
                    continue
                alternative = min(
                    cost[i, :j].min(initial=np.inf),
                    cost[i, j + 1 :].min(initial=np.inf),
                    cost[:i, j].min(initial=np.inf),
                    cost[i + 1 :, j].min(initial=np.inf),
                )
                if alternative - value < 0.035:
                    continue
                used.append(i)
                result[new[j]] = result[endpoints[i]]
            endpoints = np.delete(endpoints, used)
        fresh = new[result[new] < 0]
        result[fresh] = fresh
        endpoints = np.r_[endpoints, new]
    return result, frames


def sheets(
    clip: Clip,
    view: int,
    spans: dict[int, list[int]],
    seeks: NDArray[np.int64],
    frames: NDArray[np.int64],
    det: PersonDetectionOutput,
    pose: PersonPoseFeaturesOutput,
    output: Path,
) -> None:
    """Render unlabeled, time-ordered crops and mark the measured 2D body."""
    w, h = clip.source.size
    tile_width, tile_height = 79, 111
    # Pick deterministic samples across each interval, plus every sample for
    # the shortest segments. Render each unique frame once per camera.
    sample: dict[int, NDArray[np.int64]] = {}
    for chain, rows in spans.items():
        length = len(rows)
        pick = np.unique(
            np.r_[
                np.linspace(0, length - 1, min(length, 5), dtype=int),
                np.searchsorted(frames[rows], seeks).clip(0, length - 1),
            ]
        )
        sample[chain] = np.array(rows, dtype=np.int64)[pick]
    needed = sorted(set().union(*(set(arr.tolist()) for arr in sample.values())))
    crops = {}
    with RandomAccessVideoReader(clip.videos[view]) as reader:
        last_frame = -1
        for row in needed:
            frame = int(frames[row])
            if frame != last_frame:
                image = reader.read(frame)
                last_frame = frame
            box = det.boxes_xyxy[row]
            if box[2] <= 0 or box[3] <= 0 or box[0] >= w or box[1] >= h:
                continue
            left, top, right, bottom = crop_bounds(box, w, h)
            patch = image[top:bottom, left:right]
            canvas: NDArray[np.uint8] = np.zeros(
                (tile_height, tile_width, 3), dtype=np.uint8
            )
            side = tile_width // 2
            raw = cv2.resize(patch, (side, tile_height - 18))
            marked = raw.copy()
            points = pose.keypoints[row]
            xy = (points[:, :2] - [left, top]) * [
                side / (right - left),
                (tile_height - 18) / (bottom - top),
            ]
            draw_skeleton(marked, xy, points[:, 2] >= 0.20, (255, 210, 0))
            canvas[: tile_height - 18, :side] = raw
            canvas[: tile_height - 18, side : 2 * side] = marked
            text(canvas, f"{frame}/{row}", 1, tile_height - 4)
            crops[row] = canvas
    heights = [len(rows) for rows in sample.values()]
    if not heights:
        return
    max_cols = min(13, max(heights))
    band_rows = []
    for chain, rows_array in sample.items():
        for first in range(0, len(rows_array), max_cols):
            band: NDArray[np.uint8] = np.zeros(
                (tile_height, 111 + max_cols * tile_width, 3), dtype=np.uint8
            )
            text(band, f"ID {chain}", 4, 30)
            text(band, f"{len(spans[chain])} rows", 4, 58)
            text(band, f"{frames[spans[chain][0]]}-{frames[spans[chain][-1]]}", 4, 86)
            for i, row in enumerate(rows_array[first : first + max_cols]):
                patch = crops.get(int(row))
                if patch is not None:
                    x = 111 + i * tile_width
                    band[:, x : x + tile_width] = patch
            band_rows.append(band)
    for index in range(0, len(band_rows), 12):
        path = output / f"cam{view}_page{index // 12:03d}.jpg"
        if not cv2.imwrite(
            str(path),
            np.vstack(band_rows[index : index + 12]),
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        ):
            raise OSError(f"Cannot write {path}")


def prepare(
    clip: Clip, target_frames: NDArray[np.int64], seek: NDArray[np.int64], output: Path
) -> None:
    candidates = clip.candidates()
    observation_pairs = clip.observations(candidates)
    needed: NDArray[np.bool_] = np.repeat(
        np.isin(np.arange(clip.source.num_frames), target_frames),
        np.diff(candidates.frame_offsets),
    )
    output.mkdir(parents=True, exist_ok=True)
    receipt = {}
    for view, (det, pose) in enumerate(observation_pairs):
        chains, frames = image_tracks(det, pose)
        support: NDArray[np.int64] = candidates.source_rows[needed, view]
        support = support[support >= 0]
        relevant = np.isin(chains, np.unique(chains[support]))
        spans: dict[int, list[int]] = {}
        for row in np.flatnonzero(relevant):
            spans.setdefault(int(chains[row]), []).append(int(row))
        receipt[det.camera_id] = {"row_frames": frames.tolist(), "unit_members": spans}
        sheets(clip, view, spans, seek, frames, det, pose, output)
    write_json(
        output / "units.json",
        {
            "clip_id": clip.source.clip_id,
            "candidate_pin": clip.pins["candidates"],
            "pose_pins": {
                k: v
                for k, v in clip.pins["observations"].items()
                if k.startswith("person_pose_features/")
            },
            "target_frames": target_frames.tolist(),
            "cameras": receipt,
        },
    )
    print(
        clip.name,
        len(target_frames),
        {k: len(v["unit_members"]) for k, v in receipt.items()},
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_options(parser)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument(
        "--clip", action="append", help="Generate only these clip packets"
    )
    parser.add_argument("--include-missing", action="store_true")
    args = parser.parse_args()
    baseline = read_json(args.baseline)["clips"]
    names = (
        tuple(args.clip)
        if args.clip is not None
        else tuple(
            sorted(
                set(DEV + TEST + DIAGNOSIS).union(
                    k
                    for k, v in baseline.items()
                    if args.include_missing and v["missing_frames"]
                )
            )
        )
    )
    for clip in inputs_from_args(args).clips(names=names):
        frames: NDArray[np.int64]
        if clip.name in DEV + TEST + DIAGNOSIS:
            frames = np.arange(clip.source.num_frames, dtype=np.int64)
        else:
            frames = np.asarray(baseline[clip.name]["missing_frames"], dtype=np.int64)
        prepare(
            clip,
            frames,
            np.array([], dtype=np.int64),
            args.output / "annotation" / clip.name,
        )


if __name__ == "__main__":
    main()
