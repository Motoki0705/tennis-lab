"""Build compact, tracker-blind atlases of the source rows that carry most support."""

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
from review import cameras, crop_bounds, draw_skeleton, text

from src.utils.video.reader import RandomAccessVideoReader


def projected_floor(
    uv: NDArray[np.float64],
    height: float,
    matrix: NDArray[np.float64],
    r: NDArray[np.float64],
    t: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Intersect image rays with one horizontal plane for orientation in the atlas."""
    centre = -(r.T @ t)
    hom = np.concatenate((uv, np.ones((len(uv), 1))), axis=1)
    ray = hom @ np.linalg.inv(matrix).T @ r
    factor = np.divide(
        height - centre[2],
        ray[:, 2],
        out=np.full(len(ray), np.nan),
        where=np.abs(ray[:, 2]) > 1e-9,
    )
    factor[factor < 0] = np.nan
    return (centre + ray * factor[:, None])[:, :2]


def atlas(clip: Clip, unit_file: Path, output: Path, limit: int) -> None:
    source = read_json(unit_file)
    candidates = clip.candidates()
    pairs = clip.observations(candidates)
    capture = cameras(clip)
    expected = (clip.source.clip_id, clip.pins["candidates"])
    if (source["clip_id"], source["candidate_pin"]) != expected:
        raise ValueError("Atlas source identity disagrees with its candidate store")
    output.mkdir(parents=True, exist_ok=True)
    provenance = {}
    eligible: NDArray[np.bool_] = np.repeat(
        np.isin(np.arange(clip.source.num_frames), source["target_frames"]),
        np.diff(candidates.frame_offsets),
    )
    for v, (det, pose) in enumerate(pairs):
        camera = capture[v]
        units = source["cameras"][camera.camera_id]
        frames = np.array(units["row_frames"], dtype=np.int64)
        axis = det.frame_offsets
        if not np.array_equal(
            frames, np.repeat(np.arange(len(axis) - 1), np.diff(axis))
        ):
            raise ValueError("Review source row axis changed")
        boxes, pts = det.boxes_xyxy, pose.keypoints
        feet = pts[:, [15, 16], :2].mean(axis=1).astype(np.float64)
        fallback = pts[:, [15, 16], 2].min(axis=1) < 0.35
        feet[fallback, 0] = (boxes[fallback, 0] + boxes[fallback, 2]) * 0.5
        feet[fallback, 1] = boxes[fallback, 3]
        xy = projected_floor(
            feet, 0.0, camera.intrinsic, camera.rotation, camera.translation
        )
        hit = candidates.source_rows[eligible, v]
        support = set(int(i) for i in hit if i >= 0)
        rows_by_unit = {
            int(i): [j for j in rows if j in support]
            for i, rows in units["unit_members"].items()
        }
        ranked = sorted(rows_by_unit, key=lambda i: (-len(rows_by_unit[i]), i))
        retained = ranked[:limit] if limit > 0 else ranked
        selected_rows: dict[int, list[int]] = {}
        for unit_id in retained:
            obs = rows_by_unit[unit_id]
            if not obs:
                raise ValueError("Atlas unit contains no eligible original row")
            selection = np.unique(
                np.linspace(0, len(obs) - 1, min(4, len(obs)), dtype=int)
            )
            selected_rows[unit_id] = [obs[j] for j in selection]
        path = clip.videos[v]
        crops: dict[int, NDArray[np.uint8]] = {}
        w, h = clip.source.size
        with RandomAccessVideoReader(path) as reader:
            last_frame = -1
            image: NDArray[np.uint8]
            for row in sorted(row for seq in selected_rows.values() for row in seq):
                frame = int(frames[row])
                if frame != last_frame:
                    image = reader.read(frame)
                    last_frame = frame
                box = boxes[row]
                if (box[2:] <= 0).any() or box[0] >= w or box[1] >= h:
                    continue
                left, top, right, bottom = crop_bounds(box, w, h)
                patch = image[top:bottom, left:right]
                resized = cv2.resize(patch, (62, 70))
                overlay = resized.copy()
                scale = [62 / (right - left), 70 / (bottom - top)]
                draw_skeleton(
                    overlay,
                    (pts[row, :, :2] - [left, top]) * scale,
                    pts[row, :, 2] > 0.2,
                    (40, 200, 255),
                )
                tile: NDArray[np.uint8] = np.zeros((88, 125, 3), np.uint8)
                tile[:70, :62], tile[:70, 63:] = resized, overlay
                text(tile, f"f{frame}  r{row}", 2, 84)
                crops[row] = tile
        records = {}
        for page_start in range(0, len(retained), 18):
            page_units = retained[page_start : page_start + 18]
            canvas: NDArray[np.uint8] = np.zeros(
                ((len(page_units) + 1) // 2 * 91 + 20, 610 * 2, 3), np.uint8
            )
            filename = f"{camera.camera_id}_{page_start // 18:03d}.jpg"
            text(
                canvas,
                f"{clip.name} {camera.camera_id}  supported units  {filename}",
                4,
                16,
            )
            for index, unit_id in enumerate(page_units):
                col, line = (index % 2) * 610, 20 + (index // 2) * 91
                actual = rows_by_unit[unit_id]
                locations = xy[actual]
                finite = locations[np.isfinite(locations).all(axis=1)]
                position = np.median(finite, axis=0) if len(finite) else None
                text(canvas, f"#{unit_id} n{len(actual)}", col + 2, line + 25)
                if position is not None:
                    text(canvas, f"x{position[0]:.1f}", col + 2, line + 49)
                    text(canvas, f"y{position[1]:.1f}", col + 2, line + 69)
                for i, row in enumerate(selected_rows[unit_id]):
                    if row in crops:
                        x = col + 108 + i * 125
                        canvas[line : line + 88, x : x + 125] = crops[row]
                records[unit_id] = {
                    "row_count": len(actual),
                    "sample_rows": selected_rows[unit_id],
                    "sheet": filename,
                }
            if not cv2.imwrite(
                str(output / filename), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90]
            ):
                raise OSError(f"Cannot write {filename}")
        provenance[camera.camera_id] = records
    write_json(
        output / "atlas.json",
        {
            "clip_id": clip.source.clip_id,
            "candidate_pin": clip.pins["candidates"],
            "units": provenance,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_options(parser)
    parser.add_argument("--packets", required=True, type=Path)
    parser.add_argument("--clip", action="append")
    parser.add_argument("--all-packets", action="store_true")
    parser.add_argument("--limit", type=int, default=36)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    names = (
        tuple(args.clip)
        if args.clip
        else (
            tuple(path.parent.name for path in args.packets.glob("*/units.json"))
            if args.all_packets
            else DEV + TEST + DIAGNOSIS
        )
    )
    for clip in inputs_from_args(args).clips(names=names):
        if args.skip_existing and (args.output / clip.name / "atlas.json").is_file():
            print(clip.name, "using the previously rendered atlas", flush=True)
            continue
        atlas(
            clip,
            args.packets / clip.name / "units.json",
            args.output / clip.name,
            args.limit,
        )
        print(clip.name, flush=True)


if __name__ == "__main__":
    main()
