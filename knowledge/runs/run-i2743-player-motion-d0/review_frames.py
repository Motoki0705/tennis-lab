"""Write selected synchronous four-view frames from the hash-pinned validation media."""

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from inputs import BENCHMARK, check_hash, json_bytes, read_json, sha256

from src.utils.video import RandomAccessVideoReader

PANEL = (400, 225)
JOINTS = (0, 5, 6, 11, 12)


def contact_sheets(root: Path, diagnosis: Path, output: Path) -> None:
    manifest = read_json(diagnosis / "evaluation-manifest.json")
    windows = read_json(
        diagnosis / "windows.json", manifest["validation_review_windows_sha256"]
    )
    clips = {c["clip_id"]: c for c in manifest["clips"] if c["split"] == "val"}
    by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for window in windows:
        by_clip[window["clip_id"]].append(window)
    if len(by_clip) > 6 or any(k not in clips for k in by_clip):
        raise ValueError("Review requires up to six validation clips")
    fields = (
        "clip_id",
        "frame",
        "player_id",
        "source_frames",
        "detector_box_xyxy",
        "pose_uv_px",
        "pose_visibility",
        "source_rows",
        "mesh_valid",
        "body_segment",
    )
    with np.load(diagnosis / "player-frames.npz", allow_pickle=False) as archive:
        data = {k: archive[k] for k in fields}
    output.mkdir(parents=True, exist_ok=False)
    evidence = []
    for clip_id, selected in by_clip.items():
        clip = clips[clip_id]
        n = clip["clip_frame_half_open"][1]
        frame_sets = [choose_frames(window, n) for window in selected]
        canvas = [[] for _ in selected]
        for v, camera in enumerate(clip["cameras"]):
            path = root / camera["path"]
            check_hash(path, camera["sha256"])
            times = sorted(set(f for group in frame_sets for f in group))
            with RandomAccessVideoReader(path) as reader:
                images = {
                    f: cv2.resize(reader.read(f), PANEL, interpolation=cv2.INTER_AREA)
                    for f in times
                }
            for i, (window, frames) in enumerate(
                zip(selected, frame_sets, strict=True)
            ):
                rows = []
                for f in frames:
                    where = np.flatnonzero(
                        (data["clip_id"] == clip_id)
                        & (data["frame"] == f)
                        & (data["player_id"] == window["player"])
                    )
                    if len(where) != 1:
                        raise ValueError(
                            f"Review frame does not have one row: {clip_id}:{f}"
                        )
                    row = int(where[0])
                    rows.append(overlay(images[f], data, row, v, camera["camera_id"]))
                canvas[i].append(np.hstack(rows))
        for window, panels, frames in zip(selected, canvas, frame_sets, strict=True):
            basename = f"{window['kind']}-{clip_id.split('/')[-1]}-p{window['player']}"
            path = output / f"{basename}.jpg"
            if not cv2.imwrite(
                str(path), np.vstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 88]
            ):
                raise OSError(f"Cannot write review frame: {path}")
            evidence.append(
                {
                    "kind": window["kind"],
                    "clip_id": clip_id,
                    "player": window["player"],
                    "clip_frames": frames,
                    "file": path.name,
                    "sha256": sha256(path),
                    "camera_media_sha256": {
                        v["camera_id"]: v["sha256"] for v in clip["cameras"]
                    },
                }
            )
    (output / "evidence.json").write_bytes(json_bytes(evidence))


def choose_frames(window: dict[str, Any], frames: int) -> list[int]:
    centre = window["centre"]
    if "span_for_measurement" in window.get("jump", {}):
        start, stop = window["jump"]["span_for_measurement"]
        choice = [max(0, start - 2), start, stop]
    elif window["kind"] == "clip_or_body_boundary":
        choice = [max(0, centre - 2), centre, min(centre + 2, frames - 1)]
    else:
        start, stop = window["window"]
        choice = [start, centre, min(stop, frames - 1)]
    # Preserve three panels even when the wrap centre is the right endpoint.
    if len(set(choice)) < 3:
        return [max(0, centre - 1), centre, min(centre + 1, frames - 1)]
    return choice


def overlay(
    image: np.ndarray, data: dict[str, np.ndarray], row: int, view: int, camera: str
) -> np.ndarray:
    image = image.copy()
    scale = np.asarray(PANEL) / [1920, 1080]  # fixed v5 image size
    tracked_row = data["source_rows"][row, view]
    if tracked_row >= 0:
        ends = np.rint(
            data["detector_box_xyxy"][row, view].reshape(2, 2) * scale
        ).astype(int)
        cv2.rectangle(
            image, tuple(ends[0]), tuple(ends[1]), (90, 230, 255), 1, cv2.LINE_AA
        )
        for joint in JOINTS:
            if data["pose_visibility"][row, view, joint]:
                pt = np.rint(data["pose_uv_px"][row, view, joint] * scale).astype(int)
                cv2.circle(
                    image,
                    tuple(pt),
                    3,
                    (255, 205, 50) if joint else (100, 255, 100),
                    1,
                    cv2.LINE_AA,
                )
    caption = (
        f"{camera} / clip {data['frame'][row]} / src {data['source_frames'][row, view]} "
        f"/ P{data['player_id'][row]}"
    )
    mesh = "mesh" if data["mesh_valid"][row] else "mesh missing"
    detail = f"{mesh} / 2D row {tracked_row} / segment {data['body_segment'][row]}"
    cv2.rectangle(image, (0, 0), (PANEL[0] - 1, 40), (24, 24, 24), -1)
    for y, label in ((15, caption), (33, detail)):
        cv2.putText(
            image,
            label,
            (6, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--diagnosis", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    contact_sheets(args.benchmark, args.diagnosis, args.output)
