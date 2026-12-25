"""Freeze the viewpoint table of the synthetic pool and the Meiji evaluation frames."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.synthetic_data_generation.dataset.court.sample_store import open_court_store
from src.tasks.court_detection.geometry.homography import court_template_xy
from src.utils.io import write_json_atomic
from src.utils.schema.court import GROUND_COURT_KP_NAMES


def view_geometry(
    points: np.ndarray, camera: np.ndarray, width: int, focal: float
) -> dict[str, float]:
    """Describe a camera relative to the court; the court is 2-fold symmetric.

    ``points`` are the 14 metric ground points in camera-view order.
    Azimuth is 0 deg behind a baseline and 90 deg beside the net.
    """
    named = dict(zip(GROUND_COURT_KP_NAMES, points, strict=True))
    long_axis = named["far_doubles_left"] - named["near_doubles_left"]
    long_axis = long_axis / np.linalg.norm(long_axis)
    across = named["near_doubles_right"] - named["near_doubles_left"]
    normal = np.cross(long_axis, across)
    normal /= np.linalg.norm(normal)
    offset = camera - points.mean(axis=0)
    height = abs(float(normal @ offset))
    flat = offset - (normal @ offset) * normal
    distance = float(np.linalg.norm(flat))
    return {
        "azimuth": math.degrees(
            math.acos(min(1.0, abs(float(flat @ long_axis)) / distance))
        ),
        "elevation": math.degrees(math.atan2(height, distance)),
        "height": height,
        "distance": distance,
        "hfov": 2 * math.degrees(math.atan(width / 2 / focal)),
    }


def record_view(record: dict[str, Any]) -> dict[str, Any]:
    """Describe the target court of one planned or rendered sample."""
    court = record["target_court"]["binding"]["court_instance_id"]
    (projection,) = (
        p for p in record["projection"]["courts"] if p["court_instance_id"] == court
    )
    classes = sorted(projection["classes"], key=lambda item: item["class_id"])
    if [item["class_name"] for item in classes] != list(GROUND_COURT_KP_NAMES):
        raise ValueError("Synthetic keypoints are not in camera-view KP14 order.")
    points = [item["points"][0] for item in classes]
    camera = record["camera"]
    pose = np.asarray(camera["camera_to_scene"]).reshape(4, 4)
    visible = [p["renderer_visible"] is True for p in points]
    return {
        "court": court,
        "width": camera["width"],
        "height_px": camera["height"],
        "uv": [p["uv"] if s else None for p, s in zip(points, visible, strict=True)],
        "in_frame": sum(p["in_frame"] for p in points),
        "visible": sum(visible),
        **view_geometry(
            np.asarray([p["scene_xyz_m"] for p in points]),
            pose[:3, 3],
            camera["width"],
            camera["intrinsics"][0],
        ),
    }


def _read_store(job: tuple[str, str, dict[str, str]]) -> list[dict[str, Any]]:
    scene, root, split_of = job
    store = open_court_store(Path(root))
    records = [store.record(index) for index in range(len(store))]
    return [
        {
            "id": record["sample_id"],
            "scene": scene,
            "split": split_of[record["trajectory_group_id"]],
            "group": record["trajectory_group_id"],
            "store": root,
            "index": index,
            **record_view(record),
        }
        for index, record in enumerate(records)
    ]


def synthetic_views(pool: Path) -> list[dict[str, Any]]:
    (manifest,) = pool.glob("*.dataset.json")
    version = json.loads(manifest.read_text())
    partition = json.loads((pool / "trajectory-partition.json").read_text())["scenes"]
    jobs = []
    for scene in version["scenes"]:
        groups = partition[scene["scene_id"]]["groups"]
        split_of = {
            key: row["assigned_split"]
            for row in groups
            for key in (row["source_group_id"], row["trajectory_id"])
        }
        jobs += [
            (scene["scene_id"], str(pool / entry["path"]), split_of)
            for entry in scene["stores"]
        ]
    with ProcessPoolExecutor(8) as executor:
        rows = [row for part in executor.map(_read_store, jobs) for row in part]
    expected = sum(scene["counts"]["qa_accepted"] for scene in version["scenes"])
    if len(rows) != expected or len({row["id"] for row in rows}) != expected:
        raise ValueError(f"Read {len(rows)} views, expected {expected}.")
    return rows


def camera_from_homography(
    matrix: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, float]:
    """Recover the camera from a court homography (square pixels, centred axis)."""
    shift = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1.0]])
    first, second, third = (shift @ matrix).T
    lhs = np.array(
        [first[:2] @ second[:2], first[:2] @ first[:2] - second[:2] @ second[:2]]
    )
    rhs = -np.array([first[2] * second[2], first[2] ** 2 - second[2] ** 2])
    inverse_square = float(lhs @ rhs / (lhs @ lhs))
    if inverse_square <= 0:
        raise ValueError("The homography does not define a pinhole camera.")
    focal = 1 / math.sqrt(inverse_square)
    scale = np.array([1 / focal, 1 / focal, 1.0])
    axes = np.column_stack((first, second, third)) * scale[:, None]
    axes /= (np.linalg.norm(axes[:, 0]) + np.linalg.norm(axes[:, 1])) / 2
    if axes[2, 2] < 0:
        axes = -axes
    rotation = np.column_stack(
        (axes[:, 0], axes[:, 1], np.cross(axes[:, 0], axes[:, 1]))
    )
    u, _, v = np.linalg.svd(rotation)
    return -(u @ v).T @ axes[:, 2], focal


def _read_frame(job: tuple[str, str, str, str]) -> dict[str, Any]:
    clip, camera, video, target = job
    capture = cv2.VideoCapture(video)
    frame_index = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) // 2
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    capture.release()
    if not ok or not cv2.imwrite(target, frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"Could not read frame {frame_index} of {video}")
    return {"clip": clip, "camera": camera, "frame": frame_index, "image": target}


def meiji_views(match: Path, frames: Path) -> list[dict[str, Any]]:
    """Take the middle frame of each clip and label it with the approved homography."""
    bundle_id = json.loads((match / "scene/court.json").read_text())["court"]
    objects = match / "scene/court/objects"
    bundle = json.loads((objects / f"{bundle_id}.json").read_text())
    template = court_template_xy().astype(np.float64)
    ground = np.column_stack((template, np.zeros(len(template))))
    labels = {}
    for camera, digest in bundle["cameras"].items():
        document = json.loads((objects / f"{digest}.json").read_text())
        if document["status"] != "accepted":
            raise ValueError(f"The {camera} calibration is not accepted.")
        width, height = document["size_wh"]
        matrix = np.asarray(document["matrix"], dtype=np.float64)
        points = np.column_stack((template, np.ones(len(template)))) @ matrix.T
        if not (points[:, 2] > 0).all():
            raise ValueError(f"The {camera} calibration puts points behind the camera.")
        uv = points[:, :2] / points[:, 2:]
        seen = ((uv >= 0) & (uv < [width, height])).all(axis=1)
        center, focal = camera_from_homography(matrix, width, height)
        labels[camera] = {
            "width": width,
            "height_px": height,
            "uv": [
                p.tolist() if s else None
                for p, s in zip(uv, seen.tolist(), strict=True)
            ],
            "visible": int(seen.sum()),
            **view_geometry(ground, center, width, focal),
        }
    frames.mkdir(parents=True)
    split_of = {
        clip: split
        for split, clips in json.loads((match / "evaluation/splits.json").read_text())[
            "splits"
        ].items()
        for clip in clips
    }
    jobs = [
        (
            clip.name,
            camera,
            str(clip / f"media/{camera}.mp4"),
            str(frames / f"{clip.name}-{camera}.jpg"),
        )
        for clip in sorted((match / "clips").iterdir())
        for camera in labels
    ]
    with ProcessPoolExecutor(8) as executor:
        rows = list(executor.map(_read_frame, jobs))
    return [
        {
            "id": f"{row['clip']}-{row['camera']}",
            "split": split_of[row["clip"]],
            **row,
            **labels[row["camera"]],
        }
        for row in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--match", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    args.campaign.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        args.campaign / "synthetic-views.json",
        synthetic_views(args.pool.resolve(strict=True)),
    )
    write_json_atomic(
        args.campaign / "meiji-views.json",
        meiji_views(
            args.match.resolve(strict=True), args.campaign.resolve() / "meiji-frames"
        ),
    )


if __name__ == "__main__":
    main()
