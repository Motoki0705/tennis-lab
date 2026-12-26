"""The cameras of a match that replace those of the pipeline, and how each one moved.

The pipeline solves its cameras from the lines of the ground alone. Here they come from
balls and lines together, with the dimensions of the court up to the outer edge of the
paint (``paint.py``). A camera on a tripod still moves by a few pixels, so the file also
holds, per clip, where the picture was off the calibration.

``off`` is picture minus calibration. A point of the picture minus ``off`` belongs to the
cameras of this file. It holds the constant part too, so it must never be combined with
another calibration, and nothing else may take a part of it off.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.tennis_scene.camera_calibration import load_camera_calibration
from src.tennis_scene.match_layout import MatchLayout
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import load_json, save_json

from ..features.inputs import Row
from .players import Views

VERSION = "match-cameras-v1"
MOTION = "meiji3-motion-v1"
EVERY = 6  # frames between two measurements, the last of which is kept to the end


def from_motion(calibration: Path, motion: Path) -> Row:
    """The calibration of a match and the shift that was measured against it.

    ``calibration`` is the match directory with ``camera_calibration.json``.
    """
    layout = MatchLayout(calibration.resolve(strict=True))
    found = load_camera_calibration(layout)
    record: dict[str, Any] = load_json(motion)
    digest = file_sha256(layout.camera_calibration_json)
    if record["version"] != MOTION or record["match"] != layout.match_id:
        raise ValueError(f"{motion}: not the motion of {layout.match_id}")
    if record["calibration_sha256"] != digest:
        raise ValueError(f"{motion}: measured against another calibration")
    views = [camera.correction.view for camera in found.cameras]
    off = {
        clip: [
            dict(frame=row["frame"], px=row["shift_from_match_006"])
            for row in (rows[v.camera_id] for v in views)
        ]
        for clip, rows in record["clips"].items()
    }
    source = dict(
        calibration_sha256=digest,
        motion_sha256=file_sha256(motion),
        calibrated=dict(found.source),
    )
    return document(layout.match_id, found.size, views, off, source)


def document(
    match: str,
    size: tuple[int, int],
    cameras: Sequence[PinholeCamera],
    off: dict[str, list[Row]],
    source: Row,
) -> Row:
    return dict(
        version=VERSION,
        match=match,
        size=list(size),
        cameras=[
            dict(
                camera_id=c.camera_id,
                K=c.intrinsic.tolist(),
                R=c.rotation.tolist(),
                t=c.translation.tolist(),
            )
            for c in cameras
        ],
        off=off,
        source=source,
    )


class MatchCameras:
    def __init__(self, path: Path, match: str) -> None:
        self.sha256 = file_sha256(path)
        record: dict[str, Any] = load_json(path)
        if (record["version"], record["match"]) != (VERSION, match):
            raise ValueError(f"{path}: expected {VERSION} of {match}")
        self.size = tuple(record["size"])
        self.cameras = tuple(
            PinholeCamera(c["camera_id"], *(np.array(c[k], np.float64) for k in "KRt"))
            for c in record["cameras"]
        )
        self.record = record["off"]

    def off(self, clip: str, frames: int) -> NDArray[np.float64]:
        """[view, own frame, 2] picture minus calibration, between the measured frames."""
        result = []
        for row in self.record[clip]:
            at, px = np.array(row["frame"]), np.array(row["px"], np.float64)
            if at[0] != 0 or at[-1] < frames - EVERY or not np.isfinite(px).all():
                raise ValueError(f"{clip}: the motion does not cover the clip")
            time = np.arange(frames)
            result.append(np.stack([np.interp(time, at, c) for c in px.T], -1))
        if len(result) != len(self.cameras):
            raise ValueError(f"{clip}: expected {len(self.cameras)} cameras")
        return np.stack(result)

    def held(self, clip: str, views: Views) -> tuple[Views, NDArray[np.float64]]:
        """The detections of the pictures as these cameras would see them."""
        source = views.source
        ids = tuple(c.camera_id for c in self.cameras)
        if (source.camera_ids, source.size) != (ids, self.size):
            raise ValueError(f"{clip}: other cameras than {ids}, {self.size}")
        off = self.off(clip, source.num_frames)
        detections, poses = [], []
        for found, pose, own in zip(views.detections, views.poses, off, strict=True):
            row = np.repeat(own, np.diff(found.frame_offsets), axis=0)
            keypoints = pose.keypoints.copy()
            keypoints[..., :2] -= row[:, None].astype(np.float32)
            boxes = found.boxes_xyxy - np.tile(row, 2).astype(np.float32)
            detections.append(replace(found, boxes_xyxy=boxes))
            poses.append(replace(pose, keypoints=keypoints))
        return replace(
            views,
            cameras=self.cameras,
            detections=tuple(detections),
            poses=tuple(poses),
        ), off


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True, metavar="MATCH_DIR")
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    record = from_motion(args.calibration, args.motion)
    save_json(record, args.output)
    MatchCameras(args.output, record["match"])
    print(args.output, file_sha256(args.output))


if __name__ == "__main__":
    main()
