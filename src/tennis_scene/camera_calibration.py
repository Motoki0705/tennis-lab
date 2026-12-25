"""Lenses, poses and clocks that were measured for the cameras of one match.

The file is optional. Without it the cameras count as pinholes, as in ``match_001``.
With it the clip export removes the lens from every picture and says so in
``clip.json``, so that all later steps can project with ``K [R | t]``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.camera_clock import CameraClock
from src.tennis_scene.match_layout import MatchLayout
from src.utils.checksum import dual_sha256
from src.utils.geometry.lens import LensCamera, LensFreeView
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import load_json, write_json_atomic

SCHEMA = "tennis_scene.camera_calibration"
VERSION = 1


@dataclass(frozen=True)
class FrameClock:
    """Frame of a camera's own recording at frame ``n`` of the first camera.

    ``n + offset + rate * (n - origin)``. The result has a fraction.
    """

    offset: float
    rate: float
    origin: float

    def __post_init__(self) -> None:
        if not np.isfinite((self.offset, self.rate, self.origin)).all():
            raise ValueError("A camera clock must be finite")

    def frame(self, first: NDArray[np.floating] | float) -> Any:
        return first + self.offset + self.rate * (first - self.origin)


@dataclass(frozen=True)
class CalibratedCamera:
    """``correction`` takes the source picture, fitted into the clip size, to the clip."""

    correction: LensFreeView
    clock: FrameClock

    @property
    def camera_id(self) -> str:
        name: str = self.correction.view.camera_id
        return name


@dataclass(frozen=True)
class CameraCalibration:
    """All cameras of a match, in camera order, in the coordinates of the court."""

    match_id: str
    size: tuple[int, int]
    cameras: tuple[CalibratedCamera, ...]
    source: Mapping[str, Any]  # where the values were measured

    def __post_init__(self) -> None:
        ids = [camera.camera_id for camera in self.cameras]
        if len(ids) < 2 or len(set(ids)) != len(ids):
            raise ValueError("A calibration needs at least two different cameras")
        if any(type(n) is not int or n <= 0 for n in self.size):
            raise ValueError("The picture size must be positive")
        first = self.cameras[0].clock
        if first.offset != 0 or first.rate != 0:
            raise ValueError("The first camera is the reference of the clocks")
        if not self.source:
            raise ValueError("A calibration must name its source")

    def match_clock(self, clip: Mapping[str, Any]) -> CameraClock:
        """The measured clocks as delays that remain after the offsets of ``clip.json``."""
        ids = [camera.camera_id for camera in self.cameras]
        if list(clip["camera_ids"]) != ids:
            raise ValueError("Calibration and clip camera order differ")
        rates = {float(camera["source_fps"]) for camera in clip["cameras"]}
        if len(rates) != 1:
            raise ValueError("Calibrated clocks need videos of one frame rate")
        fps = rates.pop()
        offsets = [float(camera["offset_sec"]) for camera in clip["cameras"]]
        # Match time t is frame (t + offsets[0]) * fps of the first camera.
        delays = [
            float(camera.clock.frame(offsets[0] * fps)) / fps - offset
            for camera, offset in zip(self.cameras, offsets, strict=True)
        ]
        return CameraClock(
            tuple(ids),
            "applied",
            tuple(delays),
            tuple(camera.clock.rate for camera in self.cameras),
            {"method": "camera_calibration", "source": dict(self.source)},
        )

    def document(self) -> dict[str, Any]:
        def pose(camera: PinholeCamera) -> dict[str, Any]:
            return {
                "K": camera.intrinsic.tolist(),
                "R": camera.rotation.tolist(),
                "t": camera.translation.tolist(),
            }

        return {
            "schema": SCHEMA,
            "schema_version": VERSION,
            "match_id": self.match_id,
            "width": self.size[0],
            "height": self.size[1],
            "source": dict(self.source),
            "cameras": [
                {
                    "camera_id": camera.camera_id,
                    "lens": {
                        "model": camera.correction.lens.model,
                        "k": list(camera.correction.lens.k),
                        **pose(camera.correction.lens.pinhole),
                    },
                    "view": pose(camera.correction.view),
                    "clock": {
                        "offset": camera.clock.offset,
                        "rate": camera.clock.rate,
                        "origin": camera.clock.origin,
                    },
                }
                for camera in self.cameras
            ],
        }

    @classmethod
    def from_document(cls, document: Any) -> CameraCalibration:
        if (
            not isinstance(document, dict)
            or document.get("schema") != SCHEMA
            or document.get("schema_version") != VERSION
        ):
            raise ValueError("Unsupported camera calibration document")

        def pose(camera_id: str, row: Mapping[str, Any]) -> PinholeCamera:
            K, R, t = (np.array(row[name], np.float64) for name in ("K", "R", "t"))
            return PinholeCamera(camera_id, K, R, t)

        cameras = []
        for row in document["cameras"]:
            name, lens = row["camera_id"], row["lens"]
            k1, k2 = lens["k"]
            cameras.append(
                CalibratedCamera(
                    LensFreeView(
                        LensCamera(pose(name, lens), lens["model"], (k1, k2)),
                        pose(name, row["view"]),
                    ),
                    FrameClock(**row["clock"]),
                )
            )
        result = cls(
            document["match_id"],
            (document["width"], document["height"]),
            tuple(cameras),
            document["source"],
        )
        if result.document() != document:
            raise ValueError("Camera calibration has unknown or changed fields")
        return result


@dataclass(frozen=True)
class CameraCorrection:
    """The lens removal of one camera, bound to the calibration file it came from."""

    correction: LensFreeView
    calibration_sha256: str

    def manifest(self) -> dict[str, Any]:
        """What ``clip.json`` keeps: the file, and the pinhole camera of the clip."""
        view = self.correction.view
        return {
            "calibration_sha256": self.calibration_sha256,
            "K": view.intrinsic.tolist(),
            "R": view.rotation.tolist(),
            "t": view.translation.tolist(),
        }


def load_camera_calibration(layout: MatchLayout) -> CameraCalibration | None:
    """The calibration of a match, or None if its pictures are used as recorded."""
    path = layout.camera_calibration_json
    layout.relative(path)
    if not path.exists():
        return None
    calibration = CameraCalibration.from_document(load_json(path))
    if calibration.match_id != layout.match_id:
        raise ValueError(f"{path} belongs to {calibration.match_id}")
    return calibration


def save_camera_calibration(layout: MatchLayout, calibration: CameraCalibration) -> str:
    """Write a new calibration and return its SHA-256. Existing clips depend on an old one."""
    path = layout.camera_calibration_json
    layout.relative(path)
    if calibration.match_id != layout.match_id:
        raise ValueError(f"The calibration belongs to {calibration.match_id}")
    document = calibration.document()
    if path.exists():
        if load_json(path) != document:
            raise FileExistsError(f"{path} already holds a different calibration")
    else:
        write_json_atomic(path, document)
    digest: str = dual_sha256(path)
    return digest


def camera_corrections(
    layout: MatchLayout, camera_ids: Sequence[str], size: tuple[int, int]
) -> tuple[CameraCorrection, ...] | None:
    """The lens removal of every camera for clips of this size, if the match has one."""
    calibration = load_camera_calibration(layout)
    if calibration is None:
        return None
    if [camera.camera_id for camera in calibration.cameras] != list(camera_ids):
        raise ValueError(f"{layout.match_id}: calibration and match cameras differ")
    if calibration.size != size:
        raise ValueError(
            f"{layout.match_id}: the cameras were calibrated for "
            f"{calibration.size[0]}x{calibration.size[1]} clips, not {size[0]}x{size[1]}"
        )
    digest = dual_sha256(layout.camera_calibration_json)
    return tuple(
        CameraCorrection(camera.correction, digest) for camera in calibration.cameras
    )


__all__ = [
    "CalibratedCamera",
    "CameraCalibration",
    "CameraCorrection",
    "FrameClock",
    "camera_corrections",
    "load_camera_calibration",
    "save_camera_calibration",
]
