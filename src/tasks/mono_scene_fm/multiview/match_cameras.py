"""The cameras of a match that replace those of the pipeline, and how each one moved.

The pipeline solves its cameras from the lines of the ground alone. Here they come from
balls and lines together, with the dimensions of the court up to the outer edge of the
paint (``paint.py``). A camera on a tripod still moves by a few pixels, so the file also
holds, per clip, how the picture was off the calibration.

Picture minus calibration is taken off once, by :class:`Motion`. It holds the constant
part too, so it must never be combined with another calibration, and nothing else may
take a part of it off. If the videos of a match still have the bend of their lenses,
:class:`Motion` takes that off as well.

The file may also replace the clocks of the pipeline, and name the pictures that a
recorder wrote twice. After such a picture the frames of that camera come one later than
its clock tells.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.tennis_scene.camera_calibration import load_camera_calibration
from src.tennis_scene.camera_clock import CameraClock, ClipClock
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import load_json, save_json

from ..features.inputs import Row
from .lens import LensCamera
from .players import Rows, Views
from .source import FPS

VERSION = "match-cameras-v1"
MOTION = "meiji3-motion-v1"
SOLVED = "calibration-match-v1"
CLOCK = "clock-correction-v1"
Points: TypeAlias = NDArray[np.float64]
EVERY = 6  # frames between two measurements, the last of which is kept to the end


@dataclass(frozen=True)
class Motion:
    """How the pictures of one clip lie off its cameras: ``shift`` px plus ``turn``.

    ``shift`` [view, own frame, 2] is the same all over the picture. ``turn`` [view, own
    frame, 3] are the radians about x, y and z of a camera without a lens. What it adds
    depends on the place. Points are [n,...,2], with a view and an own frame for each n.

    ``lenses`` holds the views whose videos were filmed through a lens that bends. The
    turn belongs to the camera without it.
    """

    cameras: tuple[PinholeCamera, ...]
    shift: NDArray[np.float64]
    turn: NDArray[np.float64]
    lenses: Mapping[int, LensCamera] = field(default_factory=dict)

    @classmethod
    def none(cls, cameras: tuple[PinholeCamera, ...], frames: int) -> Motion:
        shape = (len(cameras), frames)
        return cls(cameras, np.zeros((*shape, 2)), np.zeros((*shape, 3)))

    def off(self, view: Rows, frame: Rows, uv: NDArray[np.floating]) -> Points:
        """Picture without its lens minus calibration, at its points ``uv``."""

        def each(values: Points) -> Points:
            """One value per n, for the points that belong to it."""
            return values.reshape(len(frame), *[1] * (uv.ndim - 2), *values.shape[1:])

        K = np.stack([c.intrinsic for c in self.cameras])[view]
        focal = each(K[:, 0, 0])
        x, y = np.moveaxis((uv - each(K[:, :2, 2])) / focal[..., None], -1, 0)
        rx, ry, rz = np.moveaxis(each(self.turn[view, frame]), -1, 0)
        turned = np.stack(
            [
                x * y * rx - (1 + x * x) * ry + y * rz,
                (1 + y * y) * rx - x * y * ry - x * rz,
            ],
            -1,
        )
        result: Points = each(self.shift[view, frame]) + focal[..., None] * turned
        return result

    def held(self, view: Rows, frame: Rows, uv: NDArray[np.floating]) -> Points:
        """Points of the picture as the cameras of the calibration would see them."""
        flat = self._each_lens(LensCamera.ideal, view, uv)
        result: Points = flat - self.off(view, frame, flat)
        return result

    def filmed(self, view: Rows, frame: Rows, uv: NDArray[np.floating]) -> Points:
        """The reverse of :func:`held`."""
        result: Points = np.asarray(uv, np.float64)
        # The turn is below 0.01 rad, so every step leaves less than 1% of the error.
        for _ in range(3):
            result = uv + self.off(view, frame, result)
        return self._each_lens(LensCamera.filmed, view, result)

    def _each_lens(
        self,
        change: Callable[[LensCamera, Points], Points],
        view: Rows,
        uv: NDArray[np.floating],
    ) -> Points:
        """``uv`` with the points of every view in ``lenses`` changed."""
        result: Points = np.array(uv, np.float64)
        for v, lens in self.lenses.items():
            mine = result[view == v]
            found = change(lens, mine.reshape(-1, 2)).reshape(mine.shape)
            if (np.isfinite(mine).all(-1) & np.isnan(found).any(-1)).any():
                raise ValueError(f"{lens.pinhole.camera_id}: points beyond its lens")
            result[view == v] = found
        return result


def corners(
    move: Callable[[Rows, Rows, NDArray[np.floating]], Points],
    view: Rows,
    frame: Rows,
    boxes: NDArray[np.float32],
) -> NDArray[np.float32]:
    """xyxy [n,4] with both corners moved by ``held`` or ``filmed`` of a motion."""
    result = move(view, frame, boxes.reshape(-1, 2, 2)).reshape(-1, 4)
    return result.astype(np.float32)


def shown(frame: NDArray[np.floating], repeats: Sequence[int]) -> NDArray[np.float64]:
    """Where in the video the picture is that belongs at ``frame`` of the clock.

    The pictures ``repeats`` (own frames, ascending) repeat the ones before them.
    """
    result = np.asarray(frame, np.float64)
    for again in repeats:
        result = result + (result > again - 1)
    return result


def meant(frame: NDArray[np.int64], repeats: Sequence[int]) -> NDArray[np.int64]:
    """The frame of the clock whose picture an own frame shows, see :func:`shown`."""
    result = frame
    for again in reversed(repeats):
        result = result - (result >= again)
    return result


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


def from_solved(path: Path) -> Row:
    """A file with cameras, turns of every clip and clocks (``calibration-match-v1``).

    The turn of a camera that moved within a clip is in ``inside``, and holds all of it.
    """
    record: dict[str, Any] = load_json(path)
    if record["version"] != SOLVED:
        raise ValueError(f"{path}: expected {SOLVED}")
    lenses = {}
    for c in record["cameras"]:
        model, k = c["lens"]["model"], c["lens"]["k"]
        if model == "radial":
            lenses[c["camera_id"]] = k
        elif (model, k) != ("none", [0.0, 0.0]):
            raise ValueError(f"{path}: unknown lens of {c['camera_id']}: {c['lens']}")
    cameras = [
        PinholeCamera(c["camera_id"], *(np.array(c[k], np.float64) for k in "KRt"))
        for c in record["cameras"]
    ]
    off = {}
    for clip, row in record["clips"].items():
        views = [row["cameras"][c.camera_id] for c in cameras]
        off[clip] = [v.get("inside", dict(turn_deg=v["turn_deg"])) for v in views]
    clock = record["clock"]
    if odd := [jump for jump in clock["jumps"] if jump["add_frames"] != 1]:
        raise ValueError(f"{path}: only single repeated pictures are known: {odd}")
    source = dict(
        calibration_sha256=file_sha256(path),
        motion_sha256=record["motion"]["sha256"],
        calibrated=record["fit"],
    )
    return document(
        record["match"], record["picture"], cameras, off, source, lenses
    ) | dict(
        clock=dict(
            offset_sec=clock["offset_sec"],
            rate=clock["rate"],
            repeats=[
                dict(camera_id=j["camera_id"], source_frame=j["source_frame"])
                for j in clock["jumps"]
            ],
            replaces=clock["replaces"],
        )
    )


def corrected_clock(calibration: Path, correction: Path) -> Row:
    """The clocks of the match in ``calibration`` with a measured correction added.

    ``frames`` and ``frames_per_1000_sec`` hold one number per camera. The time is that
    of the first camera's recording, and the clocks count seconds.
    """
    layout = MatchLayout(calibration.resolve(strict=True))
    file, found = layout.camera_clock_json, load_json(correction)
    old = CameraClock.from_document(load_json(file))
    if (found["version"], found["match"], found["replaces"]) != (
        CLOCK,
        layout.match_id,
        file_sha256(file),
    ):
        raise ValueError(f"{correction}: not a correction of {file}")
    if tuple(found["camera_ids"]) != old.camera_ids:
        raise ValueError(f"{correction}: expected {old.camera_ids}")
    late = np.array([found["frames"], found["frames_per_1000_sec"]], np.float64) / FPS
    if late.shape != (2, len(old.camera_ids)) or late[:, 0].any():
        raise ValueError(f"{correction}: the first camera is the reference")
    return dict(
        offset_sec=(np.array(old.offset_sec) + late[0]).tolist(),
        rate=(np.array(old.rate) + late[1] / 1000).tolist(),
        repeats=found["repeats"],
        replaces=found["replaces"],
        correction_sha256=file_sha256(correction),
    )


def document(
    match: str,
    size: tuple[int, int],
    cameras: Sequence[PinholeCamera],
    off: Mapping[str, list[Row]],
    source: Row,
    lenses: Mapping[str, Sequence[float]] | None = None,
) -> Row:
    """``off`` holds per clip and view either ``px`` or ``turn_deg``, of every ``frame``
    in the row. Without ``frame`` it is one value for the whole clip.

    ``lenses`` holds k1 and k2 (OpenCV) of the cameras whose videos have a lens.
    """
    bent = {} if lenses is None else lenses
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
            | (dict(lens=list(bent[c.camera_id])) if c.camera_id in bent else {})
            for c in cameras
        ],
        off=off,
        source=source,
    )


def every_frame(row: Row, key: str, frames: int) -> NDArray[np.float64]:
    """[own frame, n] the values ``key`` of a row, between the measured frames."""
    values = np.array(row[key], np.float64)
    if not np.isfinite(values).all():
        raise ValueError("The motion is not finite")
    if "frame" not in row:
        return np.tile(values, (frames, 1))
    at = np.array(row["frame"])
    if at[0] != 0 or at[-1] < frames - EVERY:
        raise ValueError("The motion does not cover the clip")
    return np.stack([np.interp(np.arange(frames), at, c) for c in values.T], -1)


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
        self.lenses = {
            v: LensCamera(self.cameras[v], "radial", (c["lens"][0], c["lens"][1]))
            for v, c in enumerate(record["cameras"])
            if "lens" in c
        }
        self.record = record["off"]
        # Without clocks of its own the file leaves those of the pipeline in use.
        self.clock: Row | None = record.get("clock")

    def motion(self, clip: str, frames: int) -> Motion:
        rows = self.record[clip]
        if len(rows) != len(self.cameras):
            raise ValueError(f"{clip}: expected {len(self.cameras)} cameras")
        found = replace(Motion.none(self.cameras, frames), lenses=self.lenses)
        for v, row in enumerate(rows):
            if ("px" in row) == ("turn_deg" in row):
                raise ValueError(f"{clip}: expected either px or turn_deg")
            if "px" in row:
                if v in self.lenses:
                    raise ValueError(f"{clip}: px do not tell on which side of a lens")
                found.shift[v] = every_frame(row, "px", frames)
            else:
                found.turn[v] = np.radians(every_frame(row, "turn_deg", frames))
        return found

    def timed(
        self, pinned: ClipClock, file: Path, start: Sequence[int]
    ) -> tuple[ClipClock, tuple[tuple[int, ...], ...]]:
        """The clock of a clip and, per view, its own frames that repeat a picture.

        ``pinned`` is the clock that the scene used, and ``file`` that of its match.
        ``start`` is the frame of each recording at frame 0 of the clip.
        """
        ids = tuple(c.camera_id for c in self.cameras)
        if self.clock is None:
            return pinned, ((),) * len(ids)
        old = CameraClock.from_document(load_json(file))
        if (self.clock["replaces"], pinned.document["clock_sha256"], ids) != (
            file_sha256(file),
            document_digest(old.document()),
            old.camera_ids,
        ):
            raise ValueError("The clocks replace others than those of the scene")
        clock = {k: self.clock[k] for k in ("offset_sec", "rate")}
        repeats = self.clock["repeats"]
        if any(len(values) != len(ids) for values in clock.values()) or any(
            r["camera_id"] not in ids for r in repeats
        ):
            raise ValueError(f"Expected the clocks of {ids}")
        own = tuple(
            tuple(
                sorted(
                    r["source_frame"] - first
                    for r in repeats
                    if r["camera_id"] == camera
                )
            )
            for camera, first in zip(ids, start, strict=True)
        )
        return ClipClock(pinned.document | clock), own

    def held(self, clip: str, views: Views) -> tuple[Views, Motion]:
        """The detections of the pictures as these cameras would see them."""
        source = views.source
        ids = tuple(c.camera_id for c in self.cameras)
        if (source.camera_ids, source.size) != (ids, self.size):
            raise ValueError(f"{clip}: other cameras than {ids}, {self.size}")
        motion = self.motion(clip, source.num_frames)
        detections, poses = [], []
        for v, (found, pose) in enumerate(
            zip(views.detections, views.poses, strict=True)
        ):
            count = np.diff(found.frame_offsets)
            frame: Rows = np.repeat(np.arange(source.num_frames), count)
            view = np.full(len(frame), v)
            keypoints = pose.keypoints.copy()
            keypoints[..., :2] = motion.held(view, frame, keypoints[..., :2])
            boxes = corners(motion.held, view, frame, found.boxes_xyxy)
            detections.append(replace(found, boxes_xyxy=boxes))
            poses.append(replace(pose, keypoints=keypoints))
        return replace(
            views,
            cameras=self.cameras,
            detections=tuple(detections),
            poses=tuple(poses),
        ), motion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    either = parser.add_mutually_exclusive_group(required=True)
    either.add_argument("--calibration", type=Path, metavar="MATCH_DIR")
    either.add_argument("--solved", type=Path, help=f"a file of {SOLVED}")
    parser.add_argument("--motion", type=Path, help="measured against --calibration")
    parser.add_argument("--clock", type=Path, help=f"with --calibration: {CLOCK}")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.motion is None) != (args.calibration is None):
        parser.error("--calibration and --motion belong together")
    if args.clock is not None and args.calibration is None:
        parser.error("--solved brings its own clocks")
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.solved is not None:
        record = from_solved(args.solved)
    else:
        record = from_motion(args.calibration, args.motion)
        if args.clock is not None:
            record["clock"] = corrected_clock(args.calibration, args.clock)
    save_json(record, args.output)
    MatchCameras(args.output, record["match"])
    print(args.output, file_sha256(args.output))


if __name__ == "__main__":
    main()
