"""Lens-free 1920x1080 videos of the three cameras. Everything later reads only these.

The centre of a camera never moves, so the picture stays a true pinhole view of the
same court. cam1 and cam2 keep their direction. cam0 also turns: its lens looks past the
near player's side and spreads the court over few pixels.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

from ..generate_dataset.inputs import STEP, TIME_BASE, display_pts
from .lens import Array, LensCamera
from .source import CAMERAS, SIZE, Clip, load

VERSION = "meiji3-rectified-v1"
BALLS_SHA = "13ffe9282a33430ecbd652ce7719e366c642e4dd92485875fbcc817161adb6f8"
# video_000/clip_000 has no serve and video_002/clip_001 almost no ball (E028).
EXCLUDED = ("video_000/clip_000", "video_002/clip_001")
FOCAL = {"cam0": 1000.0, "cam1": 1050.0, "cam2": 1050.0}
TURN = {"cam0": (-31.5, 9.0)}  # azimuth from +Y towards +X and pitch down, degrees
CENTRE = (960.0, 540.0)


def level(azimuth: float, down: float) -> Array:
    """World to camera, with a level horizon."""
    a, p = np.radians([azimuth, down])
    forward = np.array([np.sin(a) * np.cos(p), np.cos(a) * np.cos(p), -np.sin(p)])
    right = np.array([np.cos(a), -np.sin(a), 0.0])
    return np.stack([right, np.cross(forward, right), forward])


def virtual(camera: LensCamera) -> PinholeCamera:
    p = camera.pinhole
    f = FOCAL[p.camera_id]
    turn = TURN.get(p.camera_id)
    R = p.rotation if turn is None else level(*turn)
    K = np.array([[f, 0, CENTRE[0]], [0, f, CENTRE[1]], [0, 0, 1]])
    return PinholeCamera(p.camera_id, K, R, -R @ p.center)


def transfer(uv: Array, camera: LensCamera, view: PinholeCamera) -> Array:
    """Measured source pixels [N, 2] in the lens-free view. NaN behind it."""
    K = camera.pinhole.intrinsic
    ideal = np.c_[camera.ideal(uv), np.ones(len(uv))]
    turn = view.rotation @ camera.pinhole.rotation.T
    ray = ideal @ (view.intrinsic @ turn @ np.linalg.inv(K)).T
    with np.errstate(invalid="ignore", divide="ignore"):
        result: Array = np.where(ray[:, 2:] > 0, ray[:, :2] / ray[:, 2:], np.nan)
    return result


def sampling(camera: LensCamera, view: PinholeCamera) -> NDArray[np.float32]:
    """Source pixel [1080, 1920, 2] shown at every pixel of the view."""
    u, v = np.meshgrid(*(np.arange(n, dtype=float) for n in SIZE))
    pixels = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3)
    rays = pixels @ np.linalg.inv(view.intrinsic).T @ view.rotation
    uv, front = camera.project(view.center + rays)
    if not front.all():
        raise ValueError("The view looks behind the lens camera")
    return uv.reshape(*SIZE[::-1], 2).astype(np.float32)


@dataclass(frozen=True)
class Calibration:
    """The shared cameras of the published ball version, by recording."""

    lenses: dict[str, tuple[LensCamera, ...]]

    @classmethod
    def read(cls, balls: Path) -> Calibration:
        manifest = FileRef(balls / "manifest.json", BALLS_SHA).read_json()
        digest = manifest["files"]["calibration.json"]
        document = FileRef(balls / "calibration.json", digest).read_json()
        return cls(
            {
                recording: tuple(
                    LensCamera(
                        PinholeCamera(c, *(np.array(views[c][k]) for k in "KRt")),
                        views[c]["lens"],
                        tuple(views[c]["k"]),
                    )
                    for c in CAMERAS
                )
                for recording, views in document.items()
            }
        )

    def views(self, recording: str) -> tuple[PinholeCamera, ...]:
        return tuple(virtual(c) for c in self.lenses[recording])


def resample(
    planes: NDArray[np.uint8], table: NDArray[np.float32], half: NDArray[np.float32]
) -> NDArray[np.uint8]:
    """One planar yuv420p picture [1620, 1920]. Black outside the source picture."""
    width, height = SIZE
    luma = planes[:height]
    chroma = planes[height:].reshape(2, height // 2, width // 2)
    x, y = np.moveaxis(table, -1, 0)
    warped = [cv2.remap(luma, x, y, cv2.INTER_CUBIC, borderValue=16)]
    x, y = np.moveaxis(half, -1, 0)
    for plane in chroma:
        warped.append(cv2.remap(plane, x, y, cv2.INTER_CUBIC, borderValue=128))
    rows = [np.asarray(w, np.uint8).reshape(-1, width) for w in warped]
    return np.concatenate(rows)


def write(source: Path, table: NDArray[np.float32], output: Path, count: int) -> None:
    """One output frame per source frame. A stopped run leaves only a .part file."""
    output.parent.mkdir(parents=True, exist_ok=True)
    part = output.with_suffix(".part.mp4")
    # A chroma sample lies at the centre of its four luma samples.
    corners = table[::2, ::2] + table[1::2, ::2] + table[::2, 1::2] + table[1::2, 1::2]
    half = ((corners / 4 - 0.5) / 2).astype(np.float32)
    done = 0
    with av.open(str(source)) as reader, av.open(str(part), "w") as writer:
        stream = writer.add_stream("libx264", rate=Fraction(TIME_BASE, STEP))
        stream.width, stream.height = SIZE
        stream.pix_fmt = "yuv420p"
        stream.options = dict(crf="16", preset="veryfast", threads="1")
        for frame in reader.decode(reader.streams.video[0]):
            if (frame.width, frame.height) != SIZE or frame.format.name != "yuv420p":
                raise ValueError(f"Unexpected picture: {source}")
            planes = np.asarray(frame.to_ndarray(), np.uint8)
            planes = resample(planes, table, half)
            writer.mux(
                stream.encode(av.VideoFrame.from_ndarray(planes, format="yuv420p"))
            )
            done += 1
        writer.mux(stream.encode())
    if done != count:
        raise ValueError(f"{source}: decoded {done} of {count} frames")
    display_pts(part, count)
    part.replace(output)


def media(name: str, camera: str) -> str:
    return f"media/{name.replace('/', '-')}/{camera}.mp4"


def convert(calibration: Calibration, output: Path, job: tuple[Clip, int]) -> None:
    cv2.setNumThreads(1)
    clip, index = job
    target = output / media(clip.name, CAMERAS[index])
    if target.exists():
        return
    lens = calibration.lenses[clip.recording][index]
    table = sampling(lens, virtual(lens))
    write(clip.media[index].verify(), table, target, clip.uv.shape[1])
    print(target.relative_to(output), clip.uv.shape[1], flush=True)


def describe(calibration: Calibration, output: Path, clips: Sequence[Clip]) -> Any:
    """The manifest marks a complete version. It is written last and never replaced."""
    cameras = {
        recording: {
            v.camera_id: dict(
                K=v.intrinsic.tolist(), R=v.rotation.tolist(), t=v.translation.tolist()
            )
            for v in calibration.views(recording)
        }
        for recording in calibration.lenses
    }
    rows = []
    for clip in clips:
        for camera, original in zip(CAMERAS, clip.media, strict=True):
            path = output / media(clip.name, camera)
            display_pts(path, clip.uv.shape[1])
            rows.append(
                dict(
                    clip=clip.name,
                    camera=camera,
                    media=media(clip.name, camera),
                    num_frames=clip.uv.shape[1],
                    sha256=file_sha256(path),
                    source_sha256=original.sha256,
                )
            )
    return dict(
        schema_version=1,
        version=VERSION,
        balls_sha256=BALLS_SHA,
        code_sha256=file_sha256(Path(__file__)),
        cameras=cameras,
        videos=rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="data/ and archive/")
    parser.add_argument("--balls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="resumable")
    parser.add_argument("--clips", nargs="+", help="only these, without a manifest")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    manifest = args.output / "manifest.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    calibration = Calibration.read(args.balls)
    clips = [c for c in load(args.root, args.clips) if c.name not in EXCLUDED]
    jobs = [(clip, index) for clip in clips for index in range(len(CAMERAS))]
    with ProcessPoolExecutor(args.workers) as pool:
        for _ in pool.map(partial(convert, calibration, args.output), jobs):
            pass
    if args.clips is None:
        save_json(describe(calibration, args.output, clips), manifest)
        print(json.dumps(dict(sha256=file_sha256(manifest), videos=len(jobs))))


if __name__ == "__main__":
    main()
