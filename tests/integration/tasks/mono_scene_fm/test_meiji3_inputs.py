"""A mark in a lens video must land where the camera of the FM example puts it."""

from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview import inputs
from src.tasks.mono_scene_fm.multiview.lens import LensCamera
from src.tasks.mono_scene_fm.multiview.rectify import (
    Calibration,
    convert,
    describe,
    level,
)
from src.tasks.mono_scene_fm.multiview.rectify import media as media_path
from src.tasks.mono_scene_fm.multiview.source import CAMERAS, Clip
from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

FRAMES = 3
# One court point per source frame. The example keeps every second frame.
POINTS = np.array([[-2.0, -6, 1], [2.5, -4, 1], [-3, 3, 1]])


def lenses() -> tuple[LensCamera, ...]:
    result = []
    for name, centre, turn, focal, model, k in (
        ("cam0", (8.7, -18.6, 2.8), (-28, 14), 628, "fisheye", (0.057, -0.018)),
        ("cam1", (-6.9, -18.6, 2.9), (21, 8), 1400, "radial", (-0.02, 0.0)),
        ("cam2", (0.5, 19.2, 2.7), (180, 6), 1400, "radial", (0.01, 0.0)),
    ):
        R = level(*turn)
        K = np.array([[focal, 0, 960], [0, focal, 540], [0, 0, 1.0]])
        pinhole = PinholeCamera(name, K, R, -R @ np.array(centre))
        result.append(LensCamera(pinhole, model, k))
    return tuple(result)


def film(path: Path, camera: LensCamera) -> None:
    uv, front = camera.project(POINTS)
    assert front.all()
    with av.open(str(path), "w") as writer:
        stream = writer.add_stream("libx264", rate=Fraction(60000, 1001))
        stream.width, stream.height, stream.pix_fmt = 1920, 1080, "yuv420p"
        stream.options = dict(crf="16", preset="ultrafast")
        for point in uv:
            planes: np.ndarray = np.full((1620, 1920), 128, np.uint8)
            planes[:1080] = 30
            # OpenCV reads the centre in 1/16 px.
            centre = tuple(int(x) for x in np.rint(point * 16))
            cv2.circle(planes[:1080], centre, 12 * 16, 220, -1, cv2.LINE_AA, 4)
            writer.mux(
                stream.encode(av.VideoFrame.from_ndarray(planes, format="yuv420p"))
            )
        writer.mux(stream.encode())


@pytest.fixture
def version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[inputs.MeijiInputs, Path]:
    cameras = lenses()
    media = []
    for camera in cameras:
        path = tmp_path / f"{camera.pinhole.camera_id}.mp4"
        film(path, camera)
        media.append(FileRef(path, file_sha256(path)))
    clip = Clip(
        "video_001/clip_004",
        (0, 0, 0),
        np.full((3, FRAMES, 2), np.nan),
        tuple(media),
        (),
    )
    calibration, videos = Calibration({"video_001": cameras}), tmp_path / "videos"
    convert(calibration, videos, (clip, 0))
    # A warp costs seconds. Only the fisheye runs it, the others are filmed lens-free.
    for view in calibration.views("video_001")[1:]:
        film(
            videos / media_path(clip.name, view.camera_id),
            LensCamera(view, "radial", (0.0, 0.0)),
        )
    save_json(describe(calibration, videos, [clip]), videos / "manifest.json")
    monkeypatch.setattr(inputs, "EXAMPLES", 3)
    output = tmp_path / "inputs"
    digest = inputs.build(videos, file_sha256(videos / "manifest.json"), output)
    return inputs.MeijiInputs(output, videos, digest=digest), videos


def test_marks_follow_the_pinhole_camera_of_the_example(
    version: tuple[inputs.MeijiInputs, Path],
) -> None:
    source, videos = version
    assert [r["camera"] for r in source.rows] == list(CAMERAS)
    grid = np.stack(np.meshgrid(np.arange(768), np.arange(448)), -1)
    for row in source.rows:
        table = source.read(row)
        assert table["frame"].tolist() == [0, 2]
        rgb = source.decode(row, table)
        view = PinholeCamera("view", table["K"], table["R"], table["t"])
        # The camera behind +Y sees the court turned by half a circle.
        turn = [-1, -1, 1] if row["camera"] == "cam2" else [1, 1, 1]
        expected, _ = view.project(POINTS[table["frame"]] * turn)
        for picture, point in zip(rgb, expected, strict=True):
            weight = picture[..., 1].astype(float) - 60
            weight = weight.clip(0)
            found = (grid * weight[..., None]).sum((0, 1)) / weight.sum()
            assert found == pytest.approx(point, abs=0.4)

    # The right name with the bytes of another camera is refused.
    row, other = source.rows[:2]
    (videos / row["media"]).write_bytes((videos / other["media"]).read_bytes())
    with pytest.raises(ValueError, match="(?i)sha|digest|hash|mismatch"):
        source.decode(row, source.read(row))
