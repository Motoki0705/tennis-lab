"""The calibration file of a match: what it accepts, and what it refuses to guess."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.tennis_scene.camera_calibration import (
    CalibratedCamera,
    CameraCalibration,
    FrameClock,
    camera_corrections,
    load_camera_calibration,
    save_camera_calibration,
)
from src.tennis_scene.camera_clock import CameraClock
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_pipeline.geometry import build_camera_clock
from src.utils.geometry.lens import LensCamera, LensFreeView
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import load_json, write_json_atomic

SIZE = (1920, 1080)


def camera(name: str, clock: FrameClock, focal: float = 1050.0) -> CalibratedCamera:
    K = np.array([[focal, 0, 960], [0, focal, 540], [0, 0, 1.0]])
    pose = (np.eye(3), np.array([0.1, 0.2, 0.3]))
    lens = LensCamera(PinholeCamera(name, K, *pose), "radial", (-0.03, 0.01))
    return CalibratedCamera(LensFreeView(lens, PinholeCamera(name, K, *pose)), clock)


def calibration(focal: float = 1050.0) -> CameraCalibration:
    return CameraCalibration(
        "match_005",
        SIZE,
        (
            camera("cam0", FrameClock(0.0, 0.0, 28309.0)),
            camera("cam1", FrameClock(2906.304, -2.0e-5, 28309.0), focal),
        ),
        {"name": "meiji3-ball3d-v1"},
    )


@pytest.fixture
def layout(tmp_path: Path) -> MatchLayout:
    layout = MatchLayout(tmp_path / "match_005")
    layout.root.mkdir()
    return layout


def test_a_saved_calibration_comes_back_unchanged(layout: MatchLayout) -> None:
    digest = save_camera_calibration(layout, calibration())
    loaded = load_camera_calibration(layout)
    assert loaded is not None and loaded.document() == calibration().document()
    found = camera_corrections(layout, ["cam0", "cam1"], SIZE)
    assert found is not None
    assert [c.correction.view.camera_id for c in found] == ["cam0", "cam1"]
    assert found[1].manifest() == {
        "calibration_sha256": digest,
        "K": [[1050.0, 0.0, 960.0], [0.0, 1050.0, 540.0], [0.0, 0.0, 1.0]],
        "R": np.eye(3).tolist(),
        "t": [0.1, 0.2, 0.3],
    }


def test_a_match_without_a_calibration_keeps_its_pictures(layout: MatchLayout) -> None:
    assert load_camera_calibration(layout) is None
    assert camera_corrections(layout, ["cam0", "cam1"], SIZE) is None


def test_an_existing_calibration_is_not_replaced(layout: MatchLayout) -> None:
    first = save_camera_calibration(layout, calibration())
    assert save_camera_calibration(layout, calibration()) == first
    with pytest.raises(FileExistsError):
        save_camera_calibration(layout, calibration(focal=1051.0))


@pytest.mark.parametrize(
    "ids,size,message",
    [
        (["cam0", "cam1", "cam2"], SIZE, "cameras differ"),
        (["cam1", "cam0"], SIZE, "cameras differ"),
        (["cam0", "cam1"], (1280, 720), "calibrated for 1920x1080"),
    ],
)
def test_clips_must_fit_the_calibration(
    layout: MatchLayout, ids: list[str], size: tuple[int, int], message: str
) -> None:
    save_camera_calibration(layout, calibration())
    with pytest.raises(ValueError, match=message):
        camera_corrections(layout, ids, size)


@pytest.mark.parametrize(
    "change,message",
    [
        ({"match_id": "match_006"}, "belongs to match_006"),
        ({"schema_version": 2}, "Unsupported"),
        ({"comment": "by hand"}, "unknown or changed fields"),
    ],
)
def test_a_file_that_is_not_ours_is_refused(
    layout: MatchLayout, change: dict[str, object], message: str
) -> None:
    save_camera_calibration(layout, calibration())
    path = layout.camera_calibration_json
    write_json_atomic(path, {**load_json(path), **change})
    with pytest.raises(ValueError, match=message):
        load_camera_calibration(layout)


def test_the_clock_gives_the_fractional_frame_of_another_camera() -> None:
    clock = FrameClock(offset=10.25, rate=1e-3, origin=1000.0)
    # 2000 + 10.25 + 0.001 * 1000
    assert clock.frame(2000.0) == pytest.approx(2011.25)
    assert clock.frame(np.array([1000.0, 0.0])) == pytest.approx([1010.25, 9.25])
    with pytest.raises(ValueError, match="reference of the clocks"):
        CameraCalibration(
            "match_005", SIZE, (camera("cam0", clock), camera("cam1", clock)), {"a": 1}
        )


FPS = 60000 / 1001


def clip(start: float, offsets: tuple[float, float] = (0.4, 48.9)) -> dict[str, Any]:
    """The timing of one exported clip, with the nearest source frame of each camera."""
    return {
        "camera_ids": ["cam0", "cam1"],
        "num_frames": 300,
        "fps": FPS,
        "global_start_sec": start,
        "cameras": [
            {
                "camera_id": name,
                "offset_sec": offset,
                "source_fps": FPS,
                "source_frame_start": round((start + offset) * FPS),
                "source_frame_end": round((start + offset) * FPS) + 299,
            }
            for name, offset in zip(("cam0", "cam1"), offsets, strict=True)
        ],
    }


def test_the_clock_of_a_match_reproduces_the_calibrated_frames() -> None:
    measured = calibration()
    for start in (3.0, 700.0):
        manifest = clip(start)
        first, second = (c["source_frame_start"] for c in manifest["cameras"])
        positions = (
            measured.match_clock(manifest).for_clip(manifest).frame_positions()
        )
        # Frame n of cam0 is frame n + 2906.304 - 2e-5 (n - 28309) of cam1.
        n = first + np.arange(300)
        expected = n + 2906.304 - 2e-5 * (n - 28309) - second
        inside = (expected >= 0) & (expected <= 299)
        assert inside.sum() > 290
        assert positions[0] == pytest.approx(np.arange(300), abs=1e-6)
        assert positions[1][inside] == pytest.approx(expected[inside], abs=1e-6)
        assert np.isnan(positions[1][~inside]).all()


def test_a_calibrated_match_does_not_estimate_its_clock(
    layout: MatchLayout, tmp_path: Path
) -> None:
    def clips(*manifests: dict[str, Any]) -> list[Any]:
        paths = [tmp_path / f"{index}.json" for index in range(len(manifests))]
        for path, manifest in zip(paths, manifests, strict=True):
            path.write_text(json.dumps(manifest))
        return [
            SimpleNamespace(inputs=SimpleNamespace(manifest_path=path))
            for path in paths
        ]

    save_camera_calibration(layout, calibration())
    layout.camera_clock_json.parent.mkdir(parents=True)
    build_camera_clock(layout, clips(clip(3.0), clip(700.0)), {})
    saved = CameraClock.from_document(load_json(layout.camera_clock_json))
    assert saved == calibration().match_clock(clip(3.0))
    assert saved.applied and saved.report["method"] == "camera_calibration"
    with pytest.raises(ValueError, match="different camera offsets"):
        build_camera_clock(layout, clips(clip(3.0), clip(700.0, (0.4, 48.0))), {})
