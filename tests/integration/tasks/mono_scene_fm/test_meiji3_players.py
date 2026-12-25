"""Two walking players, three cameras that fire at different fractions of a frame."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview import players
from src.tasks.mono_scene_fm.multiview.people import Videos
from src.tasks.mono_scene_fm.multiview.players import (
    Views,
    load_tracked,
    locate,
    player_order,
    save_tracked,
    select_views,
)
from src.tasks.mono_scene_fm.multiview.rectify import level
from src.tasks.mono_scene_fm.multiview.source import CAMERAS, FPS
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

FRAMES = 60
DELAY = np.array([0.0, 1.4, -0.3])  # own frame minus the frame of cam0
# COCO17 of a standing person: x across, z up.
SHAPE = np.array(
    [[0, 1.60], [0.03, 1.63], [-0.03, 1.63], [0.07, 1.60], [-0.07, 1.60],
     [0.18, 1.40], [-0.18, 1.40], [0.24, 1.12], [-0.24, 1.12], [0.26, 0.88],
     [-0.26, 0.88], [0.11, 0.90], [-0.11, 0.90], [0.12, 0.48], [-0.12, 0.48],
     [0.13, 0.10], [-0.13, 0.10]]
)  # fmt: skip


def cameras() -> tuple[PinholeCamera, ...]:
    result = []
    for name, centre, turn, focal in (
        ("cam0", (8.7, -18.6, 2.8), (-31.5, 9), 1000),
        ("cam1", (-6.9, -18.6, 2.9), (21, 8), 1050),
        ("cam2", (0.5, 19.2, 2.7), (180, 6), 1050),
    ):
        R = level(*turn)
        K = np.array([[focal, 0, 960], [0, focal, 540], [0, 0, 1.0]])
        result.append(PinholeCamera(name, K, R, -R @ np.array(centre)))
    return tuple(result)


def joints(time: np.ndarray) -> np.ndarray:
    """[time, player, 17, 3]. 5 m/s along X, in opposite directions."""
    walked = 5 * np.asarray(time)[:, None] / FPS
    xyz = np.zeros((len(time), 2, 17, 3))
    xyz[..., 0] = SHAPE[:, 0]
    xyz[..., 2] = SHAPE[:, 1]
    xyz[:, 0, :, 0] += walked - 2.5
    xyz[:, 1, :, 0] += 2.0 - walked
    xyz[:, 0, :, 1], xyz[:, 1, :, 1] = -12.0, 11.5
    return xyz


def observations(missing: tuple[int, int], *, alone: bool = False) -> Views:
    """The far player comes first in every second frame. One detection is missing.

    ``alone`` leaves the far player out.
    """
    detections, poses, views = [], [], cameras()
    for v, camera in enumerate(views):
        found = joints(np.arange(FRAMES) - DELAY[v])
        uv, front = camera.project(found.reshape(-1, 3))
        assert front.all()
        uv = uv.reshape(FRAMES, 2, 17, 2)
        boxes, points, counts = [], [], []
        for t in range(FRAMES):
            people = [0] if alone else [1, 0] if t % 2 else [0, 1]
            if (v, t) == missing:
                people.remove(0)
            counts.append(len(people))
            for p in people:
                low, high = uv[t, p].min(0) - 8, uv[t, p].max(0) + 8
                boxes.append([*low, *high])
                points.append(np.c_[uv[t, p], np.full(17, 0.9)])
        offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
        rows = np.arange(len(boxes))
        table = np.array(boxes, np.float32)
        score: np.ndarray = np.full(len(boxes), 0.9, np.float32)
        detections.append(
            PersonDetectionOutput(camera.camera_id, offsets, table, score, rows)
        )
        poses.append(
            PersonPoseFeaturesOutput(
                camera.camera_id,
                offsets,
                rows,
                np.array(points, np.float32),
                "1" * 64,
                "2" * 64,
            )
        )
    source = ClipSource(
        "video_001-clip_000",
        tuple(
            SourceVideo(c, Path(f"{c}.mp4"), "0" * 64, FRAMES, FPS, 1920, 1080)
            for c in CAMERAS
        ),
    )
    return Views(source, views, tuple(detections), tuple(poses))


def test_joints_are_those_of_the_instant_of_cam0(tmp_path: Path) -> None:
    views = observations(missing=(1, 30))
    time = np.arange(FRAMES) + DELAY[:, None]
    result = locate(views, time)
    people = result.people
    order = player_order(people)
    truth = joints(np.arange(FRAMES)).transpose(1, 0, 2, 3)
    valid = people.skeleton.valid[order]
    assert valid[:, 5:-5].all()
    # Reading 0.4 frame on the wrong side would move a joint by 3 to 7 cm.
    error = np.linalg.norm(people.skeleton.positions[order] - truth, axis=-1)
    assert error[valid].max() < 0.005
    # cam1 lacks its frame 30: cam0 frames 28.6 and 29.6 are not bridged.
    seen = people.raw.observed[1][:, order[0]]
    assert np.flatnonzero(~seen[:58]).tolist() == [28, 29]
    assert result.rows[0, 1, 30] == -1
    # Frame 0 of cam1 lies before the first frame of cam0.
    assert np.flatnonzero(result.rows[1, 1] < 0).tolist() == [0]

    selection = select_views(views, result.rows)
    path = tmp_path / "video_001-clip_000.npz"
    save_tracked(path, result, selection)
    record = dict(clip="video_001-clip_000", sha256=file_sha256(path))
    save_json(dict(clips=[record]), tmp_path / "manifest.json")
    saved = load_tracked(tmp_path, "video_001-clip_000")
    assert saved["joints"][:, 20, 0, 1] == pytest.approx([-12, 11.5], abs=0.005)
    assert saved["body_camera"].shape == (2,)


def test_one_run_names_every_clip_without_two_players(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    views = observations(missing=(1, 30))
    alone = observations(missing=(1, 30), alone=True)
    monkeypatch.setattr(
        players,
        "read_views",
        lambda store, source, cameras: (
            views if store.name == "good" else alone,
            "0" * 64,
        ),
    )
    for name in ("first", "good", "last"):
        np.savez(
            tmp_path / f"{name}.npz",
            view_frame=(np.arange(FRAMES) + DELAY[:, None])[None],
        )
    (tmp_path / "manifest.json").write_text("{}")
    videos = SimpleNamespace(
        source=lambda name: None, cameras=lambda name: None, sha256="0" * 64
    )

    def run(names: list[str]) -> None:
        players.build(
            cast(Videos, videos), tmp_path, tmp_path, names, tmp_path / "players"
        )

    with pytest.raises(ValueError, match="first: .*; last: "):
        run(["first", "good", "last"])
    assert "good 60 [60, 60]" in capsys.readouterr().out
    assert not (tmp_path / "players").exists()
    run(["good"])
    assert load_tracked(tmp_path / "players", "good")["rows"].shape == (2, 3, FRAMES)
