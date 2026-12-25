"""Two walking players, three cameras that fire at different fractions of a frame."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview import filling, players
from src.tasks.mono_scene_fm.multiview.handedness import OTHER
from src.tasks.mono_scene_fm.multiview.inputs import MeijiInputs
from src.tasks.mono_scene_fm.multiview.people import Videos
from src.tasks.mono_scene_fm.multiview.players import (
    Views,
    load_tracked,
    locate,
    player_order,
    save_tracked,
    select_views,
    single_views,
)
from src.tasks.mono_scene_fm.multiview.pose_scores import VITPOSE_H
from src.tasks.mono_scene_fm.multiview.rectify import level
from src.tasks.mono_scene_fm.multiview.skeletons import MeijiSkeletons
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


def joints(time: np.ndarray, speed: float = 5.0) -> np.ndarray:
    """[time, player, 17, 3]. ``speed`` in m/s along X, in opposite directions."""
    walked = speed * np.asarray(time)[:, None] / FPS
    xyz = np.zeros((len(time), 2, 17, 3))
    xyz[..., 0] = SHAPE[:, 0]
    xyz[..., 2] = SHAPE[:, 1]
    xyz[:, 0, :, 0] += walked - 2.5
    xyz[:, 1, :, 0] += 2.0 - walked
    xyz[:, 0, :, 1], xyz[:, 1, :, 1] = -12.0, 11.5
    return xyz


def observations(
    missing: tuple[int, int],
    *,
    alone: bool = False,
    frames: int = FRAMES,
    speed: float = 5.0,
) -> Views:
    """The far player comes first in every second frame. One detection is missing.

    ``alone`` leaves the far player out.
    """
    detections, poses, views = [], [], cameras()
    for v, camera in enumerate(views):
        found = joints(np.arange(frames) - DELAY[v], speed)
        uv, front = camera.project(found.reshape(-1, 3))
        assert front.all()
        uv = uv.reshape(frames, 2, 17, 2)
        boxes, points, counts = [], [], []
        for t in range(frames):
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
                VITPOSE_H,
                "2" * 64,
            )
        )
    source = ClipSource(
        "video_001-clip_000",
        tuple(
            SourceVideo(c, Path(f"{c}.mp4"), "0" * 64, frames, FPS, 1920, 1080)
            for c in CAMERAS
        ),
    )
    return Views(source, views, tuple(detections), tuple(poses))


def chosen(views: Views) -> np.ndarray:
    """[player,view,own frame], told by size: player 0 stands close to cam0 and cam1."""
    frames = views.source.num_frames
    result: np.ndarray = np.full((2, 3, frames), -1)
    for v, found in enumerate(views.detections):
        height = found.boxes_xyxy[:, 3] - found.boxes_xyxy[:, 1]
        frame: np.ndarray = np.repeat(np.arange(frames), np.diff(found.frame_offsets))
        player = ((height > 100) != (v < 2)).astype(int)
        result[player, v, frame] = np.arange(len(frame))
    return result


def test_joints_are_those_of_the_instant_of_cam0(tmp_path: Path) -> None:
    views = observations(missing=(1, 30))
    time = np.arange(FRAMES) + DELAY[:, None]
    result = locate(views, chosen(views), time, fills=None)
    people = result.people
    order = player_order(people)
    truth = joints(np.arange(FRAMES)).transpose(1, 0, 2, 3)
    valid = people.skeleton.valid[order]
    # Left and right of player 0 cannot be compared at frame 29, where cam1 is missing.
    assert np.flatnonzero(result.sides.undecided[0]).tolist() == [29, 59]
    assert valid[1, 5:-5].all() and not valid[0, 29].any()
    assert np.delete(valid[0], 29, 0)[5:-5].all()
    # Reading 0.4 frame on the wrong side would move a joint by 3 to 7 cm.
    error = np.linalg.norm(people.skeleton.positions[order] - truth, axis=-1)
    assert error[valid].max() < 0.005
    # cam1 lacks its frame 30: cam0 frames 28.6 and 29.6 are not bridged.
    seen = people.raw.observed[1][:, order[0]]
    assert np.flatnonzero(~seen[:58]).tolist() == [28, 29]
    assert result.rows[0, 1, 30] == -1
    # Frame 0 of cam1 lies before the first frame of cam0.
    assert np.flatnonzero(result.rows[1, 1] < 0).tolist() == [0]

    selection = select_views(result)
    path = tmp_path / "video_001-clip_000.npz"
    save_tracked(path, result, selection)
    record = dict(clip="video_001-clip_000", sha256=file_sha256(path))
    save_json(dict(clips=[record]), tmp_path / "manifest.json")
    saved = load_tracked(tmp_path, "video_001-clip_000")
    assert saved["joints"][:, 20, 0, 1] == pytest.approx([-12, 11.5], abs=0.005)
    assert saved["body_camera"].shape == (2,)


def test_exchanged_names_reach_neither_the_joints_nor_the_body() -> None:
    views = observations(missing=(-1, -1))
    rows = chosen(views)
    time = np.arange(FRAMES) + DELAY[:, None]
    # The small player of each view, for part of the clip: player 1 in cam0 and cam1
    # together, which outvotes cam2, and player 0 in cam2.
    wrong = [rows[1, 0, 10:40], rows[1, 1, 12:42], rows[0, 2, 20:50]]
    poses = []
    for pose, index in zip(views.poses, wrong, strict=True):
        keypoints = pose.keypoints.copy()
        keypoints[index] = keypoints[index][:, OTHER]
        poses.append(replace(pose, keypoints=keypoints))
    changed = replace(views, poses=tuple(poses))
    result = locate(changed, rows, time, fills=None)
    for fixed, pose in zip(result.sides.views.poses, views.poses, strict=True):
        assert np.array_equal(fixed.keypoints, pose.keypoints)
    order = player_order(result.people)
    skeleton = result.people.skeleton
    truth = joints(np.arange(FRAMES)).transpose(1, 0, 2, 3)
    valid = skeleton.valid[order]
    assert valid[:, 5:-5].all()
    error = np.linalg.norm(skeleton.positions[order] - truth, axis=-1)
    assert error[valid].max() < 0.005


def test_a_long_undecided_stretch_does_not_end_the_player() -> None:
    views = observations(missing=(-1, -1), frames=140, speed=1.5)
    rows = chosen(views)
    # cam1 alone does not find player 1 for 80 frames. The tracker bridges 60.
    rows[1, 1, 31:111] = -1
    time = np.arange(140) + DELAY[:, None]
    result = locate(views, rows, time, fills=None)
    order = player_order(result.people)
    valid = result.people.skeleton.valid[order]
    undecided = result.sides.undecided
    assert np.flatnonzero(undecided[1]).tolist() == [*range(30, 110), 139]
    assert not valid[undecided].any()
    assert not result.people.raw.observed[:, undecided[1], order[1]].any()
    # The body model sees the whole clip, without 2D joints at these times.
    assert result.untold[1, 1, 31:111].all() and result.untold[1].sum() == 3 * 81 - 1
    (body,) = [s for s in select_views(result).selections if s.person_id == 1]
    (request,) = body.requests
    shift = {"cam0": 0, "cam1": 1, "cam2": 0}[body.camera_id]
    lost = np.isin(request.source_frames - shift, np.flatnonzero(undecided[1]))
    assert lost.sum() >= 40
    assert not request.keypoints[lost, :, 2].any()
    assert (request.keypoints[~lost, :, 2] > 0).all()
    assert valid[1, 5:30].all() and valid[1, 110:135].all() and valid[0, 5:135].all()


def test_a_view_that_lies_off_leaves_the_position_of_the_other_two(
    tmp_path: Path,
) -> None:
    views = observations(missing=(-1, -1), speed=1.0)
    rows = chosen(views)
    keypoints = views.poses[1].keypoints.copy()
    # A skeleton that only cam1 sees 0.3 m higher. Much further off, the tracker would
    # already have dropped it.
    found = joints(np.arange(20, 30) - DELAY[1], 1.0)[:, 1] + [0, 0, 0.3]
    uv = views.cameras[1].project(found.reshape(-1, 3))[0]
    keypoints[rows[1, 1, 20:30], :, :2] = uv.reshape(10, 17, 2)
    poses = (views.poses[0], replace(views.poses[1], keypoints=keypoints))
    time = np.arange(FRAMES) + DELAY[:, None]
    result = locate(
        replace(views, poses=(*poses, views.poses[2])),
        rows,
        time,
        fills=None,
    )
    # cam0's frame F reads the frames F + 1 and F + 2 of cam1. Both are wrong for these.
    lost = np.flatnonzero(result.middles[1].astray[1])
    assert lost.tolist() == list(range(19, 28))
    assert not result.middles[1].astray[[0, 2]].any()
    assert not result.middles[0].astray.any()
    path = tmp_path / "video_001-clip_000.npz"
    save_tracked(path, result, select_views(result))
    with np.load(path) as saved:
        assert saved["undecided"][1, lost].all()
        assert not saved["joint_valid"][1, lost].any()
        assert not saved["observed"][:, lost, 1].any()
        assert saved["middle_valid"][1, lost].all()
        hip = saved["hip"][1, lost]
    truth = joints(np.arange(FRAMES), 1.0)[lost, 1][:, [11, 12]].mean(1)
    assert np.abs(hip - truth).max() < 0.01


def test_the_single_view_choice_is_ordered_by_side_of_the_court() -> None:
    views = observations(missing=(-1, -1))
    truth, frame = chosen(views), np.arange(0, FRAMES, 2)

    def arrays(row: dict[str, str], table: dict[str, np.ndarray]) -> dict:
        v = CAMERAS.index(row["camera"])
        slots = np.full((len(frame), 4), -1)
        # Slots 0-1 hold the player on the side of the camera.
        for player in (0, 1):
            slots[:, 2 * int((player == 1) != (v == 2)) + v % 2] = truth[
                player, v, frame
            ]
        return dict(rows=slots)

    source = SimpleNamespace(
        rows=[dict(clip=views.source.clip_id, camera=c) for c in CAMERAS],
        read=lambda row: dict(frame=frame, half_turn=np.array(row["camera"] == "cam2")),
    )
    found = single_views(
        cast(MeijiInputs, source),
        cast(MeijiSkeletons, SimpleNamespace(arrays=arrays)),
        views,
    )
    # The walkers move 8 cm a frame, so the boxes in between match. The last frame
    # follows no second choice.
    assert np.array_equal(found[..., :-1], truth[..., :-1])
    assert (found[..., -1] == -1).all()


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
    monkeypatch.setattr(players, "single_views", lambda source, table, v: chosen(v))
    videos = SimpleNamespace(
        source=lambda name: None, cameras=lambda name: None, sha256="0" * 64
    )

    def run(names: list[str]) -> None:
        players.build(
            cast(Videos, videos),
            tmp_path,
            tmp_path,
            cast(MeijiInputs, None),
            cast(MeijiSkeletons, SimpleNamespace(sha256="0" * 64)),
            names,
            tmp_path / "players",
            fills=None,
        )

    with pytest.raises(ValueError, match="first: .*; last: "):
        run(["first", "good", "last"])
    assert "good frames=60 located=[58, 59] undecided=[2, 1]" in capsys.readouterr().out
    assert not (tmp_path / "players").exists()
    run(["good"])
    assert load_tracked(tmp_path / "players", "good")["rows"].shape == (2, 3, FRAMES)
    manifest = json.loads((tmp_path / "players/manifest.json").read_text())
    assert manifest["version"] == players.VERSION
    assert manifest["fills"] is None and manifest["centre_rule"]["off"] == 0.3


def test_added_skeletons_bring_back_the_time_and_are_recorded(tmp_path: Path) -> None:
    whole = observations(missing=(-1, -1))
    lacking = observations(missing=(1, 30))
    time = np.arange(FRAMES) + DELAY[:, None]
    rows = chosen(lacking)
    rows[1, 0, 12:15] = -1  # the match of the views finds these
    lost = whole.poses[1].keypoints[chosen(whole)[0, 1, 30]]
    given = filling.Drawn(
        VITPOSE_H,
        np.array([0]),
        np.array([0]),
        np.array([1]),
        np.array([30]),
        whole.detections[1].boxes_xyxy[chosen(whole)[0, 1, [30]]],
        lost[None],
        np.array([[True, False, True]]),
        np.array([[28, 30]]),
    )
    plain = locate(lacking, rows, time, fills=None)
    result = locate(lacking, rows, time, fills=given)
    assert plain.undecided[1, 12:15].all() and plain.undecided[0, 29]
    assert not result.undecided[:, 5:-5].any() and not plain.filled.any()
    path = tmp_path / "video_001-clip_000.npz"
    save_tracked(path, result, select_views(result))
    with np.load(path) as saved:
        assert saved["joint_valid"][:, 5:-5].all()
        truth = joints(np.arange(FRAMES)).transpose(1, 0, 2, 3)
        error = np.linalg.norm(saved["joints"] - truth, axis=-1)
        assert error[saved["joint_valid"]].max() < 0.005
        # cam0's frames 28.6 and 29.6 read frame 30 of cam1.
        assert np.flatnonzero(saved["filled"][0]).tolist() == [28, 29]
        assert np.flatnonzero(saved["filled"][1]).tolist() == [12, 13, 14]
        assert saved["rows"][0, 1, 30] == -1 and saved["drawn"][0, 1, 30] == 0
        assert np.array_equal(saved["rows"], plain.rows)
        kinds = saved["fill_source"]
    assert kinds[0, 1, 30] == filling.Source.DRAWN
    assert (kinds[1, 0, 12:15] == filling.Source.MATCHED).all()
    assert (kinds > 0).sum() == 4


def test_nothing_to_add_changes_nothing() -> None:
    views = observations(missing=(-1, -1))
    rows, time = chosen(views), np.arange(FRAMES) + DELAY[:, None]
    none: np.ndarray = np.zeros(0, np.int64)
    nothing = filling.Drawn(
        VITPOSE_H,
        none,
        none,
        none,
        none,
        np.zeros((0, 4), np.float32),
        np.zeros((0, 17, 3), np.float32),
        np.zeros((0, 3), bool),
        none.reshape(0, 2),
    )
    plain, same = (locate(views, rows, time, fills=f) for f in (None, nothing))
    assert np.array_equal(plain.rows, same.rows) and not same.filled.any()
    for name in ("positions", "valid", "inliers", "reprojection_px"):
        a, b = (getattr(r.people.skeleton, name) for r in (plain, same))
        assert np.array_equal(a, b)


def test_a_pose_model_without_registered_scores_stops_the_run() -> None:
    views = observations(missing=(-1, -1))
    poses = tuple(replace(p, model_identity="1" * 64) for p in views.poses)
    time = np.arange(FRAMES) + DELAY[:, None]
    with pytest.raises(ValueError, match="No joint scores are registered"):
        locate(replace(views, poses=poses), chosen(views), time, fills=None)
    mixed = replace(views, poses=(*views.poses[:2], poses[2]))
    with pytest.raises(ValueError, match="one pose model"):
        locate(mixed, chosen(views), time, fills=None)
