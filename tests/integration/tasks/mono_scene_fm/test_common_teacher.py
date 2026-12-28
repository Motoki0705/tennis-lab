"""Both teachers of one comparison: from the files of the 3D to the training data."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.ball.store import DP_SHA
from src.tasks.mono_scene_fm.ball.store import MANIFEST_SHA as BALL_SHA
from src.tasks.mono_scene_fm.features.inputs import MODEL, REVISION, VideoInputs
from src.tasks.mono_scene_fm.features.runtime import MODEL_SHA
from src.tasks.mono_scene_fm.features.store import bind_version, metadata, save_example
from src.tasks.mono_scene_fm.generate_dataset import common
from src.tasks.mono_scene_fm.generate_dataset.improved import Directories, Improved
from src.tasks.mono_scene_fm.generate_dataset.inputs import (
    CAMERAS,
    SOURCE_SIZE,
    calibration,
)
from src.tasks.mono_scene_fm.multiview import match_ball, match_cameras, placement
from src.tasks.mono_scene_fm.skeleton.store import MANIFEST_SHA as SKELETON_SHA
from src.tasks.mono_scene_fm.training.data import (
    COMMON_NEW,
    COMMON_OLD,
    CommonTeacher,
    load_dataset,
)
from src.tasks.mono_scene_fm.training.timing import train_statistics
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json
from tests.integration.tasks.mono_scene_fm.test_fm_lifecycle import config

CLIPS = {"clip_035": "train", "clip_057": "train", "clip_001": "val"}
F = 12  # own frames, and six times of the model
TIME = np.arange(0, F, 2)
# Players 0 and 2 stand at -Y. The slots of cam0 and cam1, then of cam2 and cam3.
PLACES = np.array([[-3.0, -11, 1], [2, 12, 1], [3, -6, 1], [-2, 5, 1]], np.float32)
SLOTS = ((0, 2, 1, 3), (1, 3, 0, 2))
STORED = (3, 1, 0, 2)  # the order of the players in the improved 3D


def cameras(moved: float) -> list[PinholeCamera]:
    """Two behind each baseline. ``moved`` metres tell two calibrations apart."""
    K = np.array([[1000.0, 0, 960], [0, 1000, 540], [0, 0, 1]])
    result = []
    for v, name in enumerate(CAMERAS):
        side = -1 if v < 2 else 1
        R = np.array([[-side, 0, 0], [0, 0, -1], [0, -side, 0]], np.float64)
        centre = np.array([v + moved, side * 20.0, 5])
        result.append(PinholeCamera(name, K, R, -R @ centre))
    return result


@dataclass
class Files:
    root: Path
    source: VideoInputs
    features: Path

    @property
    def paths(self) -> Directories:
        names = ("placed", "ball", "players", "cameras.json")
        return Directories(*(self.root / name for name in names))

    def improved(self, shift: float = 0.0) -> Improved:
        """Write the 3D. ``shift`` metres change all its values."""
        for name in ("placed", "ball", "players"):
            shutil.rmtree(self.root / name, ignore_errors=True)
            (self.root / name).mkdir()
        record = dict(
            version=match_cameras.VERSION,
            match="match_001",
            size=list(SOURCE_SIZE),
            cameras=[
                dict(
                    camera_id=c.camera_id,
                    K=c.intrinsic.tolist(),
                    R=c.rotation.tolist(),
                    t=c.translation.tolist(),
                )
                for c in cameras(0.1)
            ],
            off={clip: [dict(px=[0, 0])] * 4 for clip in CLIPS},
        )
        save_json(record, self.paths.cameras)
        digest = dict(cameras_sha256=file_sha256(self.paths.cameras))
        rows: dict[str, list] = dict(placed=[], ball=[])
        for clip in CLIPS:
            position = np.repeat(PLACES[list(STORED)][:, None], F, 1) + shift
            valid: np.ndarray = np.ones((4, F), bool)
            valid[STORED.index(0), 4] = False  # player 0 has no pose there
            xyz = np.zeros((4, F, 3), np.float32) + shift
            xyz[..., 1] = np.arange(F)
            seen: np.ndarray = np.ones((4, F), bool)
            seen[:, 8] = False
            arrays = dict(
                placed=dict(
                    position=position,
                    yaw=np.zeros((4, F), np.float32),
                    global_orient=np.zeros((4, F, 3), np.float32),
                    body_pose=np.zeros((4, F, 63), np.float32),
                    betas=np.zeros((4, 10), np.float32),
                    scale=np.full(4, 1 + shift, np.float32),
                    valid=valid,
                    position_valid=np.ones((4, F), bool),
                    off_hips=np.zeros((4, F), bool),
                    joints=np.repeat(position[:, :, None], 17, 2),
                    joint_valid=np.repeat(valid[:, :, None], 17, 2),
                    body_camera=np.zeros(4, np.int8),
                ),
                ball=dict(
                    view_frame=np.tile(np.arange(F, dtype=float), (4, 1, 1)),
                    ball_3d=xyz,
                    valid=seen,
                ),
            )
            for name, values in arrays.items():
                path = self.root / name / f"match_001-{clip}.npz"
                np.savez(path, **values)
                record = dict(clip=f"match_001-{clip}", sha256=file_sha256(path))
                rows[name].append(record)
        ball = save_json(
            dict(
                version=match_ball.VERSION,
                match="match_001",
                clips=rows["ball"],
                **digest,
            ),
            self.root / "ball/manifest.json",
        )
        players = save_json(
            dict(match="match_001", **digest), self.root / "players/manifest.json"
        )
        save_json(
            dict(
                version=placement.VERSION,
                balls_sha256=file_sha256(ball),
                players_sha256=file_sha256(players),
                clips=rows["placed"],
            ),
            self.root / "placed/manifest.json",
        )
        return Improved(self.paths)

    def reviewed(self, monkeypatch, val: float = 0.0, hidden: float = 0.0) -> Path:
        """Write the old teacher. ``val`` changes that split, ``hidden`` what has no
        common weight."""
        directory = self.source.inputs.parent / "teacher"
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir()
        rows = []
        for row in self.source.rows:
            view = CAMERAS.index(row["camera"])
            slots, n = list(SLOTS[view // 2]), len(TIME)
            turn = [1, 1, 1] if view < 2 else [-1, -1, 1]
            position = np.tile(PLACES[slots] * turn, (n, 1, 1)).astype(np.float32)
            position[..., 0] += 0.05 * np.arange(n)[:, None]
            ball: np.ndarray = np.zeros((n, 3), np.float32)
            ball[:, 1] = TIME
            valid: np.ndarray = np.ones((n, 4), bool)
            valid[1, 1] = False
            position[1, 1] += hidden
            ball[4] += hidden  # frame 8: the improved ball is missing
            if row["split"] == "val":
                position, ball = position + val, ball + val
            six = np.tile(np.array([1, 0, 0, 0, 1, 0], np.float32), (n, 4, 22, 1))
            # The improved pose of player 0 is missing at frame 4.
            turned = [
                np.cos(hidden),
                np.sin(hidden),
                0,
                -np.sin(hidden),
                np.cos(hidden),
                0,
            ]
            six[2, slots.index(0)] = turned
            arrays = dict(
                frame=TIME,
                ball_3d=ball,
                ball_weight=np.ones(n, np.float32),
                ball_intervals=np.array([[0, 9]], np.int32),
                event_frame=np.array([3.0]),
                event_kind=np.array(["shot"]),
                event_in_point=np.array([True]),
                player_position=position,
                root_6d=six[:, :, 0],
                body_6d=six[:, :, 1:],
                smpl_betas=np.zeros((4, 10), np.float32),
                scale=np.ones(4, np.float32),
                player_smpl_valid=valid,
                player_weight=valid.astype(np.float32),
                player_kp_3d=np.repeat(position[:, :, None], 17, 2),
                player_kp_3d_vis=np.repeat(valid[:, :, None], 17, 2),
                player_track_ids=np.array(slots) + 5,
                body_camera=np.zeros(4, np.int8),
                body_camera_matches=np.full(4, view == 0),
            )
            np.savez(directory / row["file"], **arrays)
            rows.append(
                dict(
                    row,
                    sha256=file_sha256(directory / row["file"]),
                    valid_players=int(valid.sum()),
                    ball_frames=n,
                )
            )
        path = save_json(
            dict(version="reviewed", examples=rows), directory / "manifest.json"
        )
        monkeypatch.setattr(common, "TEACHER", file_sha256(path))
        return directory

    def build(self, name: str, improved: Improved, **play) -> Path:
        teacher = self.source.inputs.parent / "teacher"
        doc = common.provisional_play(teacher, improved.sources.model_dump())
        path = self.root / f"{name}.json"
        path.write_text(json.dumps({**doc, **play}))
        common.build(self.source, teacher, improved, path, self.root / name)
        return self.root / name

    def load(self, teacher: Path, version: str | None, smoke: bool = True):
        return load_dataset(
            self.source, self.features, teacher, smoke=smoke, teacher_version=version
        )


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Files:
    # Only the pinned index of match_001 is replaced, by three short clips.
    source = VideoInputs.__new__(VideoInputs)
    source.inputs = tmp_path / "inputs"
    source.inputs.mkdir()
    source.rows = []
    features = tmp_path / "v1"
    identity = dict(
        version="v1",
        revision=REVISION,
        model=MODEL,
        model_files_sha256=MODEL_SHA,
        frozen=dict(trainable=0, training_modules=0),
    )
    bind_version(features, identity)
    k = np.arange(0, len(TIME), 2)
    for clip, split in CLIPS.items():
        for camera in cameras(0):
            name = f"{clip}-{camera.camera_id}.npz"
            table = dict(
                frame=TIME,
                pts=TIME * 1001,
                num_frames=np.array(F),
                patch_center_s=(k + k + 1) / 60,
                **calibration(camera),
            )
            np.savez(source.inputs / name, **table)
            row = dict(
                clip=clip,
                camera=camera.camera_id,
                split=split,
                file=name,
                frames=len(TIME),
                sha256=file_sha256(source.inputs / name),
            )
            source.rows.append(row)
            if split == "train" and camera.camera_id == "cam0":
                extra = dict(
                    video_grid_thw=[[3, 28, 48]],
                    video_tokens=1008,
                    tokens=1036,
                    input_ids_sha256="f" * 64,
                    seconds=2.0,
                    peak_allocated=0,
                    peak_reserved=0,
                )
                grid = torch.zeros(3, 14, 24, 2048, dtype=torch.bfloat16)
                meta = dict(metadata(row, table, identity), **extra)
                save_example(features, grid, meta)
    found = Files(tmp_path, source, features)
    found.reviewed(monkeypatch)
    return found


def test_both_bundles_reach_training_with_one_set_of_weights(files: Files) -> None:
    root = files.build("one", files.improved(0.01))
    old, new = (files.load(root / v / "teacher", v) for v in (COMMON_OLD, COMMON_NEW))
    assert old.stats is not None and new.stats is not None
    for a, b in zip(old.train, new.train, strict=True):
        for x, y in zip(a.weights(), b.weights(), strict=True):
            assert torch.equal(x, y)
        # Frame 8 has no improved ball, frame 10 is after the point.
        assert a.weights().ball.tolist() == [1, 1, 1, 1, 0, 0]
        assert a.weights().players.T.tolist() == [
            [1, 1, 0, 1, 1, 1],
            [1, 0, 1, 1, 1, 1],
            [1] * 6,
            [1] * 6,
        ]
        # At frame 4 the improved 3D has only the position of player 0.
        assert a.pelvis_weight()[2, 0] == b.pelvis_weight()[2, 0] == 1
        assert a.target().players[0, 0, 0] == -3
        assert b.target().players[0, 0, 0] == pytest.approx(-2.99)
        # Each has the camera of its own calibration, 0.1 m apart.
        assert a.camera().center == pytest.approx([0, -20, 5])
        assert b.camera().center == pytest.approx([0.1, -20, 5])
    for a, b in zip(old.stats[:2], new.stats[:2], strict=True):
        assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    # Slot 2 holds x = 3 in two views and x = 2 in two, and has no pose at time 1.
    assert old.stats.mean.players[1, 0] == pytest.approx(2.5 + 0.05 * 14 / 5)

    cfg = config("smoke", ema_decay=None, schedule="constant")
    matching = cfg.model_copy(update=dict(teacher_version=COMMON_NEW))
    assert new.bind(matching).teacher_version == COMMON_NEW
    for data, other in (
        (new, cfg),
        (old, matching),
        (replace(new, stats=None), matching),
    ):
        with pytest.raises(ValueError, match="Teacher configuration"):
            data.bind(other)
    # The timing of the updates takes the same statistics as the training.
    assert train_statistics(matching, new, new.train) is new.stats
    with pytest.raises(ValueError, match="one set of statistics"):
        train_statistics(matching, replace(new, stats=None), new.train)
    with pytest.raises(ValueError, match="temporal"):
        new.bind(matching.model_copy(update=dict(temporal_weight=0.1)))
    with pytest.raises(ValueError, match="confirmed"):
        new.bind(matching.model_copy(update=dict(purpose="production")))
    with pytest.raises(ValueError, match="confirmed"):
        files.load(root / COMMON_NEW / "teacher", COMMON_NEW, smoke=False)
    # Not without its version, and not as the other one.
    with pytest.raises(ValueError, match="unreviewed"):
        files.load(root / COMMON_NEW / "teacher", None)
    with pytest.raises(ValueError, match="expected the teacher"):
        files.load(root / COMMON_NEW / "teacher", COMMON_OLD)


def test_statistics_need_only_the_common_times_of_the_reviewed_train_set(
    files: Files, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = files.build("one", files.improved())
    files.reviewed(monkeypatch, val=0.2, hidden=0.3)
    second = files.build("two", files.improved(0.02))
    digest = {
        file_sha256(p) for p in files.root.glob("*/m001-*/teacher/statistics.npz")
    }
    assert len(digest) == 1
    names = [f"{v}/teacher/clip_035-cam0.npz" for v in (COMMON_OLD, COMMON_NEW)]
    same, other = (
        [np.array_equal(a[k], b[k]) for k in ("ball_3d", "player_position", "root_6d")]
        for a, b in ((np.load(first / n), np.load(second / n)) for n in names)
    )
    assert all(same) and other == [False, False, True]


def test_a_changed_bundle_is_not_read(files: Files) -> None:
    root = files.build("one", files.improved()) / COMMON_NEW / "teacher"
    row = files.source.rows[0]
    table = files.source.read(row)
    path, manifest = root / row["file"], root / "manifest.json"
    arrays = dict(np.load(path))
    doc = json.loads(manifest.read_text())
    (record,) = (r for r in doc["examples"] if r["file"] == row["file"])

    def read(changed_row=row) -> None:
        teacher = CommonTeacher(root, COMMON_NEW)
        teacher.camera(changed_row, table)
        teacher.read(changed_row, table)

    read()
    with pytest.raises(ValueError, match="another input"):
        read(dict(row, sha256="0" * 64))
    for change, match in (
        (dict(K=arrays["K"] + 1), "unexpected camera"),
        (dict(ball_intervals=np.array([[0, 8]], np.int32)), "points in play"),
        (dict(cam0_frame=arrays["cam0_frame"] + 5), "points in play"),
        (dict(frame=arrays["frame"] + 1), "timing"),
        (dict(player_pelvis_weight=arrays["player_weight"]), "timing"),
    ):
        np.savez(path, **{**arrays, **change})
        with pytest.raises(ValueError, match="SHA-256"):
            read()
        record["sha256"] = file_sha256(path)
        save_json(doc, manifest)
        with pytest.raises(ValueError, match=match):
            read()
    # Skeletons or detections of another version, such as slots assigned again
    fixed = dict(doc["fixed_2d"]["manifests"], skeleton_sha256="0" * 64)
    save_json({**doc, "fixed_2d": dict(manifests=fixed)}, manifest)
    with pytest.raises(ValueError, match="expected the teacher"):
        read()
    save_json({**doc, "statistics_sha256": "0" * 64}, manifest)
    with pytest.raises(ValueError, match="SHA-256"):
        read()


def test_only_matching_files_and_named_clips_are_built(files: Files) -> None:
    improved = files.improved()
    intervals = {clip: [[0, 9]] for clip in ("clip_035", "clip_057")}
    root = files.build(
        "part", improved, intervals=intervals, excluded={"clip_001": "lost"}
    )
    doc = json.loads((root / COMMON_OLD / "teacher/manifest.json").read_text())
    assert doc["excluded"] == {"clip_001": "lost"} and len(doc["examples"]) == 8
    assert doc["counts"]["val"]["examples"] == 0
    assert doc["fixed_2d"]["manifests"] == dict(
        skeleton_sha256=SKELETON_SHA, ball_sha256=BALL_SHA, post2_ball_sha256=DP_SHA
    )
    assert "2Dは旧校正の割り当てのまま固定" in doc["fixed_2d"]["note"]
    assert doc["counts"]["train"]["ball"] == dict(
        old=48, new=32, common=32, old_only=16, new_only=0
    )
    # A 3D that was made after the points were confirmed
    other = files.improved(0.02)
    with pytest.raises(ValueError, match="another version"):
        files.build("late", other, sources=improved.sources.model_dump())
    manifest = files.root / "ball/manifest.json"
    save_json(json.loads(manifest.read_text()) | dict(clips=[]), manifest)
    with pytest.raises(ValueError, match="not one version"):
        Improved(files.paths)
