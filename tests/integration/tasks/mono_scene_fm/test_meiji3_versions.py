"""Ball, skeleton and teacher versions are written, read again and bound to inputs."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.ball.hires import Peaks
from src.tasks.mono_scene_fm.ball.hires_run import checksum
from src.tasks.mono_scene_fm.configuration.experiments import experiments
from src.tasks.mono_scene_fm.generate_dataset.dataset import example_name
from src.tasks.mono_scene_fm.generate_dataset.inputs import calibration, timetable
from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.multiview import (
    ball2d,
    data,
    placement,
    score,
    skeletons,
    teacher,
)
from src.tasks.mono_scene_fm.multiview.inputs import VERSION, MeijiInputs
from src.tasks.mono_scene_fm.multiview.rectify import level
from src.tasks.mono_scene_fm.multiview.source import CAMERAS
from src.tasks.mono_scene_fm.training.data import Dataset
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

CLIP, FRAMES = "video_001-clip_004", 11


@pytest.fixture
def source(tmp_path: Path) -> MeijiInputs:
    directory = tmp_path / "inputs"
    directory.mkdir()
    K = np.array([[1000.0, 0, 960], [0, 1000, 540], [0, 0, 1]])
    rows = []
    for camera, centre, turn in (
        ("cam0", (8.7, -18.6, 2.8), (-31.5, 9)),
        ("cam1", (-6.9, -18.6, 2.9), (21, 8)),
        ("cam2", (0.5, 19.2, 2.7), (180, 6)),
    ):
        R = level(*turn)
        view = PinholeCamera(camera, K, R, -R @ np.array(centre))
        table = {
            **timetable(np.arange(FRAMES, dtype=np.int64) * 1001),
            **calibration(view),
        }
        file = directory / example_name(CLIP, camera)
        np.savez(file, **table)
        rows.append(
            dict(
                clip=CLIP,
                camera=camera,
                recording="video_001",
                split="val",
                media=f"media/{camera}.mp4",
                media_sha256=camera * 16,
                file=file.name,
                sha256=file_sha256(file),
                frames=len(table["k"]),
                num_frames=FRAMES,
            )
        )
    save_json(
        dict(schema_version=1, version=VERSION, examples=rows),
        directory / "manifest.json",
    )
    return MeijiInputs(directory, digest=file_sha256(directory / "manifest.json"))


def detections(source: MeijiInputs, directory: Path) -> None:
    """A strong false peak in the picture, the ball in the crops. Frame 4 is weak."""
    directory.mkdir()
    for row in source.rows:
        whole, near = Peaks.empty(FRAMES), Peaks.empty(FRAMES)
        whole.uv[:, 0], whole.score[:, 0], whole.valid[:, 0] = (100, 50), 0.9, True
        near.uv[:, 0], near.score[:, 0], near.valid[:, 0] = (1200, 600), 0.8, True
        whole.score[4, 0] = 0.01
        track = np.tile(np.array([1200, 600, 0.8, 1], np.float32), (FRAMES, 1))
        track[4, 2] = 0.01
        data = {
            f"{name}_{k}": v
            for name, peaks in (("i935", whole), ("a1024", near))
            for k, v in peaks._asdict().items()
        }
        meta = ball2d.identity(row, source.manifest_sha)
        data = {**{k: np.asarray(v) for k, v in meta.items()}, **data}
        data["a1024_dp"] = track
        np.savez(directory / row["file"], **data, sha256=checksum(data))


def test_both_ball_versions_keep_their_own_rule(
    source: MeijiInputs, tmp_path: Path
) -> None:
    detections(source, tmp_path / "raw")
    found = {}
    for method in ("i935", "a1024"):
        output = tmp_path / method
        digest = ball2d.build(source, tmp_path / "raw", method, output)
        store = ball2d.MeijiBalls(source, output, digest=digest, method=method)
        row = source.rows[1]
        table = source.read(row)
        assert table["frame"].tolist() == [0, 2, 4, 6, 8, 10]
        found[method] = store.read(row, table).numpy()
    # Between pixel centres: factors 768 / 1920 and 448 / 1080.
    assert found["i935"][0, :2] == pytest.approx([39.7, 20.448], abs=1e-3)
    assert found["a1024"][0, :2] == pytest.approx([479.7, 248.596], abs=1e-3)
    # The whole picture drops the weak peak, the path keeps it.
    assert found["i935"][:, 3].tolist() == [1, 1, 0, 1, 1, 1]
    assert found["a1024"][:, 3].all()
    with pytest.raises(ValueError, match="Incompatible"):
        ball2d.MeijiBalls(source, output, digest=digest, method="i935")

    first, second = (tmp_path / "raw" / r["file"] for r in source.rows[:2])
    first.write_bytes(second.read_bytes())
    with pytest.raises(ValueError, match="other inputs"):
        ball2d.build(source, tmp_path / "raw", "i935", tmp_path / "again")


def published(directory: Path, arrays: dict[str, Any], **manifest: str) -> Path:
    directory.mkdir()
    path = directory / f"{CLIP}.npz"
    np.savez(path, **arrays)
    record = dict(clip="video_001/clip_004", sha256=file_sha256(path))
    save_json(dict(manifest, clips=[record]), directory / "manifest.json")
    return directory


def build_teacher(source: MeijiInputs, tmp_path: Path) -> tuple[Path, str]:
    t: np.ndarray = np.arange(FRAMES, dtype=np.float32)
    position: np.ndarray = np.zeros((2, FRAMES, 3), np.float32)
    position[0] = np.stack([t, np.full(FRAMES, -11), np.full(FRAMES, 0.9)], 1)
    position[1] = np.stack([-t, np.full(FRAMES, 12), np.full(FRAMES, 1.0)], 1)
    valid: np.ndarray = np.ones((2, FRAMES), bool)
    valid[1, 5] = False  # a position without a body
    bodies = published(
        tmp_path / "bodies",
        dict(
            position=position,
            yaw=np.zeros((2, FRAMES), np.float32),
            global_orient=np.zeros((2, FRAMES, 3), np.float32),
            body_pose=np.zeros((2, FRAMES, 63), np.float32),
            betas=np.zeros((2, 10), np.float32),
            scale=np.ones(2, np.float32),
            valid=valid,
            position_valid=np.ones((2, FRAMES), bool),
            off_hips=np.zeros((2, FRAMES), bool),
            joints=np.repeat(position[:, :, None], 17, 2),
            joint_valid=np.repeat(valid[:, :, None], 17, 2),
            body_camera=np.array([0, 2], np.int8),
        ),
        version=placement.VERSION,
    )
    # Frame F of cam1 is frame F + 0.5 of cam0, of cam2 F - 1.
    offset = np.array([0, 0.5, -1])
    ball: np.ndarray = np.zeros((3, FRAMES, 3), np.float32)
    ball[..., 0] = t + offset[:, None]
    balls = published(
        tmp_path / "balls",
        dict(
            ball_3d=ball,
            valid=np.ones((3, FRAMES), bool),
            view_frame=t + (offset[:, None] - offset)[..., None],
        ),
    )
    events = tmp_path / "events"
    points = events / "points.json"
    save_json(
        [dict(clip="video_001/clip_004", release=dict(frame=2), end_frame=8)], points
    )
    files = {"points.json": file_sha256(points)}
    save_json(dict(status="confirmed", files=files), events / "manifest.json")
    output = tmp_path / "teacher"
    return output, teacher.build(source, source.rows, bodies, balls, events, output)


def test_teacher_follows_the_time_of_each_view(
    source: MeijiInputs, tmp_path: Path
) -> None:
    output, digest = build_teacher(source, tmp_path)
    store = teacher.MeijiTeacher(source, output, digest)
    assert store.status == "confirmed"
    slots = (True, False, False, True)
    read = [store.read(r, source.read(r), slots) for r in source.rows]
    near_x = [r["player_position"][1, 0, 0] for r in read]
    # cam0 and cam1 at their frame 2. cam2 at cam0's frame 1, turned: -(-1).
    assert near_x == pytest.approx([2, 2.5, 1])
    assert read[2]["player_position"][1, 0, 1] == -12
    assert [r["ball_weight"].tolist() for r in read] == [
        [0, 1, 1, 1, 1, 0],
        [0, 1, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0],
    ]
    # The last frame of cam1 is after the last frame of cam0.
    assert read[1]["player_weight"][:, 0].tolist() == [1, 1, 1, 1, 1, 0]
    assert read[2]["player_pelvis_weight"][:, 0].tolist() == [0, 1, 1, 1, 1, 1]
    assert not read[0]["player_weight"][:, 1:3].any()
    # The +Y player has no body at cam0's frame 5: frame 6 of cam2, where that player is
    # the near one, and frame 4 of cam1, which lies between 4 and 5. cam0 skips it.
    lost = [r["player_position_smoothed"] for r in read]
    assert [np.argwhere(x).tolist() for x in lost] == [[], [[2, 3]], [[3, 0]]]
    records = json.loads((output / "manifest.json").read_text())["examples"]
    assert [r["located_players"] - r["valid_players"] for r in records] == [0, 1, 1]


def test_teachers_and_bodies_of_an_older_rule_are_refused(
    source: MeijiInputs, tmp_path: Path
) -> None:
    output, _ = build_teacher(source, tmp_path)
    manifest = output / "manifest.json"
    doc = json.loads(manifest.read_text())
    save_json(doc | dict(version="meiji3-teacher-v1"), manifest)
    with pytest.raises(ValueError):
        teacher.MeijiTeacher(source, output, file_sha256(manifest))

    bodies = tmp_path / "bodies/manifest.json"
    doc = json.loads(bodies.read_text())
    del doc["version"]  # as before the times without a body had a position
    save_json(doc, bodies)
    folders = (tmp_path / name for name in ("bodies", "balls", "events", "again"))
    with pytest.raises(ValueError, match=placement.VERSION):
        teacher.build(source, source.rows, *folders)


class Observed:
    """The far player of cam1 is never detected."""

    def __init__(self, row: dict) -> None:
        self.hashes = dict(video=row["media_sha256"], input=row["sha256"])
        self.far = row["camera"] != "cam1"

    def arrays(self, table: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        valid: np.ndarray = np.zeros((len(table["frame"]), 4, 17), bool)
        valid[:, 1] = True
        valid[:, 2] = self.far
        return dict(
            frame=table["frame"],
            rows=np.zeros(valid.shape[:2], np.int64),
            uv=np.repeat(valid[..., None] * np.float32(40), 2, -1),
            score=np.where(valid, 0.9, 0).astype(np.float32),
            valid=valid,
            player_slots=np.array([False, True, True, False]),
        )


def build_skeletons(
    source: MeijiInputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, str]:
    monkeypatch.setattr(skeletons, "index_of", lambda stores, clip: None)
    monkeypatch.setattr(skeletons, "view_of", lambda index, row: Observed(row))
    monkeypatch.setattr(
        skeletons,
        "observe",
        lambda view, table, checkpoint, per_side, joining: (
            view.arrays(table),
            dict(undetected_sides=[] if view.far else ["far"]),
        ),
    )
    output = tmp_path / "skeletons"
    return output, skeletons.build(source, source.rows, tmp_path, tmp_path, output)


def test_a_side_that_was_never_seen_reaches_the_manifest_and_the_log(
    source: MeijiInputs,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output, digest = build_skeletons(source, tmp_path, monkeypatch)
    assert f"undetected sides: 1 of 6 {CLIP}-cam1/far" in capsys.readouterr().out
    store = skeletons.MeijiSkeletons(source, output, digest)
    assert store.undetected == [f"{CLIP}-cam1/far"]
    row = source.rows[0]
    pose, slots = store.read(row, source.read(row))
    assert slots == (False, True, True, False)
    assert pose.joints[0, 1, 3].tolist() == pytest.approx([40, 40, 0.9, 1])
    assert [r["camera"] for r in source.rows] == list(CAMERAS)
    manifest = output / "manifest.json"
    doc = json.loads(manifest.read_text())
    assert doc["rules"].items() >= dict(joining="image", person_height_m=1.7).items()
    doc["rules"]["person_height_m"] = 1.6
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Incompatible"):
        skeletons.MeijiSkeletons(source, output, file_sha256(manifest))


class Features:
    """Stands in for the video features, which need the GPU."""

    identity = "vjepa"
    packed = None  # as of a file of BF16

    def __init__(self, source: object, root: object, spec: Any, smoke: bool) -> None:
        self.spec = spec

    def verify(self, row: dict, table: dict) -> "Features":
        return self

    def open(self) -> str:
        return "features"

    def provenance(self) -> dict[str, Any]:
        return dict(features="test", feature_metadata_sha256={})


@pytest.fixture
def server(
    source: MeijiInputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Every version beside the inputs, as on the server. Only the grids are missing."""
    build_skeletons(source, tmp_path, monkeypatch)
    build_teacher(source, tmp_path)
    detections(source, tmp_path / "raw")
    for method in ("i935", "a1024"):
        ball2d.build(source, tmp_path / "raw", method, tmp_path / f"balls-{method}")
    monkeypatch.setattr(data, "MeijiInputs", lambda directory: source)
    monkeypatch.setattr(data, "Stream", Features)
    monkeypatch.setattr(data, "same_backbone", lambda *identities: None)
    monkeypatch.setattr(data, "feature_identity", lambda directory: None)
    return tmp_path


def test_the_reader_alone_decides_which_recordings_train(
    source: MeijiInputs, server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert {r["split"] for r in source.rows} == {"val"}  # bound to the features
    cfg = experiments()["e027-vjepa-ray"]
    read = data.verify_meiji(cfg, server)
    assert (len(read.train), len(read.val)) == (3, 0)  # video_001
    assert read.identity["recordings"]["video_002"] == "val"
    with pytest.raises(ValueError, match="No clips of the recordings for val"):
        data.verify_meiji(cfg, server, ["val"])
    match = Dataset([], [], dict(inputs_sha256="match"))
    joined = data.mix_meiji(match, read)
    assert joined.identity["meiji_3d"]["examples"] == [
        f"{CLIP}-cam{i}" for i in range(3)
    ]
    assert joined.identity["inputs_sha256"] == "match" and not joined.train
    assert [e.player_slots for e in joined.meiji_train] == [
        (False, True, True, False)
    ] * 3

    # The detector of the model decides the points. Everything else is shared.
    other = experiments()["e020-vjepa-a1024"]
    changed = data.with_balls(read, other, server)
    fresh = data.verify_meiji(other, server)
    assert changed.identity == fresh.identity != read.identity
    assert changed.identity["ball_method"] == "a1024"
    assert changed.balls is not None and fresh.balls is not None
    assert torch.equal(changed.balls, fresh.balls)
    assert not torch.equal(changed.balls, read.balls)
    assert changed.train is read.train
    with pytest.raises(ValueError, match="No m001-ball-ai2d-v1 points"):
        data.with_balls(
            read,
            other.model_copy(update=dict(ball_version="m001-ball-ai2d-v1")),
            server,
        )

    monkeypatch.setitem(data.RECORDINGS, "video_001", "val")
    with pytest.raises(ValueError, match="training recordings"):
        data.mix_meiji(match, read)


def test_scoring_reads_every_version_and_reports_each_side_of_the_net(
    server: Path, tmp_path: Path
) -> None:
    cfg = experiments()["e027-vjepa-ray"]
    assert cfg.ball_ray and cfg.ball_version is None

    examples, poses, identity = score.load(cfg, server)
    assert identity["ball_method"] == "i935"
    assert identity["undetected_sides"] == [f"{CLIP}-cam1/far"]
    # The highest camera stands at 2.9 m, far below the limit of 14.6 m.
    assert identity["ball_ray_centres"].items() >= dict(examples=3, clipped=[]).items()
    assert [e.player_slots for e in examples] == [(False, True, True, False)] * 3
    assert all(e.ball_2d is not None and e.pose is not None for e in examples)

    # The model sinks every player by 1.2 m. The stub body keeps ankles at the pelvis.
    (tmp_path / "predictions").mkdir()
    for example in examples:
        drawn = example.target().arrays()
        drawn["player_position"] = drawn["player_position"] - np.float32([0, 0, 1.2])
        np.savez(tmp_path / f"predictions/{example.name}.npz", **drawn)

    def body(scene: Scene) -> SimpleNamespace:
        pelvis = scene.players[..., :3].numpy()
        # The relative joints move by 1% of the pelvis: 12 mm between the two scenes.
        return SimpleNamespace(
            pelvis=pelvis,
            relative=np.repeat(pelvis[:, :, None] / 100, 22, 2),
            coco=np.repeat(pelvis[:, :, None], 17, 2),
        )

    report = score.sides_report(examples, poses, body, tmp_path)
    found = report["overall"]
    for side in ("near", "far"):
        assert found[f"{side}_pelvis_m"] == pytest.approx(1.2)
        assert found[f"{side}_mpjpe_mm"] == pytest.approx(12, rel=1e-3)
    assert found["near_ankle_height_m"] == pytest.approx(-0.2667, abs=1e-3)
    assert found["near_teacher_ankle_height_m"] == pytest.approx(0.9333, abs=1e-3)
    assert (found["near_below_floor"], found["near_teacher_below_floor"]) == (1, 0)
    assert report["by_camera"]["cam2"]["near_ankle_height_m"] == pytest.approx(-0.2)
    assert set(report["by_recording"]) == {"video_001"}
    assert report["by_use"]["train"]["mean"] == found
    # cam1 never saw the far player: there is no 2D reference for that view.
    assert report["by_camera"]["cam1"]["far_floor_gap_m"] is None
