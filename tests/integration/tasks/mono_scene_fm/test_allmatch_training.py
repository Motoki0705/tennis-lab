"""All matches from their versions to the updates and the scores, on small files.

The writers and readers are the real ones. Only the pinned SHA-256 values, the detectors
and the directories of the server are replaced.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.allmatch import (
    balls,
    contacts,
    inputs,
    job,
    placement,
    skeletons,
    tables,
)
from src.tasks.mono_scene_fm.allmatch import data as allmatch
from src.tasks.mono_scene_fm.allmatch import teacher as labels
from src.tasks.mono_scene_fm.allmatch.data import (
    AllMatch,
    AllMatchFeatures,
)
from src.tasks.mono_scene_fm.allmatch.earlier import Earlier
from src.tasks.mono_scene_fm.allmatch.inputs import AllMatchInputs
from src.tasks.mono_scene_fm.ball.store import MANIFEST_SHA as BALL_SHA
from src.tasks.mono_scene_fm.configuration.experiments import experiments
from src.tasks.mono_scene_fm.configuration.flow import FeatureSpec, FlowConfig
from src.tasks.mono_scene_fm.evaluation import common
from src.tasks.mono_scene_fm.features.inputs import INPUT_SHA, Row, VideoInputs
from src.tasks.mono_scene_fm.features.store import (
    bind_version,
    check_example,
    finish,
    metadata,
    save_example,
)
from src.tasks.mono_scene_fm.generate_dataset.inputs import timetable
from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.multiview.inputs import MeijiInputs
from src.tasks.mono_scene_fm.multiview.rectify import level
from src.tasks.mono_scene_fm.scripts import flow, group
from src.tasks.mono_scene_fm.training import disk, pinned, recovery, saving
from src.tasks.mono_scene_fm.training import placement as training_placement
from src.tasks.mono_scene_fm.training.data import (
    Example,
    statistics,
)
from src.tasks.mono_scene_fm.training.placement import PreparedData, spawn_and_join
from src.tasks.mono_scene_fm.training.recovery import check_recovery
from src.tasks.mono_scene_fm.training.runner import (
    LAST,
    MANIFEST,
    order_at,
    train,
)
from src.tasks.mono_scene_fm.training.timing import time_updates
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.artifact_store import ArtifactStoreError, LocalArtifactStore
from src.utils.io import save_json
from tests.integration.tasks.mono_scene_fm.test_fm_lifecycle import (
    CPU,
    _fake_registration,
    feedback_body,
    mini_body,
)

SPEC = FeatureSpec(
    version="m001-vjepa21-g-v1",
    backbone="vjepa21_vitg16",
    revision=None,
    dim=1024,
    kind="video",
    grid=(2, 3),
)
PATCH = 2 * 2 * 3 * 1024  # bytes
ROOM = 40 * PATCH  # in RAM, with three buffers of 7 patches
K = np.array([[600.0, 0, 384], [0, 600, 224], [0, 0, 1]])
# Clip, cameras, role in the adopted version, times.
CLIPS = [
    ("match_001-clip_000", 1, "train", 11),
    ("match_001-clip_001", 1, "train", 6),
    ("match_001-clip_009", 1, "val", 8),
    ("video_000-clip_001", 3, "train", 9),
    ("video_002-clip_000", 3, "val_match", 5),
    ("match_002-clip_000", 1, "train", 14),
    ("match_002-clip_001", 1, "train", 7),
    ("match_002-clip_002", 1, "train", 10),
    ("match_002-clip_003", 1, "train", 5),
    ("match_002-clip_004", 1, "train", 12),
    ("match_002-clip_005", 1, "train", 4),
    ("match_006-clip_024", 1, "val_match", 6),
]
NAME = "e034-allmatch-b"
SWAPPED = "match_002-clip_001-cam0"  # the input has the near pair the other way round
SWAPPED_VAL = "match_001-clip_009-cam0"


def table_of(frames: int, x: float) -> dict[str, Any]:
    R = level(-31.5, 9)
    return dict(
        **timetable(np.arange(2 * frames - 1, dtype=np.int64) * 1001),
        K=K,
        R=R,
        t=-R @ np.array([x, -18.6, 2.8]),
        camera_side=np.array(-1, np.int8),
        half_turn=np.array(False),
    )


def teacher_of(row: Row, table: dict[str, np.ndarray], shift: float) -> dict[str, Any]:
    """People who sway around four places. Singles leave slots 1 and 3 empty."""
    n = row["frames"]
    rng = np.random.default_rng(sum(row["file"].encode()))
    slots = np.array([True, True, True, True])
    if row["players_per_side"] == 1:
        slots[[1, 3]] = False
    here: np.ndarray = np.tile(slots, (n, 1))
    places = np.array([[-3.0, -9, 0.9], [2, -7, 0.9], [-2, 8, 0.9], [3, 10, 0.9]])
    position = places + rng.normal(0, 0.1, (n, 4, 3)) + shift
    joints = position[:, :, None] + rng.uniform(-0.5, 0.5, (17, 3))
    six = np.tile(np.array([1, 0, 0, 0, 1, 0], np.float32), (n, 4, 22, 1))
    six += rng.normal(0, 0.05, six.shape).astype(np.float32)
    estimated: np.ndarray = np.arange(n) == n - 1
    camera = int(row["camera"][3])
    return dict(
        frame=table["frame"],
        cam0_frame=table["frame"].astype(float),
        pts=table["pts"],
        player_slots=slots,
        player_track_ids=np.where(slots, np.arange(4), -1),
        player_position=np.where(here[..., None], position, 0).astype(np.float32),
        root_6d=six[:, :, 0],
        body_6d=six[:, :, 1:],
        player_smpl_valid=here,
        player_weight=here.astype(np.float32),
        player_pelvis_weight=here.astype(np.float32),
        player_position_smoothed=np.zeros((n, 4), bool),
        player_kp_3d=joints.astype(np.float32),
        player_kp_3d_vis=np.repeat(here[..., None], 17, 2),
        smpl_betas=rng.normal(0, 1, (4, 10)).astype(np.float32),
        scale=rng.uniform(0.9, 1.1, 4).astype(np.float32),
        body_camera=np.zeros(4, np.int8),
        body_camera_matches=np.full(4, camera == 0),
        ball_3d=(rng.normal(0, 3, (n, 3)) + shift).astype(np.float32),
        ball_weight=np.ones(n, np.float32),
        ball_in_play=np.ones(n, bool),
        ball_intervals=np.array([[0, 2 * n]], np.int32),
        ball_contact_intervals=np.zeros((0, 2), np.int32),
        ball_estimated=estimated,
        eval_ball=~estimated,
        eval_pose=here,
        eval_pelvis=here,
    )


@dataclass
class World:
    root: Path
    source: AllMatchInputs
    earlier: Earlier
    data: AllMatch
    adopted: dict[str, dict[str, Any]]

    def features(self) -> AllMatchFeatures:
        return AllMatchFeatures(self.source, self.earlier, SPEC)

    def files(self) -> list[int]:
        """Bytes of the train grids."""
        rows = [r for r in self.source.rows if r["split"] == "train"]
        return [(r["frames"] + 1) // 2 * PATCH for r in rows]

    def place(self, resources: ExitStack, room: int | None = None) -> PreparedData:
        """``room`` bytes of RAM beside the budget of the processes. None: enough."""
        return placement.place(
            self.data,
            self.features(),
            self.root / "copies",
            CPU,
            resources,
            start=time.monotonic(),
            limit=pinned.private_bytes(1) + (room or 2 * sum(self.files())),
        )


def write_features(
    root: Path, source: Any, rows: list[Row], sha: str, commit: str = "abc"
) -> None:
    identity = dict(
        version=root.name,
        model=SPEC.backbone,
        revision="r1",
        dim=SPEC.dim,
        kind=SPEC.kind,
        grid=list(SPEC.grid),
        frame_stride=2,
        model_files_sha256="e" * 64,
        frozen=dict(trainable=0, training_modules=0),
        git_commit=commit,
    )
    bind_version(root, identity, sha)
    records = []
    for row in rows:
        meta = metadata(row, source.read(row), identity, sha)
        rng = torch.Generator().manual_seed(sum(row["file"].encode()))
        grid = torch.randn(meta["shape"], generator=rng).bfloat16()
        tokens = meta["shape"][0] * 6
        measured = dict(seconds=1.0, peak_allocated=0, peak_reserved=0)
        save_example(root, grid, dict(meta, video_tokens=tokens, **measured))
        records.append(check_example(root, meta))
    finish(root, identity, records, sha, len(records))


def write_older(root: Path, rows: list[Row]) -> Earlier:
    """The same films, in the two input versions that came first."""
    match001 = VideoInputs.__new__(VideoInputs)
    match001.data, match001.inputs = root, root / "match001"
    match001.rows, match001.hashes = [], {}
    recorded = []
    for name in ("match001", "meiji3"):
        (root / name).mkdir()
    for row in rows:
        ours = row["clip"].startswith("match_001-")
        if not ours and not row["clip"].startswith("video_"):
            continue
        clip = row["clip"].removeprefix("match_001-")
        directory = root / ("match001" if ours else "meiji3")
        path = directory / f"{clip}-{row['camera']}.npz"
        # The first calibration of match_001 was another one.
        np.savez(path, **table_of(row["frames"], 8.9 if ours else 8.7))
        media = f"clips/{clip}/media/{row['camera']}.mp4"
        old = dict(
            clip=clip,
            camera=row["camera"],
            split=row["split"] if ours else "val",
            media=media,
            file=path.name,
            sha256=file_sha256(path),
            frames=row["frames"],
            num_frames=row["num_frames"],
        )
        if ours:
            match001.rows.append(old)
            match001.hashes[media] = row["media_sha256"]
        else:
            recorded.append(dict(old, media_sha256=row["media_sha256"]))
    save_json(
        dict(schema_version=1, version="meiji3-fm-v1", examples=recorded),
        root / "meiji3/manifest.json",
    )
    digest = file_sha256(root / "meiji3/manifest.json")
    return Earlier(match001, MeijiInputs(root / "meiji3", digest=digest))


def observed(row: Row, table: dict[str, np.ndarray], adopted: dict[str, Any]) -> Any:
    """What the tracker would give: the projected people, in the slots of the input."""
    uv = labels.projected(adopted["player_kp_3d"], table).astype(np.float32) + 0.25
    order = [0, 1, 2, 3]
    name = Path(row["file"]).stem
    if name in (SWAPPED, SWAPPED_VAL):
        order = [1, 0, 2, 3]
    if row["players_per_side"] == 1:
        order = [1, 0, 2, 3]  # the near player stands on the right
    held = adopted["player_slots"][order]
    valid = np.repeat(np.tile(held, (row["frames"], 1))[..., None], 17, 2)
    valid[2] = False  # a time without anybody
    arrays = dict(
        frame=table["frame"],
        rows=np.where(valid[..., 0], 0, -1),
        uv=np.where(valid[..., None], uv[:, order], 0).astype(np.float32),
        score=np.where(valid, 0.8, 0).astype(np.float32),
        valid=valid,
        player_slots=held,
    )
    return arrays, {}


def write_world(root: Path, patch: pytest.MonkeyPatch, shift: float = 0.0) -> World:
    """``shift`` metres move the labels of every view that is not for training."""
    (root / "v1/inputs").mkdir(parents=True)
    (root / "adopted").mkdir()
    rows: list[Row] = []
    adopted: dict[str, dict[str, Any]] = {}
    records: list[Row] = []
    for clip, cameras, role, frames in CLIPS:
        for v in range(cameras):
            camera = f"cam{v}"
            path = root / "v1/inputs" / f"{clip}-{camera}.npz"
            table = table_of(frames, 8.7 - v)
            np.savez(path, **table)
            match = inputs.match_of(clip)
            row = dict(
                clip=clip,
                camera=camera,
                file=path.name,
                frames=frames,
                num_frames=2 * frames - 1,
                media_sha256=f"{len(rows):064x}",
                match=match,
                split=inputs.SPLITS[role],
                players_per_side=inputs.PLAYERS_PER_SIDE[match],
                media=f"media/{clip}/{camera}.mp4",
                sha256=file_sha256(path),
            )
            rows.append(row)
            truth = teacher_of(row, table, 0 if role == "train" else shift)
            adopted[path.name] = truth
            np.savez(root / "adopted" / path.name, **truth)
            records.append(
                dict(
                    row,
                    role=role,
                    sha256=file_sha256(root / "adopted" / path.name),
                    input=dict(sha256=row["sha256"]),
                    player_slots=truth["player_slots"].tolist(),
                    valid_players=int(truth["player_weight"].sum()),
                    ball_frames=frames,
                )
            )
    save_json(
        dict(schema_version=1, version=inputs.VERSION, examples=rows),
        root / "v1/inputs/manifest.json",
    )
    save_json(
        dict(schema_version=1, version=labels.ADOPTED, examples=records),
        root / "adopted/manifest.json",
    )
    digest = file_sha256(root / "v1/inputs/manifest.json")
    source = AllMatchInputs(root / "v1/inputs", digest=digest)
    earlier = write_older(root, rows)

    patch.setattr(labels, "ADOPTED_SHA", file_sha256(root / "adopted/manifest.json"))
    patch.setattr(allmatch, "PARTS", ("match_002", "match_006"))
    patch.setattr(allmatch, "feature_directory", lambda v: root / "local" / v)
    patch.setattr(allmatch, "shared_feature_directory", lambda v: root / "nfs" / v)
    parts = [
        (root / "local" / SPEC.version, earlier.match001, INPUT_SHA),
        (
            root / "local" / allmatch.MEIJI3_FEATURES,
            earlier.meiji3,
            earlier.meiji3.manifest_sha,
        ),
    ]
    for part in allmatch.PARTS:
        own = AllMatchInputs(source.directory, part=part, digest=digest)
        parts.append((root / "nfs" / allmatch.part_version(part), own, digest))
    for number, (directory, origin, sha) in enumerate(parts):
        write_features(directory, origin, origin.rows, sha, f"commit{number}")

    build_versions(root, source, adopted, rows, patch)
    data = AllMatch(root / "v1", source)
    return World(root, source, earlier, data, adopted)


def path_points(row: Row, table: Any) -> Any:
    """The other method, which only post2 reads: a point at every time."""
    found = np.tile(np.array([310, 210, 0.7, 1], np.float32), (row["frames"], 1))
    found[:, 1] += np.arange(row["frames"])
    return found, {}


def build_versions(
    root: Path,
    source: AllMatchInputs,
    adopted: dict[str, dict[str, Any]],
    rows: list[Row],
    patch: pytest.MonkeyPatch,
) -> None:
    """Skeletons, balls and labels of ``rows``, by the commands that write them."""

    def view(row: Row, *_: object) -> Any:
        hashes = dict(input=row["sha256"], video=row["media_sha256"])
        return SimpleNamespace(row=row, hashes=hashes)

    def observe(view: Any, table: Any, checkpoint: Path, **rule: object) -> Any:
        assert rule["per_side"] == view.row["players_per_side"]
        single = view.row["match"] in ("match_004", "match_006")
        assert rule["joining"] == ("image" if single else "ground")
        return observed(view.row, table, adopted[view.row["file"]])

    def points(row: Row, table: Any) -> Any:
        found = np.tile(np.array([300, 200, 0.9, 1], np.float32), (row["frames"], 1))
        found[::3] = 0
        found[:, 0] += np.where(found[:, 3] > 0, np.arange(row["frames"]), 0)
        return found, {}

    patch.setattr(skeletons, "observations", view)
    patch.setattr(skeletons, "observe", observe)
    target = root / "v1"
    unused: Any = None
    skeletons.build(source, rows, unused, [], Path(), target / "skeletons")
    detections: Any = SimpleNamespace(method="i935", read=points)
    balls.build(source, rows, detections, target / "balls-i935")
    path: Any = SimpleNamespace(method="a1024", read=path_points)
    balls.build(source, rows, path, target / "balls-a1024")
    labels.build(
        source,
        rows,
        labels.Adopted(root / "adopted", labels.ADOPTED_SHA),
        skeletons.AllMatchSkeletons(source, target / "skeletons"),
        target / "teacher",
    )


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    monkeypatch.chdir(tmp_path)
    feedback_body(tmp_path, monkeypatch)
    _fake_registration(monkeypatch)
    monkeypatch.setattr(disk, "CHUNK", PATCH // 2 + 100)  # chunks end inside patches
    monkeypatch.setattr(disk, "RESERVE", 0)
    yield write_world(tmp_path / "world", monkeypatch)


def config(name: str = NAME, **changes: object) -> FlowConfig:
    small: dict[str, object] = dict(width=16, heads=2, layers=1, steps=2, updates=25)
    small.update(warmup_updates=2, checkpoint_every=10, validate_every=10)
    cfg: FlowConfig = experiments()[name].model_copy(
        update=small | dict(features=(SPEC,)) | changes
    )
    return cfg


def saved(directory: Path) -> tuple[Row, list[Row]]:
    log = (directory / "logs/version_0/metrics.jsonl").read_text()
    state = torch.load(directory / LAST, map_location="cpu", weights_only=True)
    return state, [json.loads(line) for line in log.splitlines()]


def same_run(a: Path, b: Path) -> None:
    (state, rows), (other, others) = saved(a), saved(b)
    keys = ("step", "name", "frames", "train", "grad_norm_before_clip", "feature_bytes")
    for row, again in zip(rows, others, strict=True):
        assert {k: row[k] for k in keys} == {k: again[k] for k in keys}
        assert row.get("val") == again.get("val")
    assert state["dataset"] == other["dataset"] and state["config"] == other["config"]
    for key in ("mean", "std", "model", "ema", "optimizer", "rng", "dropout_rng"):
        torch.testing.assert_close(state[key], other[key], rtol=0, atol=0)


def run_in_process(prepared: PreparedData, cfg: FlowConfig, output: Path) -> None:
    """The training process of a group, on the CPU."""
    torch.set_num_threads(1)
    with pytest.MonkeyPatch.context() as patch:
        _fake_registration(patch)
        patch.setattr(disk, "CHUNK", PATCH // 2 + 100)
        feedback = (output.parent / "sha.txt").read_text()
        patch.setattr("src.tasks.mono_scene_fm.models.feedback.SMPL_SHA", feedback)
        with prepared.worker(CPU) as (data, info):
            report = train(data.bind(cfg), data, LocalArtifactStore(output), "x", CPU)
    save_json(dict(report=report, info=info), output / "report.json")


def test_what_stays_on_disk_changes_nothing(world: World, tmp_path: Path) -> None:
    asset = tmp_path / "ckpt/body_models/smplx/SMPLX_NEUTRAL.npz"
    (tmp_path / "sha.txt").write_text(file_sha256(asset))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    nfs = world.root / "nfs/allmatch-match_002-vjepa21-g-v1"
    total = sum(world.files())
    assert total == 51 * PATCH
    ram, tiered = tmp_path / "ram", tmp_path / "disk"
    try:
        with ExitStack() as resources:
            whole = world.place(resources)
            summary = whole.summary()
            assert summary["shared_train_bytes"] == total
            assert summary["disk"]["examples"] == 0 and not whole.staging_elements
            run_in_process(whole, config(), ram)
        assert not list((world.root / "copies").iterdir())
        with ExitStack() as resources:
            prepared = world.place(resources, ROOM)
            summary = prepared.summary()
            # Those on the local disk stay there (24 patches). Then the others in
            # order: 7 and 4 patches, until RAM holds the rest and the buffers.
            assert summary["disk"]["by_version"] == {
                SPEC.version: 2,
                allmatch.MEIJI3_FEATURES: 3,
                "allmatch-match_002-vjepa21-g-v1": 2,
            }
            assert summary["disk"]["bytes"] + summary["shared_train_bytes"] == total
            assert summary["memory_plan"]["staging_bytes"] == (
                3 * 2 * prepared.staging_elements
            )
            files = [nfs / f"match_002-clip_00{i}-cam0" for i in (0, 1)]
            assert summary["disk"]["copied_bytes"] == sum(
                (f / "features.safetensors").stat().st_size for f in files
            )
            # A process of its own, as in the job.
            assert spawn_and_join(run_in_process, prepared, config(), tiered) == 0
        same_run(ram, tiered)
        found = json.loads((tiered / "report.json").read_text())["report"]["disk"]
        _, rows = saved(tiered)
        from_disk = [r for r in rows if "disk_bytes" in r]
        assert found["updates"] == len(from_disk) > 5
        assert found["bytes"] == sum(r["disk_bytes"] for r in from_disk)
        assert len(rows) - len(from_disk) > 2  # and some from RAM
        # The order is that of the seed over all 11 views, as in every other run.
        names = [
            Path(r["file"]).stem for r in world.source.rows if r["split"] == "train"
        ]
        assert not any("006" in name for name in names)
        assert [r["name"] for r in rows] == [
            names[order_at(i, 11, 42)] for i in range(25)
        ]
        # The next placement uses the copies of this one again.
        with ExitStack() as resources:
            again = world.place(resources, ROOM).summary()["disk"]
        assert again["copied_bytes"] == 0 and again["examples"] == 7
    finally:
        torch.set_num_threads(threads)


def test_labels_slots_and_splits_reach_the_model(world: World) -> None:
    with ExitStack() as resources:
        prepared = world.place(resources, room=ROOM)
        with prepared.worker(CPU) as (data, _):
            assert data.pinned and data.staging is not None
            views = {e.name: e for e in [*data.train, *data.val]}
            assert [e.name for e in data.val] == [SWAPPED_VAL]
            assert {e.row["match"] for e in data.train} == {
                "match_001",
                "match_002",
                "match_004",
            }
            for name, order in (
                ("match_002-clip_000-cam0", [0, 1, 2, 3]),
                (SWAPPED, [1, 0, 2, 3]),
                ("video_000-clip_001-cam2", [1, 0, 2, 3]),
            ):
                e, truth = views[name], world.adopted[f"{name}.npz"]
                assert np.array_equal(
                    e.teacher["player_position"], truth["player_position"][:, order]
                )
                assert e.player_slots == tuple(truth["player_slots"][order].tolist())
                assert e.teacher["ball_weight"].all()  # also the estimated ball
                assert e.pose is not None
                assert not e.pose.joints[2, ..., 3].any()  # undetected, not absent
            single = views["video_000-clip_001-cam0"]
            assert single.player_slots == (False, True, True, False)
            assert not single.weights().players[:, [0, 3]].any()
            assert not single.pelvis_weight()[:, [0, 3]].any()
            # Scoring reads no estimated ball. The calibration is the new one.
            val = views[SWAPPED_VAL]
            assert val.teacher["ball_weight"].tolist() == [1.0] * 7 + [0.0]
            assert val.pose is not None
            table = world.source.read(val.row)
            torch.testing.assert_close(
                val.pose.camera[:, 6].numpy(), table["t"].astype(np.float32)
            )


def test_held_out_labels_change_no_statistic(world: World, tmp_path: Path) -> None:
    def moments(world: World) -> Any:
        train_rows, _ = world.data.training_rows()
        views = [world.data.view(row) for row in train_rows]
        examples = [
            Example(v.row, v.table, v.labels, torch.empty(0), player_slots=v.slots)
            for v in views
        ]
        return statistics(examples)

    with pytest.MonkeyPatch.context() as patch:
        other = write_world(tmp_path / "other", patch, shift=50.0)
        assert not np.array_equal(
            other.adopted[f"{SWAPPED_VAL}.npz"]["ball_3d"],
            world.adopted[f"{SWAPPED_VAL}.npz"]["ball_3d"],
        )
        found = moments(other)
    expected = moments(world)
    pairs = zip((*found.mean, *found.std), (*expected.mean, *expected.std), strict=True)
    for a, b in pairs:
        assert torch.equal(a, b)
    with pytest.raises(ValueError, match="train examples only"):
        row = next(r for r in world.source.rows if r["match"] == "match_006")
        v = world.data.view(row)
        statistics([Example(v.row, v.table, v.labels, torch.empty(0))])


def without(world: World, name: str) -> None:
    """Take the last view out of one version, as if its job had not finished."""
    path = world.root / name / "manifest.json"
    doc = json.loads(path.read_text())
    path.write_text(json.dumps(dict(doc, examples=doc["examples"][:-1])))


@pytest.mark.parametrize(
    ("harm", "message"),
    [
        (lambda w: without(w, "v1/skeletons"), "labels of these|1 of 16 views"),
        (lambda w: without(w, "v1/balls-i935"), "1 of 16 views are missing"),
        (lambda w: without(w, "v1/teacher"), "1 of 16 views are missing"),
        (
            lambda w: without(w, "nfs/allmatch-match_002-vjepa21-g-v1"),
            "feature manifest disagrees",
        ),
        (
            lambda w: shutil.rmtree(w.root / "nfs/allmatch-match_006-vjepa21-g-v1"),
            "allmatch-match_006",
        ),
    ],
)
def test_one_missing_view_stops_before_any_grid(
    harm: Any, message: str, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    harm(world)
    monkeypatch.setattr(flow, "gpu_device", lambda: CPU)
    monkeypatch.setattr(training_placement, "experiments", lambda: {NAME: config()})
    monkeypatch.setattr(placement, "earlier_versions", lambda _: world.earlier)
    monkeypatch.setattr(
        placement, "AllMatch", lambda _: AllMatch(world.root / "v1", world.source)
    )
    monkeypatch.setattr(placement, "place", lambda *_, **__: pytest.fail("read"))
    with ExitStack() as stack, pytest.raises((ValueError, OSError), match=message):
        training_placement.prepare_group(
            [NAME], "allmatch-v1", "pinned", timing=False, parallel=1, resources=stack
        )


def test_a_copy_that_changes_during_training_ends_the_run(
    world: World, tmp_path: Path
) -> None:
    """The source on NFS is still right, and is not used in its place."""
    with ExitStack() as resources:
        prepared = world.place(resources, room=ROOM)
        copies = sorted((world.root / "copies").rglob("*.safetensors"))
        assert [p.stem for p in copies] == [
            f"match_002-clip_00{i}-cam0" for i in (0, 1)
        ]
        stat = copies[0].stat()
        with prepared.worker(CPU) as (data, _):
            cfg = data.bind(config())
            with copies[0].open("r+b") as handle:
                handle.seek(-1, os.SEEK_END)
                last = handle.read(1)
                handle.seek(-1, os.SEEK_END)
                handle.write(bytes([last[0] ^ 1]))
            os.utime(copies[0], ns=(stat.st_atime_ns, stat.st_mtime_ns))
            store = LocalArtifactStore(tmp_path / "run")
            with pytest.raises(ValueError, match="clip_000-cam0.*changed"):
                train(cfg, data, store, "x", CPU)
        copies[0].unlink()
        with pytest.raises(FileNotFoundError), prepared.worker(CPU):
            pass


def test_a_full_disk_stops_before_the_first_copy(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = SimpleNamespace(free=PATCH)
    monkeypatch.setattr(disk.shutil, "disk_usage", lambda _: usage)
    monkeypatch.setattr(placement, "each", lambda *_: pytest.fail("read"))
    with ExitStack() as resources, pytest.raises(MemoryError, match="local disk"):
        world.place(resources, room=ROOM)


def test_the_restart_check_and_the_timing_read_from_disk_too(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key, value in dict(UPDATES=10, SAVED=5, WARMUP=2).items():
        monkeypatch.setattr(recovery, key, value)
    work = tmp_path / "work"
    work.mkdir()
    with ExitStack() as resources:
        prepared = world.place(resources, room=ROOM)
        with prepared.worker(CPU) as (data, info):
            cfg = data.bind(config())
            timed = time_updates(cfg, data, world.earlier.match001, CPU)
            report = check_recovery(cfg, data, CPU, work)
    assert timed["updates"] - timed["excluded_updates"] == 11
    assert timed["disk"]["updates"] == info["disk"]["examples"]
    assert timed["disk"]["bytes"] == info["disk"]["bytes"]
    assert not report["failed"], report["failures"]


def evaluation_host(
    world: World,
    tmp_path: Path,
    patch: pytest.MonkeyPatch,
    configs: dict[str, FlowConfig],
    checkpoints: dict[str, Path],
) -> None:
    """The entry of evaluate-group. Only the server and the GPU are replaced."""
    versions = AllMatch(world.root / "v1", world.source)
    for key, value in dict(
        experiments=lambda: configs,
        gpu_device=lambda: CPU,
        fetch=lambda _, run, smoke, name: checkpoints[name],
        AllMatch=lambda _: versions,
        earlier_versions=lambda _: world.earlier,
        Body=Mock(load=lambda *_: (mini_body(tmp_path), "sha")),
    ).items():
        patch.setattr(flow, key, value)
    if torch.cuda.is_available():
        torch.cuda.init()  # AdamW does it too, and must not see the name below
    gpu = SimpleNamespace(name="none")
    patch.setattr(torch.cuda, "get_device_properties", lambda _: gpu)
    patch.setattr(flow.subprocess, "check_output", lambda *_, **__: "abc")
    patch.setenv("LSB_JOBID", "1")
    patch.setenv("TENNIS_MEIJI_IA_INPUT_DIR", str(tmp_path))
    (tmp_path / "output").mkdir()
    patch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(tmp_path / "output"))


RUN = "20261228T000000Z-00ab"


def test_both_sets_are_scored_apart_with_the_checkpoint_of_training(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = NAME
    with ExitStack() as resources:
        prepared = world.place(resources, room=ROOM)
        with prepared.worker(CPU) as (data, _):
            cfg = data.bind(config(name))
            train(cfg, data, LocalArtifactStore(tmp_path / "run"), "x", CPU)
    configs = {n: config(n) for n in (name, "e033-b", "e029-vjepa-comb")}
    checkpoints = dict.fromkeys(configs, tmp_path / "run" / LAST)
    evaluation_host(world, tmp_path, monkeypatch, configs, checkpoints)
    flow.main(["evaluate", "configured", "allmatch-v1", name, RUN])
    output = tmp_path / "output"
    summary = json.loads((output / name / "summary.json").read_text())
    assert summary["rays_match_001"] and summary["rays_match_006"]
    assert summary["dataset"]["allmatch_version"] == inputs.VERSION
    result = summary["result"]
    assert result.keys() == {"match_001", "match_006"}  # and no mean of both
    names = result["match_001"]["names"]
    assert (names["views"], names["labels_reordered"]) == (1, 1)
    assert names["labels_moved_in_singles"] == 0
    names = result["match_006"]["names"]
    assert (names["labels_reordered"], names["labels_moved_in_singles"]) == (0, 4)

    (output / name).rename(tmp_path / "scored")
    for arguments, message in (
        (["train", "configured", "allmatch-v1", name], "Runs on all matches"),
        (["evaluate", "configured", "match001-v1", name, RUN], "Runs on all matches"),
        (["evaluate", "configured", "allmatch-v1", name, RUN, "--meiji-val"], "val"),
        (["evaluate", "configured", "allmatch-v1", "e033-b", RUN], "for the run on"),
        (["evaluate", "configured", "allmatch-v1", "e029-vjepa-comb", RUN], "for the"),
    ):
        with pytest.raises(ValueError, match=message):
            flow.main(arguments)
        (output / arguments[3]).rmdir()


def saved_by_e029(world: World, output: Path) -> Path:
    """An evaluation of E029, with its own names, labels and calibration."""
    first = world.earlier.match001
    (output / "predictions").mkdir(parents=True)
    rng = np.random.default_rng(29)
    for row in first.rows:
        if row["split"] == "val":
            n = row["frames"]
            six = np.tile(np.array([1, 0, 0, 0, 1, 0], np.float32), (n, 4, 22, 1))
            scene = dict(
                ball_3d=rng.normal(0, 3, (n, 3)).astype(np.float32),
                player_position=rng.normal(0, 5, (n, 4, 3)).astype(np.float32),
                root_6d=six[:, :, 0],
                body_6d=six[:, :, 1:],
                smpl_betas=np.zeros((4, 10), np.float32),
                scale=np.ones(4, np.float32),
            )
            np.savez(output / "predictions" / row["file"], **scene)  # type: ignore[arg-type]
    cfg = config("e029-vjepa-comb")
    manifest = file_sha256(world.root / "local" / SPEC.version / "manifest.json")
    summary = dict(
        experiment="e029-vjepa-comb",
        config=cfg.model_dump(),
        dataset=dict(
            teacher_sha256=common.TEACHER,
            inputs_sha256=INPUT_SHA,
            skeleton_sha256=common.SKELETON_SHA,
            ball_sha256=BALL_SHA,
            feature_manifest_sha256=manifest,
        ),
        generation_weights="ema",
        source_run="old",
        source_sha256="c",
    )
    save_json(summary, output / "summary.json")
    return output


def test_the_run_is_scored_alone_and_beside_saved_predictions_of_e029(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From the checkpoint of E034 to the tables of ``allmatch.tables``."""
    with ExitStack() as resources, world.place(resources).worker(CPU) as (data, _):
        cfg = data.bind(config())
        train(cfg, data, LocalArtifactStore(tmp_path / "run"), "x", CPU)
    configs = {NAME: config()}
    checkpoint = tmp_path / "run" / LAST
    evaluation_host(world, tmp_path, monkeypatch, configs, {NAME: checkpoint})
    flow.main(["evaluate", "configured", "allmatch-v1", NAME, RUN])
    output = tmp_path / "output" / NAME

    # Post2 is replaced by a shift of the ball by one metre.
    events: list[Any] = []
    body = mini_body(tmp_path)

    class Shift:
        body_sha256 = "sha"

        def __init__(self, *_: object) -> None:
            self.body = body

        def __call__(self, raw: Scene, camera: Any, pose: Any, *rest: Any) -> Any:
            events.append((camera, pose, *rest))
            refined = raw._replace(ball=raw.ball + torch.tensor([0.0, 0, 1]))
            return refined, body(refined)

    read = labels.AllMatchTeacher.read

    def reading_labels(self: Any, row: Row, *rest: Any) -> Any:
        events.append(row["file"])
        return read(self, row, *rest)

    monkeypatch.setattr(labels.AllMatchTeacher, "read", reading_labels)
    monkeypatch.setattr(tables, "Post2", Shift)
    monkeypatch.setattr(tables, "AllMatchInputs", lambda _: world.source)
    monkeypatch.setattr(tables, "VideoInputs", lambda _: world.earlier.match001)
    monkeypatch.setattr(
        tables,
        "SkeletonStore",
        lambda *_: SimpleNamespace(read=lambda row, _: f"first {row['file']}"),
    )
    monkeypatch.setattr(tables, "experiments", lambda: configs)
    marks = dict(source="", contacts=[[4.0, "shot"]])
    clips = ("match_001-clip_009", "video_002-clip_000", "match_006-clip_024")
    save_json(
        dict(
            schema_version=1,
            version=contacts.VERSION,
            inputs_sha256=world.source.manifest_sha,
            clips=dict.fromkeys(clips, marks),
        ),
        tmp_path / "contacts.json",
    )

    def score(name: str, *reference: str) -> dict[str, Any]:
        command = ["tables", "--root", str(world.root / "v1"), "--run", str(output)]
        command += ["--contacts", str(tmp_path / "contacts.json"), "--weights", "w"]
        command += [*reference, "--output", str(tmp_path / name)]
        monkeypatch.setattr("sys.argv", command)
        tables.main()
        result: dict[str, Any] = json.loads(
            (tmp_path / name / "tables.json").read_text()
        )
        return result

    alone = score("alone")
    # A prediction is fixed before the labels of its view are read.
    assert len(events) == 5 * 2
    for i in range(0, 10, 2):
        file = events[i + 1]
        row = next(r for r in world.source.rows if r["file"] == file)
        _, _, detector, slots = events[i]
        assert np.array_equal(detector, path_points(row, None)[0])  # not the input
        singles = row["match"] == "match_006"
        assert slots == ((False, True, True, False) if singles else None)
    assert {k: v["views"] for k, v in alone["sets"].items()} == {
        "match_001": 1,
        "match_006": 4,
        tables.FIRST: 3,
        tables.ADDED: 1,
    }
    assert alone["runs"].keys() == {NAME} and "reference" not in alone["notes"]
    assert alone["runs"][NAME]["examples_seen"] == 25 / 640

    def errors(path: Path, name: str, raised: float) -> Any:
        """At the times that the teacher found directly, and nan elsewhere."""
        truth = world.adopted[f"{name}.npz"]
        with np.load(path) as arrays:
            gap = arrays["ball_3d"] + [0, 0, raised] - truth["ball_3d"]
        return np.where(truth["eval_ball"], np.sqrt((gap**2).sum(-1)), np.nan)

    def of_run(name: str, raised: float) -> Any:
        part = "match_001" if name.startswith("match_001") else "match_006"
        return errors(output / part / f"predictions/{name}.npz", name, raised)

    first = [f"video_002-clip_000-cam{v}" for v in range(3)]
    added = "match_006-clip_024-cam0"
    for stage, raised in (("raw", 0), ("post2", 1)):
        found = alone["sets"]["match_006"]["scores"][stage][NAME]["ball_m"]
        by_clip = [
            np.mean([np.nanmean(of_run(name, raised)) for name in names])
            for names in (first, [added])
        ]
        assert found["mean"] == pytest.approx(np.mean(by_clip), rel=1e-5)
        # With two clips, a quarter of the draws holds only one of them.
        assert found["ci95"] == pytest.approx(sorted(by_clip), rel=1e-5)
        assert found["rallies"] == 2
        strata = alone["sets"][tables.ADDED]["strata"][stage][NAME]
        assert strata["ball_m/shot"]["mean"] is not None
        assert strata["ball_m/bounce"] == dict(rallies=0, mean=None, ci95=None)
    # The three worst of the four views, with the times where they are worst.
    listed = alone["sets"]["match_006"]["failures"]["ball_m"]
    after = {name: of_run(name, 1) for name in [*first, added]}
    worst = sorted(after, key=lambda name: -np.nanmean(after[name]))
    assert [f"{v['clip']}-{v['camera']}" for v in listed] == worst[:3]
    for view in listed:
        name = f"{view['clip']}-{view['camera']}"
        assert view["error"] == pytest.approx(np.nanmean(after[name]), rel=1e-5)
        (time_,) = view["times"]  # the whole view is shorter than half a second
        assert time_["time"] == np.nanargmax(after[name])
        assert time_["frame"] == 2 * time_["time"]
        assert time_["error"] == pytest.approx(np.nanmax(after[name]), rel=1e-5)
    assert (tmp_path / "alone/post2" / NAME / f"{added}.npz").exists()

    # The same numbers for the run, and E029 on match_001 at the same times.
    events.clear()
    e029 = saved_by_e029(world, tmp_path / "e029")
    options = ("--reference", str(e029), "--data", "data", "--skeletons", "m001")
    both = score("both", *options)
    assert len(events) == 5 * 2 + 1
    (camera, pose, detector, slots) = events[1]
    assert pose == "first clip_009-cam0.npz" and slots is None
    assert np.array_equal(detector, events[0][2])
    # Its own calibration.
    assert camera.translation.tolist() != events[0][0].translation.tolist()
    assert "reference" in both["notes"]
    for name, part in both["sets"].items():
        scores = part["scores"]["post2"]
        assert scores[NAME] == alone["sets"][name]["scores"]["post2"][NAME]
        assert part.get("failures") == alone["sets"][name].get("failures")
        assert (scores.keys() == {NAME}) == (name != "match_001")
    part = both["sets"]["match_001"]
    old = np.nanmean(
        errors(e029 / "predictions/clip_009-cam0.npz", "match_001-clip_009-cam0", 1)
    )
    cell = part["scores"]["post2"]["e029-vjepa-comb"]["ball_m"]
    assert cell["mean"] == pytest.approx(old, rel=1e-5) and cell["ci95"] is None
    difference = part["differences"]["post2"]["metrics"]
    gain = difference[f"{NAME} minus e029-vjepa-comb"]["ball_m"]["mean"]
    assert gain == pytest.approx(
        np.nanmean(of_run("match_001-clip_009-cam0", 1)) - old, abs=1e-4
    )

    # Other features, or a missing view, are refused.
    doc = json.loads((e029 / "summary.json").read_text())
    doc["dataset"]["feature_manifest_sha256"] = "0" * 64
    save_json(doc, e029 / "summary.json")
    with pytest.raises(ValueError, match="other video features"):
        score("refused", *options)


def job_host(
    world: World,
    tmp_path: Path,
    patch: pytest.MonkeyPatch,
    resources: ExitStack,
    **changes: object,
) -> Path:
    """``train-group`` on all matches, on small files and the CPU.

    Its processes run one after the other in this one: whatever the check leaves behind
    would reach the run.
    """
    configs = {NAME: config(NAME, **changes)}
    evaluation_host(world, tmp_path, patch, configs, {})
    for module in (group, job):
        patch.setattr(module, "experiments", lambda: configs)
        patch.setattr(module, "spawn_and_join", in_this_process)
    patch.setattr(group, "require_shared_gpu", lambda _: None)
    prepared = world.place(resources, ROOM)
    patch.setattr(group, "prepare_group", lambda *_, **__: (None, {NAME: prepared}))
    for key, value in dict(UPDATES=10, SAVED=5, WARMUP=2).items():
        patch.setattr(recovery, key, value)
    patch.setattr(job, "UPDATES", 30)
    patch.setattr(torch.cuda, "mem_get_info", lambda _: (6, 10))
    patch.setattr(flow, "store", lambda directory, _: LocalArtifactStore(directory))
    patch.setenv("TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT", "drive")
    patch.setenv("TENNIS_MEIJI_IA_DRIVE_OUTPUTS", "gdrive:test")
    command = ["group", "train-group", "allmatch-v1", "1"]
    patch.setattr("sys.argv", [*command, "--feature-placement", "pinned", NAME])
    return tmp_path / "output"


def in_this_process(target: Any, *args: Any, limit: float | None = None) -> int:
    try:
        target(*args)
    except SystemExit as exc:
        return int(exc.code or 0)
    except Exception:
        return 1
    return 0


def test_the_check_leaves_no_trace_in_the_run(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with ExitStack() as resources:
        output = job_host(world, tmp_path, monkeypatch, resources)
        group.main()
        with monkeypatch.context() as patch:
            passed = Mock(return_value=dict(passed=True))
            patch.setattr(group, "check_first", passed)
            (tmp_path / "plain").mkdir()
            patch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(tmp_path / "plain"))
            group.main()
    same_run(output / NAME, tmp_path / "plain" / NAME)
    assert passed.call_count == 1 and not (tmp_path / "plain" / job.REPORT).exists()

    check = json.loads((output / job.REPORT).read_text())
    assert check["passed"] and check["reasons"] == [] and check["returncode"] == 0
    timing = check["timing"]
    frames = {
        Path(r["file"]).stem: r["frames"]
        for r in world.source.rows
        if r["split"] == "train"
    }
    # Longest of all and on disk, in RAM (also in doubles), and in singles.
    kinds = ["match_002-clip_000-cam0", "match_002-clip_004-cam0"]
    kinds.append("video_000-clip_001-cam0")
    tried = [row["name"] for row in timing["longest"]]
    assert tried == kinds * (len(tried) // 3)
    feedback = {r["feedback"] for r in timing["longest"] if r["name"] == kinds[0]}
    assert feedback == {False, True}
    # Then the first updates of the run, up to the limit of the check.
    log = (output / job.ROWS).read_text().splitlines()
    rows = [json.loads(line) for line in log]
    assert timing["updates"] == len(rows) == 30
    _, trained = saved(output / NAME)
    timed = [r["name"] for r in rows[len(tried) :]]
    assert timed == [r["name"] for r in trained][: len(timed)]
    assert timing["timed_updates"] == len(timed)
    assert timing["mean_frames"] == sum(frames.values()) / 11
    assert timing["disk"]["updates"] == sum(
        "disk_bytes" in r for r in rows[len(tried) :]
    )
    assert timing["validations"] == 3  # after 10, 20 and 25 updates
    assert timing["train_hours"] * 3600 == pytest.approx(
        25 * timing["update_seconds"] + 3 * timing["validation_seconds"]
    )
    assert (
        not check["recovery"]["failed"] and check["memory"]["gpu_min_free_bytes"] == 6
    )
    assert check["memory"]["ram_min_available_bytes"] > 0


def test_the_check_runs_in_its_own_process_and_says_why_it_failed(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing is replaced in that process, and it finds no GPU."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with ExitStack() as resources:
        prepared = world.place(resources, ROOM)
        report = job.check_first(NAME, tmp_path, prepared)
    assert not report["passed"] and report["returncode"] == 1
    assert "GPU" in report["reasons"][0]


@pytest.mark.parametrize("harm", ["weights", "restart", "time", "stuck"])
def test_a_failed_check_starts_no_run(
    harm: str, world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    changes = dict(learning_rate=1e30) if harm == "weights" else {}
    published: list[str] = []

    def send(command: list[str], **_: object) -> None:
        published.append(command[-1].removeprefix("gdrive:test/"))

    with ExitStack() as resources:
        output = job_host(world, tmp_path, monkeypatch, resources, **changes)
        monkeypatch.setattr(group.subprocess, "run", send)
        monkeypatch.setattr(flow, "main", lambda *_: pytest.fail("the run started"))
        if harm == "restart":
            broken = dict(failed=True, failures=["C: update 6 differs"])
            monkeypatch.setattr(job, "check_recovery", lambda *_: broken)
        if harm == "time":
            monkeypatch.setattr(job, "LIMIT_HOURS", 1e-9)
        if harm == "stuck":
            late = Mock(side_effect=TimeoutError("no end within 3600 s, killed"))
            monkeypatch.setattr(job, "spawn_and_join", late)
        with pytest.raises(SystemExit, match=f"{NAME} did not start") as stop:
            group.main()
    assert stop.value.code not in (0, None)
    message = {
        "weights": "FloatingPointError: Non-finite flow loss",
        "restart": "restart: C: update 6 differs",
        "time": "the limit is 1e-09 h",
        "stuck": "time of the check: no end within 3600 s",
    }[harm]
    check = json.loads((output / job.REPORT).read_text())
    assert not check["passed"] and message in "; ".join(check["reasons"])
    assert message in str(stop.value)
    assert json.loads((output / "summary.json").read_text())["failed"]
    timed = harm in ("restart", "time")
    assert ("timing" in check) == timed
    logs = [job.REPORT, "summary.json"] + ([job.ROWS] if timed else [])
    assert sorted(published) == sorted(logs)


class Stopped(Exception):
    """The supervisor ends the job."""


class Drive(LocalArtifactStore):
    """Keeps what arrives in ``arrived``. It is out while a step of ``out`` is sent."""

    def __init__(self, directory: Path, arrived: Path, out: set[int]) -> None:
        super().__init__(directory)
        self.arrived, self.out = arrived, out

    def publish_file(self, path: Path) -> None:
        super().publish_file(path)
        manifest = self.local_root / MANIFEST
        step = json.loads(manifest.read_text())["step"] if manifest.exists() else 0
        if step in self.out:
            raise ArtifactStoreError(f"no answer at update {step}")
        target = self.arrived / self.relative_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)

    def fetch_file(self, path: Path) -> None:
        raise ArtifactStoreError("Drive must not be read")


def runs_on_server(
    world: World, tmp_path: Path, patch: pytest.MonkeyPatch, out: set[int]
) -> Callable[..., Path]:
    """Starts ``train`` as a job of its own, and says where its files are."""
    fetch = flow.fetch
    evaluation_host(world, tmp_path, patch, {NAME: config()}, {})
    patch.setattr(flow, "fetch", fetch)
    patch.setattr(saving, "PAUSES", (0.0, 0.0))
    patch.setenv("TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT", "a/outputs/mono_scene_fm/b/c/d")

    def store(directory: Path, _: str) -> Drive:
        run = directory.parents[1].name
        return Drive(directory, tmp_path / "drive" / run, out)

    patch.setattr(flow, "store", store)

    def start(attempt: str, *run: str) -> Path:
        output = tmp_path / "runs" / attempt / "result-files"
        output.mkdir(parents=True)
        patch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(output))
        with ExitStack() as resources:
            prepared = world.place(resources, room=ROOM)
            flow.main(["train", "configured", "allmatch-v1", NAME, *run], prepared)
        return output / NAME

    return start


def named(directory: Path) -> tuple[int, Path]:
    doc = json.loads((directory / MANIFEST).read_text())
    path = directory / LAST.parent / doc["file"]
    assert file_sha256(path) == doc["sha256"]
    return doc["step"], path


def test_a_run_goes_on_without_drive_and_ends_the_same(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: Any
) -> None:
    """Checkpoints after updates 10, 20 and 25. Drive is out for the first two."""
    out = {10, 20}
    start = runs_on_server(world, tmp_path, monkeypatch, out)
    output = start(RUN)
    assert named(output)[0] == 25 and named(output)[1].name == LAST.name
    assert named(tmp_path / "drive" / RUN)[0] == 25
    key = "checkpoint_not_sent"
    told = {r["step"]: r[key]["step"] for r in saved(output)[1] if key in r}
    assert told == {11: 10, 21: 20}
    summary = json.loads((output / "summary.json").read_text())
    unsent = summary["result"]["checkpoints_not_sent"]
    assert [(x["step"], x["error"]) for x in unsent] == [
        (10, "no answer at update 10"),
        (20, "no answer at update 20"),
    ]
    warnings = capfd.readouterr().err
    assert "after update 10 is NOT on Drive" in warnings
    assert "after update 20 is NOT on Drive" in warnings

    out.clear()
    plain = start("20261228T000000Z-0002")
    same_run(output, plain)
    summary = json.loads((plain / "summary.json").read_text())
    assert summary["result"]["checkpoints_not_sent"] == []


def test_the_last_checkpoint_has_to_arrive(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = runs_on_server(world, tmp_path, monkeypatch, {25})
    with pytest.raises(ArtifactStoreError, match="no answer at update 25"):
        start(RUN)
    output = tmp_path / "runs" / RUN / "result-files" / NAME
    # The server keeps the finished run, and an evaluation can read it.
    assert named(output)[0] == 25
    assert named(tmp_path / "drive" / RUN)[0] == 20
    monkeypatch.setenv(
        "TENNIS_MEIJI_IA_OUTPUT_DIR", str(tmp_path / "runs/other/result-files")
    )
    assert flow.fetch(tmp_path / "unused", RUN, False, NAME) == named(output)[1]


@pytest.mark.parametrize(("out", "ended"), [({10, 20}, True), ({25}, False)])
def test_only_the_last_checkpoint_decides_how_the_job_ends(
    out: set[int],
    ended: bool,
    world: World,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``train-group`` from its check to its exit code."""
    published: list[str] = []
    monkeypatch.setattr(saving, "PAUSES", (0.0,))
    monkeypatch.setattr(
        group, "publish", lambda paths: published.extend(p.name for p in paths)
    )
    with ExitStack() as resources:
        output = job_host(world, tmp_path, monkeypatch, resources)
        monkeypatch.setattr(
            flow, "store", lambda path, _: Drive(path, tmp_path / "drive", out)
        )
        if ended:
            group.main()
        else:
            with pytest.raises(SystemExit) as stop:
                group.main()
            assert stop.value.code == 1
    summary = json.loads((output / "summary.json").read_text())
    assert summary["failed"] is not ended
    assert [run["returncode"] for run in summary["runs"]] == [0 if ended else 1]
    assert ("summary.json" in published) is not ended
    assert named(output / NAME)[0] == 25


def test_a_stopped_run_goes_on_from_a_checkpoint_that_drive_never_got(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``train-group NAME@RUN``, against a run that was never stopped."""
    out: set[int] = set()
    start = runs_on_server(world, tmp_path, monkeypatch, out)
    whole = start("20261228T000000Z-0001")

    # Drive is out after update 20 of 25, and the job ends between two attempts.
    out.add(20)
    clock = SimpleNamespace(monotonic=time.monotonic, sleep=Mock(side_effect=Stopped))
    with monkeypatch.context() as patch, pytest.raises(Stopped):
        patch.setattr(saving, "time", clock)
        start(RUN)
    left = tmp_path / "runs" / RUN / "result-files" / NAME
    step, checkpoint = named(left)
    # The two latest ones are kept, and the last one exists only at the end.
    assert step == 20 and len(list(checkpoint.parent.glob("*.ckpt"))) == 2
    assert named(tmp_path / "drive" / RUN)[0] == 10
    resumed = start("20261228T000000Z-0003", RUN)
    summary = json.loads((resumed / "summary.json").read_text())
    assert summary["source_from"] == "server"
    (state, rows), (other, others) = saved(whole), saved(resumed)
    assert [r["step"] for r in others] == [21, 22, 23, 24, 25]
    for row, again in zip(rows[20:], others, strict=True):
        assert (row["name"], row["train"]) == (again["name"], again["train"])
    for key in ("model", "ema", "optimizer", "rng", "dropout_rng"):
        torch.testing.assert_close(state[key], other[key], rtol=0, atol=0)


def test_every_version_is_checked_against_its_inputs_and_files(world: World) -> None:
    row = world.source.rows[0]
    for name in ("skeletons", "balls-i935", "teacher"):
        root = world.root / "v1" / name
        file, manifest = root / row["file"], root / "manifest.json"
        good, doc = file.read_bytes(), manifest.read_text()
        file.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
        with pytest.raises(ValueError, match="SHA-256"):
            AllMatch(world.root / "v1", world.source).view(row)
        file.write_bytes(good)
        manifest.write_text(doc.replace(world.source.manifest_sha, "f" * 64))
        with pytest.raises(ValueError):
            AllMatch(world.root / "v1", world.source)
        manifest.write_text(doc)
    AllMatch(world.root / "v1", world.source).view(row)


def test_ball_points_come_from_the_one_place_that_detected_them(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def older(value: float) -> Any:
        return lambda row, table: torch.full((row["frames"], 4), value)

    found = balls.Detections.__new__(balls.Detections)
    found.source, found.earlier, found.method = world.source, world.earlier, "i935"
    found.new = [tmp_path / "job1", tmp_path / "job2"]
    found.stores = [
        (world.earlier.match001, older(1)),
        (world.earlier.meiji3, older(2)),
    ]
    for path in found.new:
        path.mkdir()
    monkeypatch.setattr(balls, "load_view", lambda *_: "raw")
    monkeypatch.setattr(balls, "ball_points", lambda *_: np.full((14, 4), 3.0))
    rows = {r["file"]: r for r in world.source.rows}

    def value(name: str) -> float:
        row = rows[name]
        return float(found.read(row, world.source.read(row))[0][0, 0])

    assert value("match_001-clip_000-cam0.npz") == 1
    assert value("video_002-clip_000-cam1.npz") == 2
    new = "match_002-clip_000-cam0.npz"
    with pytest.raises(ValueError, match="detected 0 times"):
        value(new)
    (tmp_path / "job1" / new).touch()
    assert value(new) == 3
    (tmp_path / "job2" / new).touch()
    with pytest.raises(ValueError, match="detected 2 times"):
        value(new)


def test_another_film_or_time_is_not_the_same_view(world: World) -> None:
    rows = {r["file"]: r for r in world.source.rows}
    row = rows["video_000-clip_001-cam1.npz"]
    table = world.source.read(row)
    assert world.earlier.find(row, table).row["clip"] == "video_000-clip_001"
    for key, index in (("frame", 3), ("pts", 0), ("patch_center_s", -1)):
        moved = table[key].copy()
        moved[index] += 1
        with pytest.raises(ValueError, match="other pictures"):
            world.earlier.find(row, table | {key: moved})
    with pytest.raises(ValueError, match="other pictures"):
        world.earlier.find(dict(row, media_sha256="f" * 64), table)
    # The calibration may differ, as it does for match_001.
    row = rows["match_001-clip_000-cam0.npz"]
    table = world.source.read(row)
    found = world.earlier.find(row, table)
    assert not np.array_equal(found.table["t"], table["t"])
    assert world.earlier.source(rows["match_002-clip_000-cam0.npz"]) is None


def test_configurations_and_datasets_stay_apart(world: World) -> None:
    with ExitStack() as resources:
        prepared = world.place(resources)
        with prepared.worker(CPU) as (data, _):
            assert data.bind(config()).allmatch_version == inputs.VERSION
            other = config("e033-b")
            with pytest.raises(ValueError, match="All-match configuration"):
                data.bind(other)
            old = replace(data, identity=dict(data.identity))
            del old.identity["allmatch_version"]
            with pytest.raises(ValueError, match="All-match configuration"):
                old.bind(config())
