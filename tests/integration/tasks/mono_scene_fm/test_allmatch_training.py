"""All matches from their versions to the updates and the scores, on small files.

The writers and readers are the real ones. Only the pinned SHA-256 values and the
directories of the server are replaced.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from itertools import chain, repeat
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.allmatch import (
    contacts,
    inputs,
    job,
    placement,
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
from src.tasks.mono_scene_fm.evaluation.report import evaluate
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
from src.tasks.mono_scene_fm.training import disk, ending, pinned, recovery, saving
from src.tasks.mono_scene_fm.training import placement as training_placement
from src.tasks.mono_scene_fm.training.data import (
    Example,
    statistics,
)
from src.tasks.mono_scene_fm.training.disk import SharedDisk
from src.tasks.mono_scene_fm.training.objective import flow_loss
from src.tasks.mono_scene_fm.training.placement import PreparedData, spawn_and_join
from src.tasks.mono_scene_fm.training.recovery import check_recovery
from src.tasks.mono_scene_fm.training.runner import network, order_at, restore, train
from src.tasks.mono_scene_fm.training.saving import LAST, MANIFEST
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
# Of the 51 patches 13 go to the GPU, 16 to RAM and 22 stay on disk: the buffers in RAM
# hold three times the largest of these, 5 patches, and the 4 of the validation.
ON_GPU, ROOM = 13 * PATCH, 36 * PATCH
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
NAME = "e034-allmatch-video"
VAL = "match_001-clip_009-cam0"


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
    position = places + rng.normal(0, 0.1, (n, 4, 3)) + [shift, 0, 0]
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

    def place(
        self, resources: ExitStack, room: int | None = None, **options: Any
    ) -> PreparedData:
        """``room`` bytes of RAM beside the budget of the processes, and 13 patches on
        the GPU. None: enough RAM for everything."""
        return placement.place(
            self.data,
            self.features(),
            SharedDisk(1e6),
            CPU,
            resources,
            start=time.monotonic(),
            ends=time.time() + 48 * 3600,
            ram=pinned.private_bytes(1) + (room or 2 * sum(self.files())),
            **(dict(gpu=0 if room is None else ON_GPU) | options),
        )

    def grid(self, name: str) -> Path:
        (path,) = (self.root / "nfs").glob(f"*/{name}/features.safetensors")
        return path


def write_features(
    root: Path,
    source: Any,
    rows: list[Row],
    sha: str,
    commit: str = "abc",
    seed: int = 0,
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
        rng = torch.Generator().manual_seed(seed + sum(row["file"].encode()))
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


def write_world(root: Path, patch: pytest.MonkeyPatch, shift: float = 0.0) -> World:
    """``shift`` metres move the labels of every view that is not for training, all of
    them to one side."""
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
    patch.setattr(allmatch, "shared_feature_directory", lambda v: root / "nfs" / v)
    parts = [
        (root / "nfs" / SPEC.version, earlier.match001, INPUT_SHA),
        (
            root / "nfs" / allmatch.MEIJI3_FEATURES,
            earlier.meiji3,
            earlier.meiji3.manifest_sha,
        ),
    ]
    for part in allmatch.PARTS:
        own = AllMatchInputs(source.directory, part=part, digest=digest)
        parts.append((root / "nfs" / allmatch.part_version(part), own, digest))
    for number, (directory, origin, sha) in enumerate(parts):
        write_features(directory, origin, origin.rows, sha, f"commit{number}")

    teacher = labels.Adopted(root / "adopted", labels.ADOPTED_SHA)
    labels.build(source, rows, teacher, root / "v1/teacher")
    data = AllMatch(root / "v1", source)
    return World(root, source, earlier, data, adopted)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    monkeypatch.chdir(tmp_path)
    feedback_body(tmp_path, monkeypatch)
    _fake_registration(monkeypatch)
    monkeypatch.setattr(disk, "CHUNK", PATCH // 2 + 100)  # chunks end inside patches
    # The server's job has these. Neither may get a file, and only one is ever read.
    (tmp_path / "scratch").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "scratch"))
    monkeypatch.delenv("TENNIS_MEIJI_IA_INPUT_DIR", raising=False)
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
    keys = ("step", "name", "frames", "train", "grad_norm_before_clip")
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


def tree(root: Path) -> dict[str, tuple[int, int]]:
    """Every file with its size and time."""
    files = (p for p in root.rglob("*") if p.is_file())
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in files}


def test_where_the_grids_are_changes_nothing(world: World, tmp_path: Path) -> None:
    asset = tmp_path / "ckpt/body_models/smplx/SMPLX_NEUTRAL.npz"
    (tmp_path / "sha.txt").write_text(file_sha256(asset))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    total = sum(world.files())
    assert total == 51 * PATCH
    ram, tiered = tmp_path / "ram", tmp_path / "tiered"
    before = tree(tmp_path)
    try:
        with ExitStack() as resources:
            whole = world.place(resources)
            summary = whole.summary()
            assert summary["shared_train_bytes"] == total
            assert summary["disk"]["examples"] == summary["gpu_train_bytes"] == 0
            run_in_process(whole, config(), ram)
        with ExitStack() as resources:
            prepared = world.place(resources, ROOM)
            summary = prepared.summary()
            assert summary["gpu_train_bytes"] == 13 * PATCH
            assert summary["shared_train_bytes"] == 16 * PATCH
            assert summary["disk"]["bytes"] == 22 * PATCH
            assert summary["disk"]["by_version"] == {
                SPEC.version: 1,
                allmatch.MEIJI3_FEATURES: 1,
                "allmatch-match_002-vjepa21-g-v1": 4,
            }
            staging = (3 * 5 + 4) * PATCH
            assert summary["memory_plan"]["staging_bytes"] == staging
            # Those on the GPU and in RAM were read once, the others not yet.
            heads = (
                sum(
                    world.grid(e.row["file"][:-4].removeprefix("match_001-"))
                    .stat()
                    .st_size
                    for e in [*prepared.verified.train, *prepared.verified.val]
                )
                - (51 + 4) * PATCH
            )
            assert summary["disk"]["read_bytes"] == 29 * PATCH + heads
            assert summary["disk"]["limit_mb_per_s"] == 1e6
            # A process of its own, as in the job.
            assert spawn_and_join(run_in_process, prepared, config(), tiered) == 0
        same_run(ram, tiered)
        report = json.loads((tiered / "report.json").read_text())["report"]
        _, rows = saved(tiered)
        place = {e.name: "disk" if e.disk else e.on_device for e in views_of(prepared)}
        size = {e.name: (e.row["frames"] + 1) // 2 * PATCH for e in views_of(prepared)}
        for row in rows:
            here, bytes_ = place[row["name"]], size[row["name"]]
            assert row["feature_bytes"] == (0 if here is True else bytes_)
            assert row.get("disk_bytes") == (bytes_ if here == "disk" else None)
        assert {place[r["name"]] for r in rows} == {"disk", True, False}
        from_disk = sum(r.get("disk_bytes", 0) for r in rows)
        assert report["disk"]["bytes"] == from_disk
        # Also the validations after 10, 20 and 25 updates. A grid that is read ahead and
        # never used would show here.
        assert report["all_reads"]["read_bytes"] == from_disk + 3 * 4 * PATCH
        assert report["disk"]["repeated_reads"] == 0
        # The order is that of the seed over all 11 views, as in every other run.
        names = [
            Path(r["file"]).stem for r in world.source.rows if r["split"] == "train"
        ]
        assert not any("006" in name for name in names)
        assert [r["name"] for r in rows] == [
            names[order_at(i, 11, 42)] for i in range(25)
        ]
        # No copy anywhere: the only new files are those of the two runs.
        new = {k: v for k, v in tree(tmp_path).items() if before.get(k) != v}
        runs = (f"{ram}/", f"{tiered}/")
        assert new and all(path.startswith(runs) for path in new)
        assert not any(path.endswith(".safetensors") for path in new)
    finally:
        torch.set_num_threads(threads)


def views_of(prepared: PreparedData) -> list[Any]:
    """The train examples, with the place of their grids and without values."""
    return [
        SimpleNamespace(
            name=f"{e.row['clip']}-{e.row['camera']}",
            row=e.row,
            disk=e.disk,
            on_device=e.on_device,
        )
        for e in prepared.verified.train
    ]


def test_labels_slots_and_splits_reach_the_model(world: World) -> None:
    with ExitStack() as resources:
        prepared = world.place(resources, room=ROOM)
        with prepared.worker(CPU) as (data, _):
            assert data.pinned and data.staging is not None
            views = {e.name: e for e in [*data.train, *data.val]}
            assert [e.name for e in data.val] == [VAL]
            assert {e.row["match"] for e in data.train} == {
                "match_001",
                "match_002",
                "match_004",
            }
            for name in ("match_002-clip_000-cam0", "video_000-clip_001-cam2"):
                e, truth = views[name], world.adopted[f"{name}.npz"]
                assert np.array_equal(
                    e.teacher["player_position"], truth["player_position"]
                )
                assert e.teacher["ball_weight"].all()  # also the estimated ball
            assert all(e.pose is None and e.ball_2d is None for e in views.values())
            doubles = views["match_002-clip_000-cam0"]
            single = views["video_000-clip_001-cam0"]
            assert doubles.player_slots == (True, True, True, True)
            assert single.player_slots == (True, False, True, False)
            assert not single.weights().players[:, [1, 3]].any()
            assert not single.pelvis_weight()[:, [1, 3]].any()
            # Scoring reads no estimated ball. The loss projects with the new camera.
            val = views[VAL]
            assert val.teacher["ball_weight"].tolist() == [1.0] * 7 + [0.0]
            table = world.source.read(val.row)
            assert np.array_equal(val.camera().translation, table["t"])
            # Every checkpoint says what the model is not given.
            assert data.identity["model_inputs"] == allmatch.MODEL_INPUTS
            assert {v for k, v in allmatch.MODEL_INPUTS.items() if "2d" in k} == {
                "not used"
            }


def test_an_empty_slot_and_the_camera_in_the_loss(world: World) -> None:
    """Labels of nobody change no loss and no gradient. The camera only projects."""
    with ExitStack() as resources, world.place(resources).worker(CPU) as (data, _):
        cfg = data.bind(config(dropout=0.0))
        stats = statistics(data.train)
        single = next(e for e in data.train if e.row["match"] == "match_004")
        torch.manual_seed(0)
        model = network(cfg, CPU)
        with torch.no_grad():  # a fresh model gives zeros
            for parameter in model.parameters():
                parameter.add_(0.05 * torch.randn_like(parameter))

        def losses(example: Example) -> tuple[dict[str, float], list[torch.Tensor]]:
            model.zero_grad()
            terms = flow_loss(model, example, stats, torch.Generator().manual_seed(4))
            terms["total"].backward()
            grads = [p.grad.clone() for p in model.parameters() if p.grad is not None]
            return {k: float(v) for k, v in terms.items()}, grads

        def labels_of(slots: list[int]) -> Example:
            changed = {k: v.copy() for k, v in single.teacher.items()}
            for key in ("player_position", "root_6d", "body_6d", "player_kp_3d"):
                changed[key][:, slots] += 0.3
            for key in ("smpl_betas", "scale"):
                changed[key][slots] += 0.3
            return replace(single, teacher=changed)

        expected, grads = losses(single)
        found, same = losses(labels_of([1, 3]))
        assert found == expected
        assert all(torch.equal(a, b) for a, b in zip(grads, same, strict=True))
        found, _ = losses(labels_of([2]))
        assert all(found[k] != expected[k] for k in ("pelvis", "root", "body", "fk"))
        table = single.table | dict(t=single.table["t"] + [0, 0, 5])
        found, _ = losses(replace(single, table=table))
        differ = {k for k in expected if found[k] != expected[k]}
        assert differ == {"projection_ball", "projection_pelvis", "total"}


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
            other.adopted[f"{VAL}.npz"]["ball_3d"],
            world.adopted[f"{VAL}.npz"]["ball_3d"],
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


def job_record(
    patch: pytest.MonkeyPatch, run: Path, minutes: int = 2880, **memory: object
) -> float:
    """What the supervisor of a job writes. Returns when its work began."""
    began = datetime(2026, 12, 28, 14, 30, tzinfo=UTC)
    states = [("submitted", -3600), ("preflight", 0), ("running", 60)]
    history = [
        dict(
            state=state,
            at=f"{began + timedelta(seconds=seconds):%Y-%m-%dT%H:%M:%SZ}",
        )
        for state, seconds in states
    ]
    (run / "record").mkdir()
    save_json(
        dict(history=history, resources=dict(wall_minutes=minutes, **memory)),
        run / "record/status.json",
    )
    patch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(run / "result-files"))
    return began.timestamp()


def test_the_job_ends_two_days_after_its_work_began(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not after it was submitted: it may wait for others in the queue."""
    began = job_record(monkeypatch, tmp_path)
    assert job.job_end() == began + 48 * 3600


def test_the_plan_is_made_of_what_the_job_has_reserved_and_for_how_long(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    later = dict(mb=40 * 1024, after_minutes=90)
    for number, (gigabytes, less, held) in enumerate(
        ((256, later, 90 * 60), (288, later, 90 * 60), (256, None, math.inf))
    ):
        run = tmp_path / str(number)
        run.mkdir()
        began = job_record(
            monkeypatch, run, memory_mb=gigabytes * 1024, memory_later=less
        )
        assert job.job_memory() == (gigabytes * pinned.GB, began + held)
    assert pinned.JOB_BYTES == 256 * pinned.GB


@pytest.mark.parametrize("left", [590, 660])
def test_no_grid_is_read_after_the_reservation_has_gone_to_others(
    world: World, monkeypatch: pytest.MonkeyPatch, left: int
) -> None:
    """The check of the free RAM knows nothing of what LSF has promised to others."""
    held = time.time() + left
    with ExitStack() as resources:
        if left > placement.HELD_SECONDS:
            assert world.place(resources, held=held).disk is not None
            return
        monkeypatch.setattr(placement, "load", lambda *_: pytest.fail("read"))
        with pytest.raises(MemoryError, match="Too late for the grids"):
            world.place(resources, held=held)


def test_others_who_take_the_ram_meanwhile_stop_the_loading(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Files are read side by side, and each of them asks for what is left.
    free = chain([10**12, 10**12], repeat(5 * pinned.GB))
    monkeypatch.setattr(pinned, "ram_available", lambda: next(free))
    monkeypatch.setattr(placement, "SHOWN", 1)
    with (
        ExitStack() as resources,
        pytest.raises(MemoryError, match="5000000000 bytes of RAM are left"),
    ):
        world.place(resources)


def test_what_a_run_holds_beside_its_grids_is_counted_everywhere(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    beside, total = 7 * pinned.GB, sum(world.files())
    monkeypatch.setattr(placement, "SHOWN", 1)
    # In what goes to RAM, and in what the job needs.
    with ExitStack() as resources:
        whole = world.place(resources).summary()
    with ExitStack() as resources:
        less = world.place(resources, beside=2 * total - 40 * PATCH).summary()
    with ExitStack() as resources:
        same = world.place(resources, 2 * total + beside, gpu=0, beside=beside)
        plan = same.summary()["memory_plan"]
    assert whole["disk"]["bytes"] == 0 < less["disk"]["bytes"]
    assert plan["shared_bytes"] == whole["memory_plan"]["shared_bytes"]
    needed = whole["memory_plan"]["ram_required_bytes"] + beside
    assert plan["ram_required_bytes"] == needed and plan["beside_bytes"] == beside
    with ExitStack() as resources, pytest.raises(MemoryError, match="job limit"):
        world.place(
            resources, 2 * total + beside, gpu=0, beside=beside, job=needed - 1
        )

    # And in what has to stay free while the grids are read.
    def left(bytes_free: int) -> None:
        free = chain([10**12], repeat(bytes_free))
        monkeypatch.setattr(pinned, "ram_available", lambda: next(free))

    process = needed - beside - plan["shared_bytes"]
    for extra in (0, beside):
        left(process + extra)
        with ExitStack() as resources:
            world.place(resources, 2 * total + beside, gpu=0, beside=extra)
        left(process + extra - 1)
        with ExitStack() as resources, pytest.raises(MemoryError, match="are left"):
            world.place(resources, 2 * total + beside, gpu=0, beside=extra)


def without(world: World, name: str) -> None:
    """Take the last view out of one version, as if its job had not finished."""
    path = world.root / name / "manifest.json"
    doc = json.loads(path.read_text())
    path.write_text(json.dumps(dict(doc, examples=doc["examples"][:-1])))


@pytest.mark.parametrize(
    ("harm", "message"),
    [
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
    harm: Any,
    message: str,
    world: World,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harm(world)
    job_record(monkeypatch, tmp_path)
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


def damage(path: Path) -> None:
    """The last bit, with the size and the time stamp of before."""
    stat = path.stat()
    with path.open("r+b") as handle:
        handle.seek(-1, os.SEEK_END)
        last = handle.read(1)
        handle.seek(-1, os.SEEK_END)
        handle.write(bytes([last[0] ^ 1]))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def test_a_wrong_grid_on_disk_ends_the_run_before_its_update(
    world: World, tmp_path: Path
) -> None:
    """It was wrong before the run, and nobody has read it until its first update."""
    name = "match_002-clip_002-cam0"
    damage(world.grid(name))
    with ExitStack() as resources:
        prepared = world.place(resources, room=ROOM)
        with prepared.worker(CPU) as (data, _):
            cfg = data.bind(config())
            store = LocalArtifactStore(tmp_path / "run")
            with pytest.raises(ValueError, match=f"{name}.*SHA-256 mismatch"):
                train(cfg, data, store, "x", CPU)
    names = [Path(r["file"]).stem for r in world.source.rows if r["split"] == "train"]
    order = [names[order_at(i, 11, 42)] for i in range(25)]
    log = tmp_path / "run/logs/version_0/metrics.jsonl"
    done = log.read_text().splitlines() if log.exists() else []
    before = order[: order.index(name)]
    # Its error may come up while the update before it is still under way.
    assert [json.loads(row)["name"] for row in done] in (before, before[:-1])
    assert not (tmp_path / "run" / LAST).exists()


@pytest.mark.parametrize("name", ["match_002-clip_000-cam0", "match_002-clip_004-cam0"])
def test_a_wrong_grid_never_gets_to_the_gpu_or_ram(name: str, world: World) -> None:
    damage(world.grid(name))
    with (
        ExitStack() as resources,
        pytest.raises(ValueError, match=f"{name}.*SHA-256 mismatch"),
    ):
        world.place(resources, room=ROOM)


def test_wrong_validation_grids_and_scores_are_refused(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    damage(world.grid("clip_009-cam0"))
    with ExitStack() as resources, world.place(resources).worker(CPU) as (data, _):
        assert data.val[0].features.is_meta  # no way around ``loaded``
        cfg = data.bind(config())
        with pytest.raises(ValueError, match="clip_009-cam0.*SHA-256 mismatch"):
            train(cfg, data, LocalArtifactStore(tmp_path / "run"), "x", CPU)


def test_a_missing_or_cut_grid_stops_before_any_is_loaded(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(placement, "load", lambda *_: pytest.fail("read"))
    path = world.grid("clip_009-cam0")
    os.truncate(path, path.stat().st_size - 1)
    with ExitStack() as resources, pytest.raises(ValueError, match="one BF16 grid"):
        world.place(resources, room=ROOM)
    path.unlink()
    with ExitStack() as resources, pytest.raises(FileNotFoundError):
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
    assert timed["disk"]["updates"] == info["disk"]["examples"] == 6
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

    def fetch(_: Path, run: str, smoke: bool, name: str, progress: Any) -> Path:
        assert isinstance(progress, ending.Progress)  # Drive may be slow
        return checkpoints[name]

    for key, value in dict(
        experiments=lambda: configs,
        gpu_device=lambda: CPU,
        fetch=fetch,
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
    (tmp_path / "output").mkdir()
    patch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(tmp_path / "output"))


RUN = "20261228T000000Z-00ab"
# No machine has it: a job that fails in a test must not reach a real Drive.
REMOTE = "no-such-remote:test"


def test_both_sets_are_scored_apart_with_the_checkpoint_of_training(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = NAME
    with ExitStack() as resources:
        prepared = world.place(resources, room=ROOM)
        with prepared.worker(CPU) as (data, _):
            cfg = data.bind(config(name))
            train(cfg, data, LocalArtifactStore(tmp_path / "run"), "x", CPU)
    configs = {n: config(n) for n in (name, "e033-b", "e005-vjepa-fm")}
    checkpoints = dict.fromkeys(configs, tmp_path / "run" / LAST)
    evaluation_host(world, tmp_path, monkeypatch, configs, checkpoints)
    flow.main(["evaluate", "configured", "allmatch-v1", name, RUN])
    output = tmp_path / "output"
    summary = json.loads((output / name / "summary.json").read_text())
    assert not any(key.startswith("rays") for key in summary)
    assert summary["dataset"]["allmatch_version"] == inputs.VERSION
    assert summary["dataset"]["model_inputs"] == allmatch.MODEL_INPUTS
    result = summary["result"]
    assert result.keys() == {"match_001", "match_006"}  # and no mean of both
    for part, views, sides in (("match_001", 1, 2), ("match_006", 4, 0)):
        names = result[part]["names"]
        assert (names["views"], names["sides"]) == (views, sides)
        rows = json.loads((output / name / part / "seed0.json").read_text())
        orders = [row["order"] for row in rows["examples"]]
        moved = sum((o[:2] != [0, 1]) + (o[2:] != [2, 3]) for o in orders)
        assert names["sides_reordered"] == moved

    (output / name).rename(tmp_path / "scored")
    for arguments, message in (
        (["train", "configured", "allmatch-v1", name], "Runs on all matches"),
        (["evaluate", "configured", "match001-v1", name, RUN], "Runs on all matches"),
        (["evaluate", "configured", "allmatch-v1", name, RUN, "--meiji-val"], "val"),
        (["evaluate", "configured", "allmatch-v1", "e033-b", RUN], "for the run on"),
        (["evaluate", "configured", "allmatch-v1", "e005-vjepa-fm", RUN], "for the"),
    ):
        with pytest.raises(ValueError, match=message):
            flow.main(arguments)
        (output / arguments[3]).rmdir()


def saved_earlier(world: World, name: str, output: Path) -> Path:
    """An evaluation on match_001 alone, with its own names, labels and calibration."""
    first = world.earlier.match001
    (output / "predictions").mkdir(parents=True)
    rng = np.random.default_rng(len(name))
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
    cfg = config(name)
    manifest = file_sha256(world.root / "nfs" / SPEC.version / "manifest.json")
    versions = dict(skeleton_sha256=common.SKELETON_SHA, ball_sha256=BALL_SHA)
    summary = dict(
        experiment=name,
        config=cfg.model_dump(),
        dataset=dict(
            teacher_sha256=common.TEACHER,
            inputs_sha256=INPUT_SHA,
            feature_manifest_sha256=manifest,
            **(versions if cfg.skeleton else {}),
        ),
        generation_weights="ema",
        source_run="old",
        source_sha256="c",
    )
    save_json(summary, output / "summary.json")
    return output


E005, E029 = "e005-vjepa-fm", "e029-vjepa-comb"


def test_the_run_is_scored_alone_and_beside_the_earlier_ones(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From the checkpoint of E034 to the tables of ``allmatch.tables``."""
    with ExitStack() as resources, world.place(resources).worker(CPU) as (data, _):
        cfg = data.bind(config())
        train(cfg, data, LocalArtifactStore(tmp_path / "run"), "x", CPU)
    configs = {NAME: config(), E005: config(E005)}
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

        def __call__(self, raw: Scene, camera: Any, pose: Any, detector: Any) -> Any:
            events.append((camera, pose, detector.tolist()))
            refined = raw._replace(ball=raw.ball + torch.tensor([0.0, 0, 1]))
            return refined, body(refined)

    class First:
        digest = "sha"

        def __init__(self, *_: object, version: str | None = None) -> None:
            self.version = version

        def read(self, row: Row, table: Any) -> Any:
            assert table["t"].tolist() == world.earlier.match001.read(row)["t"].tolist()
            if self.version is None:
                return f"first {row['file']}"
            assert self.version == "m001-ball-a1024dp-v1"
            return torch.ones(2)

    read = labels.AllMatchTeacher.read

    def reading_labels(self: Any, row: Row, table: Any) -> Any:
        events.append(row["file"])
        return read(self, row, table)

    monkeypatch.setattr(labels.AllMatchTeacher, "read", reading_labels)
    monkeypatch.setattr(tables, "Body", Mock(load=lambda *_: (body, "sha")))
    monkeypatch.setattr(tables, "AllMatchInputs", lambda _: world.source)
    monkeypatch.setattr(tables, "VideoInputs", lambda _: world.earlier.match001)
    monkeypatch.setattr(tables, "SkeletonStore", First)
    monkeypatch.setattr(tables, "BallStore", First)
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
        command += ["--contacts", str(tmp_path / "contacts.json")]
        command += [*reference, "--output", str(tmp_path / name)]
        monkeypatch.setattr("sys.argv", command)
        tables.main()
        result: dict[str, Any] = json.loads(
            (tmp_path / name / "tables.json").read_text()
        )
        return result

    # The run alone needs no post2, no skeleton and no ball detection.
    with monkeypatch.context() as patch:
        patch.setattr(tables, "Post2", lambda *_: pytest.fail("post2"))
        alone = score("alone")
    assert len(events) == 5 and alone["post2_sha256"] is None
    assert {k: v["views"] for k, v in alone["sets"].items()} == {
        "match_001": 1,
        "match_006": 4,
        tables.FIRST: 3,
        tables.ADDED: 1,
    }
    assert alone["runs"].keys() == {NAME} and "reference" not in alone["notes"]
    assert alone["runs"][NAME]["examples_seen"] == 25 / 640

    def errors(path: Path, name: str, raised: float = 0) -> Any:
        """At the times that the teacher found directly, and nan elsewhere."""
        truth = world.adopted[f"{name}.npz"]
        with np.load(path) as arrays:
            gap = arrays["ball_3d"] + [0, 0, raised] - truth["ball_3d"]
        return np.where(truth["eval_ball"], np.sqrt((gap**2).sum(-1)), np.nan)

    def of_run(name: str) -> Any:
        part = "match_001" if name.startswith("match_001") else "match_006"
        return errors(output / part / f"predictions/{name}.npz", name)

    first = [f"video_002-clip_000-cam{v}" for v in range(3)]
    added = "match_006-clip_024-cam0"
    found = alone["sets"]["match_006"]["scores"][NAME]["ball_m"]
    by_clip = [
        np.mean([np.nanmean(of_run(name)) for name in names])
        for names in (first, [added])
    ]
    assert found["mean"] == pytest.approx(np.mean(by_clip), rel=1e-5)
    # With two clips, a quarter of the draws holds only one of them.
    assert found["ci95"] == pytest.approx(sorted(by_clip), rel=1e-5)
    assert found["rallies"] == 2
    strata = alone["sets"][tables.ADDED]["strata"][NAME]
    assert strata["ball_m/shot"]["mean"] is not None
    assert strata["ball_m/bounce"] == dict(rallies=0, mean=None, ci95=None)
    assert not any("seen" in key for key in strata)
    assert alone["sets"]["match_006"]["names"][NAME]["sides"] == 0
    assert alone["sets"]["match_001"]["names"][NAME]["sides"] == 2
    # The three worst of the four views, with the times where they are worst.
    listed = alone["sets"]["match_006"]["failures"]["ball_m"]
    own = {name: of_run(name) for name in [*first, added]}
    worst = sorted(own, key=lambda name: -np.nanmean(own[name]))
    assert [f"{v['clip']}-{v['camera']}" for v in listed] == worst[:3]
    for view in listed:
        name = f"{view['clip']}-{view['camera']}"
        assert view["error"] == pytest.approx(np.nanmean(own[name]), rel=1e-5)
        (time_,) = view["times"]  # the whole view is shorter than half a second
        assert time_["time"] == np.nanargmax(own[name])
        assert time_["frame"] == 2 * time_["time"]
        assert time_["error"] == pytest.approx(np.nanmax(own[name]), rel=1e-5)

    # The same numbers for the run, and the earlier ones on match_001 at the same times.
    events.clear()
    monkeypatch.setattr(tables, "Post2", Shift)
    earlier = {n: saved_earlier(world, n, tmp_path / n) for n in (E005, E029)}
    options = ["--reference", *map(str, earlier.values())]
    for name in ("data", "skeletons", "balls"):
        options += [f"--{name}", name]
    with pytest.raises(SystemExit):
        score("incomplete", *options)
    both = score("both", *options, "--weights", "w")
    # Only E029 is corrected: with its own camera, and before the labels are read.
    assert len(events) == 5 + 1
    camera, pose, detector = events[0]
    assert pose == "first clip_009-cam0.npz" and detector == [1.0, 1.0]
    row = next(r for r in world.earlier.match001.rows if r["split"] == "val")
    before = world.earlier.match001.read(row)["t"]
    assert camera.translation.tolist() == before.tolist()
    assert "reference" in both["notes"]
    corrected = f"{E029} after post2"
    for name, part in both["sets"].items():
        assert part["scores"][NAME] == alone["sets"][name]["scores"][NAME]
        assert part.get("failures") == alone["sets"][name].get("failures")
        others = {E005, E029, corrected} if name == "match_001" else set()
        assert part["scores"].keys() == {NAME} | others
    part = both["sets"]["match_001"]
    for name, item, raised in ((E005, E005, 0), (E029, E029, 0), (E029, corrected, 1)):
        path = earlier[name] / "predictions/clip_009-cam0.npz"
        old = np.nanmean(errors(path, VAL, raised))
        cell = part["scores"][item]["ball_m"]
        assert cell["mean"] == pytest.approx(old, rel=1e-5) and cell["ci95"] is None
        gain = part["differences"]["scores"][f"{NAME} minus {item}"]["ball_m"]["mean"]
        assert gain == pytest.approx(np.nanmean(of_run(VAL)) - old, abs=1e-4)

    # Other features, seeds, labels or inputs are refused.
    for name, field, key, value, message in (
        (E029, "dataset", "feature_manifest_sha256", "0" * 64, "other video features"),
        (E005, "dataset", "feature_manifest_sha256", "0" * 64, "other video features"),
        (E005, "dataset", "teacher_sha256", "0" * 64, "other seed, teacher"),
        (E005, "dataset", "skeleton_sha256", common.SKELETON_SHA, "other seed"),
        (E005, "config", "ball_2d", True, "other seed, teacher, inputs"),
        (E005, "config", "seed", 43, "other seed"),
    ):
        path = earlier[name] / "summary.json"
        good = path.read_text()
        doc = json.loads(good)
        doc[field][key] = value
        save_json(doc, path)
        with pytest.raises(ValueError, match=message):
            score("refused", *options, "--weights", "w")
        path.write_text(good)


def test_the_camera_and_the_labels_reach_no_prediction(
    world: World, tmp_path: Path
) -> None:
    """They are in the example for the loss and the scores. The model gets neither."""
    with ExitStack() as resources, world.place(resources).worker(CPU) as (data, _):
        cfg = data.bind(config())
        train(cfg, data, LocalArtifactStore(tmp_path / "run"), "x", CPU)
        model, stats, _ = restore(tmp_path / "run" / LAST, cfg, data, "x", CPU)
        (example,) = data.val
        turned = replace(
            example,
            table=example.table | dict(K=2 * example.table["K"], t=np.ones(3) * 30),
            teacher=example.teacher
            | {k: example.teacher[k] + 2 for k in ("ball_3d", "player_position")},
        )
        directory = tmp_path / "scenes"
        scenes = []
        for number, e in enumerate((example, turned)):
            output = directory / str(number)
            evaluate(model, stats, [e], mini_body(tmp_path), output, development=True)
            with np.load(output / f"predictions/{e.name}.npz") as arrays:
                scenes.append(dict(arrays))
    assert scenes[0].keys() == scenes[1].keys()
    for key, value in scenes[0].items():
        assert np.array_equal(value, scenes[1][key]), key
    one, other = (
        json.loads((directory / f"{i}/seed0.json").read_text())["overall"]["mean"]
        for i in range(2)
    )
    assert one["ball_px"] != other["ball_px"]  # the scores do read the camera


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
    patch.setenv("TENNIS_MEIJI_IA_DRIVE_OUTPUTS", REMOTE)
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
    monkeypatch.setattr(ending, "LOOK_EVERY", 10)
    with ExitStack() as resources:
        output = job_host(world, tmp_path, monkeypatch, resources)
        group.main()
        # The checkpoints of the restart were beside the results, and are gone.
        assert not list(tmp_path.glob("check-*"))
        assert not list((tmp_path / "scratch").iterdir())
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
    # Longest of all (on the GPU, also in doubles), in RAM, on disk, and in singles.
    kinds = [f"match_002-clip_00{i}-cam0" for i in (0, 4, 2)]
    kinds.append("video_000-clip_001-cam0")
    tried = [row["name"] for row in timing["longest"]]
    assert tried == 2 * kinds  # the second time with the state of the optimizer
    # Then the first updates of the run, up to the limit of the check.
    log = (output / job.ROWS).read_text().splitlines()
    rows = [json.loads(line) for line in log]
    assert timing["updates"] == len(rows) == 30
    _, trained = saved(output / NAME)
    timed = [r["name"] for r in rows[len(tried) :]]
    assert timed == [r["name"] for r in trained][: len(timed)]
    assert timing["timed_updates"] == len(timed)
    assert timing["mean_frames"] == sum(frames.values()) / 11
    # 22 patches of the 11 views stay on disk.
    assert timing["disk_bytes_per_update"] == 22 * PATCH / 11
    share = timing["disk"]["bytes"] / len(timed) / (2 * PATCH)
    assert timing["update_seconds_by_reads"] * share == pytest.approx(
        timing["timed_seconds"] / len(timed)
    )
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
    assert check["limit_hours"] == job.LIMIT_HOURS
    assert check["reads"]["read_bytes"] > timing["disk"]["bytes"] > 0
    # The run says how it keeps up with the end of its job. 25 is its last update.
    looks = {r["step"]: r["outlook"]["fits"] for r in trained if "outlook" in r}
    assert looks == {10: True, 20: True}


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


class Gone(BaseException):
    """In place of the end of this process."""


HARMS = ["weights", "restart", "time", "late", "stuck", "left behind"]


@pytest.mark.parametrize("harm", HARMS)
def test_a_failed_check_starts_no_run(
    harm: str, world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    changes = dict(learning_rate=1e30) if harm == "weights" else {}
    published: list[str] = []

    def send(command: list[str], **_: object) -> None:
        published.append(command[-1].removeprefix(f"{REMOTE}/"))

    with ExitStack() as resources:
        output = job_host(world, tmp_path, monkeypatch, resources, **changes)
        monkeypatch.setattr(group.subprocess, "run", send)
        monkeypatch.setattr(flow, "main", lambda *_: pytest.fail("the run started"))
        if harm == "restart":
            broken = dict(failed=True, failures=["C: update 6 differs"])
            monkeypatch.setattr(job, "check_recovery", lambda *_: broken)
        if harm in ("time", "late"):
            # The restart is not tried any more: the answer is there.
            monkeypatch.setattr(job, "check_recovery", lambda *_: pytest.fail("read"))
        if harm == "time":
            monkeypatch.setattr(job, "LIMIT_HOURS", 1e-9)
        if harm == "late":
            # The grids took so long that half an hour and 36 s are left.
            hours = 48 - 0.51
            monkeypatch.setattr(
                job.time, "time", lambda at=time.time: at() + 3600 * hours
            )
            monkeypatch.setattr(job, "MARGIN", 1e6)
        if harm in ("stuck", "left behind"):
            late = Mock(side_effect=TimeoutError("no end within 3600 s, killed"))
            monkeypatch.setattr(job, "spawn_and_join", late)
        if harm == "left behind":
            # SIGKILL did not end the check. The real thing is in ``test_ending``.
            monkeypatch.setattr(ending.mp, "active_children", lambda: ["the check"])
            leave = Mock(side_effect=Gone)
            monkeypatch.setattr(ending.os, "_exit", leave)
            with pytest.raises(Gone):
                group.main()
            leave.assert_called_once_with(1)
        else:
            with pytest.raises(SystemExit, match=f"{NAME} did not start") as stop:
                group.main()
            assert stop.value.code not in (0, None)
            reasons = str(stop.value)
    message = {
        "weights": "FloatingPointError: Non-finite flow loss",
        "restart": "restart: C: update 6 differs",
        "time": "the limit is 1e-09 h",
        "late": "the limit is 0.0",
        "stuck": "time of the check: no end within 3600 s",
        "left behind": "time of the check: no end within 3600 s",
    }[harm]
    check = json.loads((output / job.REPORT).read_text())
    assert not check["passed"] and message in "; ".join(check["reasons"])
    assert harm == "left behind" or message in reasons
    assert json.loads((output / "summary.json").read_text())["failed"]
    timed = harm in ("restart", "time", "late")
    assert ("timing" in check) == timed
    if harm in ("time", "late"):
        assert f"At most {check['timing']['updates_within_limit']} updates fit" in (
            reasons
        )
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
    waits = Mock(side_effect=ending.Progress.without_reads, autospec=True)
    monkeypatch.setattr(ending.Progress, "without_reads", lambda *args: waits(*args))
    output = start(RUN)
    # The settings, twice what fails, and all three files at the end.
    assert waits.call_count == 1 + 2 * len(saving.PAUSES + (None,)) + 3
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
    fetched = Mock(side_effect=flow.fetch_from)
    monkeypatch.setattr(flow, "fetch_from", fetched)
    resumed = start("20261228T000000Z-0003", RUN)
    assert isinstance(fetched.call_args.args[-1], ending.Progress)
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
    root = world.root / "v1/teacher"
    file, manifest = root / row["file"], root / "manifest.json"
    good, doc = file.read_bytes(), manifest.read_text()
    file.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256"):
        AllMatch(world.root / "v1", world.source).view(row)
    file.write_bytes(good)
    for old, new in (
        (world.source.manifest_sha, "f" * 64),
        (labels.ADOPTED_SHA, "f" * 64),
        (labels.VERSION, "allmatch-teacher-v1"),  # in the slots of the skeletons
        (labels.RULE, "another rule"),
    ):
        manifest.write_text(doc.replace(old, new))
        with pytest.raises(ValueError, match="not the labels of these inputs"):
            AllMatch(world.root / "v1", world.source)
    manifest.write_text(doc)
    AllMatch(world.root / "v1", world.source).view(row)


def test_a_version_in_other_slots_than_the_rule_gives_is_not_written(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One view of the adopted version is enough to stop, and nothing is left behind."""
    file = "match_002-clip_001-cam0.npz"
    truth = world.adopted[file]
    order = [1, 0, 2, 3]
    swapped = truth | dict(player_position=truth["player_position"][:, order])
    np.savez(world.root / "adopted" / file, **swapped)
    manifest = world.root / "adopted/manifest.json"
    doc = json.loads(manifest.read_text())
    record = next(r for r in doc["examples"] if r["file"] == file)
    record["sha256"] = file_sha256(world.root / "adopted" / file)
    save_json(doc, manifest)
    adopted = labels.Adopted(world.root / "adopted", file_sha256(manifest))
    with pytest.raises(ValueError, match=f"{file}: the rule gives .*1, 0, 2, 3"):
        labels.build(world.source, world.source.rows, adopted, tmp_path / "again")
    assert not (tmp_path / "again").exists()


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
            for name, message in (("e033-b", "Skeleton"), (E005, "All-match")):
                with pytest.raises(ValueError, match=f"{message} configuration"):
                    data.bind(config(name))
            # The run has no use for detections, so it refuses a dataset with them.
            for key, message in (("skeleton", "Skeleton"), ("ball", "Ball")):
                more = data.identity | {f"{key}_sha256": "a" * 64}
                with pytest.raises(ValueError, match=f"{message} configuration"):
                    replace(data, identity=more).bind(config())
            old = replace(data, identity=dict(data.identity))
            del old.identity["allmatch_version"]
            with pytest.raises(ValueError, match="All-match configuration"):
                old.bind(config())
