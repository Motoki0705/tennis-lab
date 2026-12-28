"""All matches from their versions to the updates and the scores, on small files.

The writers and readers are the real ones. Only the pinned SHA-256 values, the detectors
and the directories of the server are replaced.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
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
    compare,
    contacts,
    inputs,
    placement,
    skeletons,
)
from src.tasks.mono_scene_fm.allmatch import data as allmatch
from src.tasks.mono_scene_fm.allmatch import teacher as labels
from src.tasks.mono_scene_fm.allmatch.data import (
    AllMatch,
    AllMatchFeatures,
    load_scored,
)
from src.tasks.mono_scene_fm.allmatch.earlier import Earlier
from src.tasks.mono_scene_fm.allmatch.inputs import AllMatchInputs
from src.tasks.mono_scene_fm.ball.store import MANIFEST_SHA as BALL_SHA
from src.tasks.mono_scene_fm.configuration.experiments import experiments
from src.tasks.mono_scene_fm.configuration.flow import FeatureSpec, FlowConfig
from src.tasks.mono_scene_fm.features.inputs import INPUT_SHA, Row, VideoInputs
from src.tasks.mono_scene_fm.features.store import (
    bind_version,
    check_example,
    finish,
    metadata,
    save_example,
)
from src.tasks.mono_scene_fm.generate_dataset.inputs import timetable
from src.tasks.mono_scene_fm.inference.euler import generate
from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.multiview.inputs import MeijiInputs
from src.tasks.mono_scene_fm.multiview.rectify import level
from src.tasks.mono_scene_fm.scripts import flow
from src.tasks.mono_scene_fm.training import disk, pinned, recovery
from src.tasks.mono_scene_fm.training import placement as training_placement
from src.tasks.mono_scene_fm.training.data import (
    COMMON_NEW,
    Dataset,
    Example,
    VerifiedDataset,
    VerifiedExample,
    statistics,
)
from src.tasks.mono_scene_fm.training.placement import PreparedData, spawn_and_join
from src.tasks.mono_scene_fm.training.recovery import check_recovery
from src.tasks.mono_scene_fm.training.runner import LAST, order_at, restore, train
from src.tasks.mono_scene_fm.training.timing import time_updates
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.artifact_store import LocalArtifactStore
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
# Patches in RAM for one and for two processes, with three buffers of 7 patches each.
ROOM = {1: 40 * PATCH, 2: 50 * PATCH}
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

    def place(
        self, resources: ExitStack, parallel: int = 1, room: int | None = None
    ) -> PreparedData:
        """``room`` bytes of RAM beside the budget of the processes. None: enough."""
        return placement.place(
            self.data,
            self.features(),
            self.root / "copies",
            CPU,
            parallel,
            resources,
            start=time.monotonic(),
            limit=pinned.private_bytes(parallel) + (room or 2 * sum(self.files())),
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


def config(name: str = "e034-allmatch-c", **changes: object) -> FlowConfig:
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


def test_what_stays_on_disk_changes_nothing_in_one_or_two_runs(
    world: World, tmp_path: Path
) -> None:
    asset = tmp_path / "ckpt/body_models/smplx/SMPLX_NEUTRAL.npz"
    (tmp_path / "sha.txt").write_text(file_sha256(asset))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    runs = {42: config(), 43: config("e034-allmatch-b-43")}
    nfs = world.root / "nfs/allmatch-match_002-vjepa21-g-v1"
    total = sum(world.files())
    assert total == 51 * PATCH
    try:
        with ExitStack() as resources:
            whole = world.place(resources)
            summary = whole.summary()
            assert summary["shared_train_bytes"] == total
            assert summary["disk"]["examples"] == 0 and not whole.staging_elements
            for seed, cfg in runs.items():
                run_in_process(whole, cfg, tmp_path / f"ram-{seed}")
        assert not list((world.root / "copies").iterdir())
        for parallel in (1, 2):
            with ExitStack() as resources:
                tiered = world.place(resources, parallel, ROOM[parallel])
                summary = tiered.summary()
                kept = summary["disk"]["by_version"]
                # Those on the local disk stay there (24 patches). Then the others in
                # order: 7, 4, 5 and 3 patches, until RAM holds the rest and the buffers.
                assert kept == {
                    SPEC.version: 2,
                    allmatch.MEIJI3_FEATURES: 3,
                    "allmatch-match_002-vjepa21-g-v1": 2 * parallel,
                }
                assert summary["disk"]["bytes"] + summary["shared_train_bytes"] == total
                assert summary["memory_plan"]["staging_bytes"] == (
                    parallel * 3 * 2 * tiered.staging_elements
                )
                # The second placement uses the copies of the first one again.
                copied = {1: (0, 1), 2: (2, 3)}[parallel]
                assert summary["disk"]["copied_bytes"] == sum(
                    (nfs / f"match_002-clip_00{i}-cam0/features.safetensors")
                    .stat()
                    .st_size
                    for i in copied
                )
                chosen = list(runs.items())[:parallel]
                outputs = [tmp_path / f"disk-{parallel}-{seed}" for seed, _ in chosen]
                if parallel == 1:
                    run_in_process(tiered, chosen[0][1], outputs[0])
                else:
                    with ThreadPoolExecutor(2) as pool:
                        jobs = [
                            pool.submit(
                                spawn_and_join, run_in_process, tiered, cfg, output
                            )
                            for (_, cfg), output in zip(chosen, outputs, strict=True)
                        ]
                        assert [job.result() for job in jobs] == [0, 0]
                for (seed, _), output in zip(chosen, outputs, strict=True):
                    same_run(tmp_path / f"ram-{seed}", output)
                    report = json.loads((output / "report.json").read_text())
                    found = report["report"]["disk"]
                    _, rows = saved(output)
                    from_disk = [r for r in rows if "disk_bytes" in r]
                    assert found["updates"] == len(from_disk) > 5
                    assert found["bytes"] == sum(r["disk_bytes"] for r in from_disk)
                    assert len(rows) - len(from_disk) > 2  # and some from RAM
                    names = sorted({r["name"] for r in rows})
                    assert len(names) == 11 and not any("006" in n for n in names)
        # The order is that of the seed over all 11 views, as in every other run.
        train_names = [
            Path(r["file"]).stem for r in world.source.rows if r["split"] == "train"
        ]
        _, rows = saved(tmp_path / "disk-1-42")
        assert [r["name"] for r in rows] == [
            train_names[order_at(i, 11, 42)] for i in range(25)
        ]
    finally:
        torch.set_num_threads(threads)


def test_labels_slots_and_splits_reach_the_model(world: World) -> None:
    with ExitStack() as resources:
        prepared = world.place(resources, room=ROOM[1])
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
    names = ["e034-allmatch-b", "e034-allmatch-b-43"]
    small = {name: config(name) for name in names}
    monkeypatch.setattr(training_placement, "experiments", lambda: small)
    monkeypatch.setattr(placement, "earlier_versions", lambda _: world.earlier)
    monkeypatch.setattr(
        placement, "AllMatch", lambda _: AllMatch(world.root / "v1", world.source)
    )
    monkeypatch.setattr(placement, "place", lambda *_, **__: pytest.fail("read"))
    with ExitStack() as stack, pytest.raises((ValueError, OSError), match=message):
        training_placement.prepare_group(
            names, "allmatch-v1", "pinned", timing=False, parallel=2, resources=stack
        )


def test_a_copy_that_changes_during_training_ends_the_run(
    world: World, tmp_path: Path
) -> None:
    """The source on NFS is still right, and is not used in its place."""
    with ExitStack() as resources:
        prepared = world.place(resources, room=ROOM[1])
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
        world.place(resources, room=ROOM[1])


def test_the_restart_check_and_the_timing_read_from_disk_too(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key, value in dict(UPDATES=10, SAVED=5, WARMUP=2).items():
        monkeypatch.setattr(recovery, key, value)
    work = tmp_path / "work"
    work.mkdir()
    with ExitStack() as resources:
        prepared = world.place(resources, room=ROOM[1])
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
    name = "e034-allmatch-c"
    with ExitStack() as resources:
        prepared = world.place(resources, room=ROOM[1])
        with prepared.worker(CPU) as (data, _):
            cfg = data.bind(config(name))
            train(cfg, data, LocalArtifactStore(tmp_path / "run"), "x", CPU)
    configs = {n: config(n) for n in (name, "e033-apair", "e029-vjepa-comb")}
    checkpoints = dict.fromkeys(configs, tmp_path / "run" / LAST)
    evaluation_host(world, tmp_path, monkeypatch, configs, checkpoints)
    flow.main(["evaluate", "configured", "allmatch-v1", name, RUN])
    output = tmp_path / "output"
    summary = json.loads((output / name / "summary.json").read_text())
    assert summary["rays_match_001"] and summary["rays_match_006"]
    assert summary["scored_on"] == summary["dataset"]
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
        # Its cameras are the old ones, or its labels are the reviewed ones.
        (["evaluate", "configured", "allmatch-v1", "e033-apair", RUN], "only E033"),
        (["evaluate", "configured", "allmatch-v1", "e029-vjepa-comb", RUN], "only E0"),
    ):
        with pytest.raises(ValueError, match=message):
            flow.main(arguments)
        (output / arguments[3]).rmdir()


def trained_on_match001(world: World, name: str, output: Path) -> Dataset:
    """A run of E033: two views of match_001, and statistics that nothing else has."""
    features = world.features()
    train_rows, val_rows = (
        [
            r
            for r in world.source.rows
            if r["match"] == "match_001" and r["split"] == split
        ]
        for split in ("train", "val")
    )

    def pairs(rows: list[Row]) -> Any:
        views = [world.data.view(row) for row in rows]
        files = [disk.survey(features.find(v.row, v.table).file).file for v in views]
        return [(v, v.example(f)) for v, f in zip(views, files, strict=True)]

    opened = allmatch.dataset(
        world.data, features, pairs(train_rows), pairs(val_rows)
    ).open()
    moments = statistics(opened.train)
    given = moments._replace(std=Scene(*(3 * x for x in moments.std)))
    identity = dict(
        inputs_sha256=INPUT_SHA,
        skeleton_sha256="5" * 64,
        ball_sha256=BALL_SHA,
        teacher_version=COMMON_NEW,
        teacher_status="confirmed",
        smoke=False,
    )
    data = replace(opened, identity=identity, stats=given)
    train(data.bind(config(name)), data, LocalArtifactStore(output), "old", CPU)
    return data


def as_e033_reads_it(world: World, data: Dataset) -> VerifiedDataset:
    """The validation view in the older input version, with the new calibration."""
    val = [
        VerifiedExample(
            dict(e.row, clip=e.row["clip"].removeprefix("match_001-")), e.table, {}, ()
        )
        for e in data.val
    ]
    return VerifiedDataset([], val, data.identity, data.specs, stats=data.stats)


def test_a_model_of_one_match_is_compared_on_the_same_views(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From the checkpoints of E033 and E034 to the tables of ``allmatch.compare``."""
    one, more = "e033-b", "e034-allmatch-b"
    old = trained_on_match001(world, one, tmp_path / one)
    with ExitStack() as resources, world.place(resources).worker(CPU) as (data, _):
        cfg = data.bind(config(more))
        train(cfg, data, LocalArtifactStore(tmp_path / more), "x", CPU)
    configs = {name: config(name) for name in (one, more)}
    checkpoints = {name: tmp_path / name / LAST for name in configs}
    evaluation_host(world, tmp_path, monkeypatch, configs, checkpoints)
    verify = Mock(return_value=as_e033_reads_it(world, old))
    monkeypatch.setattr(allmatch, "VideoInputs", lambda path: path.name)
    monkeypatch.setattr(allmatch, "verify_dataset", verify)
    for name in configs:
        flow.main(["evaluate", "configured", "allmatch-v1", name, RUN])
    assert verify.call_count == 1 and verify.call_args.kwargs["grids"] is False
    source, _, teacher = verify.call_args.args
    assert source == "4891-match001-v1"
    assert teacher.parts[-2:] == (COMMON_NEW, "teacher")
    output = tmp_path / "output"
    summaries = {
        name: json.loads((output / name / "summary.json").read_text())
        for name in configs
    }
    assert summaries[one]["dataset"]["teacher_version"] == COMMON_NEW
    assert summaries[one]["scored_on"] == summaries[more]["scored_on"]
    assert summaries[one]["scored_on"]["allmatch_version"] == inputs.VERSION

    # Its own statistics and weights, on the inputs of all matches.
    model, stats, _ = restore(checkpoints[one], old.bind(configs[one]), old, "any", CPU)
    examples = {
        e.name: (part, e)
        for part in ("match_001", "match_006")
        for e in load_scored(world.data, world.features(), part).open().val
    }
    assert len(examples) == 5
    for name, (part, e) in examples.items():
        expected = generate(
            model,
            stats,
            e.features,
            e.frames,
            pose=e.pose,
            ball_2d=e.ball_2d,
            player_slots=e.player_slots,
        )
        with np.load(output / one / part / f"predictions/{name}.npz") as saved:
            for key, value in expected.arrays().items():
                assert np.array_equal(saved[key], value)

    # The comparison. Post2 is replaced by a shift of the ball by one metre.
    events: list[Any] = []
    body = mini_body(tmp_path)

    class Shift:
        body_sha256 = "sha"

        def __init__(self, *_: object) -> None:
            self.body = body

        def __call__(self, raw: Scene, camera: Any, pose: Any, *rest: Any) -> Any:
            events.append((raw, *rest))
            refined = raw._replace(ball=raw.ball + torch.tensor([0.0, 0, 1]))
            return refined, body(refined)

    read = labels.AllMatchTeacher.read

    def reading_labels(self: Any, row: Row, *rest: Any) -> Any:
        events.append(row["file"])
        return read(self, row, *rest)

    monkeypatch.setattr(labels.AllMatchTeacher, "read", reading_labels)
    monkeypatch.setattr(compare, "Post2", Shift)
    monkeypatch.setattr(compare, "AllMatchInputs", lambda _: world.source)
    monkeypatch.setattr(compare, "experiments", lambda: configs)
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
    command = ["compare", "--root", str(world.root / "v1"), "--runs"]
    command += [str(output / name) for name in configs]
    command += ["--contacts", str(tmp_path / "contacts.json"), "--weights", "w"]
    monkeypatch.setattr("sys.argv", [*command, "--output", str(tmp_path / "table")])
    compare.main()

    # Both predictions of a view are fixed before its labels are read.
    assert len(events) == 5 * 3
    for i in range(0, 15, 3):
        file = events[i + 2]
        row = next(r for r in world.source.rows if r["file"] == file)
        points, _ = path_points(row, None)
        for _, detector, slots in events[i : i + 2]:
            assert np.array_equal(detector, points)  # a1024, not the input
            if row["match"] == "match_001":
                assert slots is None  # the path of E033
            else:
                assert slots == (False, True, True, False)
    result = json.loads((tmp_path / "table/compare.json").read_text())
    assert {k: v["views"] for k, v in result["sets"].items()} == {
        "match_001": 1,
        "match_006": 4,
        compare.FIRST: 3,
        compare.ADDED: 1,
    }
    truth = {f: world.adopted[f"{f}.npz"] for f in examples}

    def ball_error(name: str, raised: float) -> float:
        part, e = examples[name]
        with np.load(output / one / part / f"predictions/{name}.npz") as saved:
            ball = saved["ball_3d"] + [0, 0, raised]
        keep = truth[name]["eval_ball"]
        gap = ball[keep] - truth[name]["ball_3d"][keep]
        return float(np.sqrt((gap**2).sum(-1)).mean())

    for stage, raised in (("raw", 0), ("post2", 1)):
        found = result["sets"]["match_006"]["scores"][stage][one]["42"]["ball_m"]
        first = [ball_error(f"video_002-clip_000-cam{v}", raised) for v in range(3)]
        added = ball_error("match_006-clip_024-cam0", raised)
        assert found == pytest.approx((np.mean(first) + added) / 2, rel=1e-5)
        strata = result["sets"][compare.ADDED]["strata"][stage][one]["42"]
        assert strata["ball_m/shot"] is not None and strata["ball_m/bounce"] is None
    missing = result["sets"]["match_006"]["contrasts"]["post2"]["metrics"]
    assert missing[f"{more} minus {one}"]["missing"] == [
        f"{more} seed 43",
        f"{one} seed 43",
    ]
    assert result["runs"][one]["examples_seen"] == 25 / 176
    assert (tmp_path / "table/post2" / one / "match_006-clip_024-cam0.npz").exists()

    # Other cameras than those of the training are refused.
    moved = as_e033_reads_it(world, old)
    moved.val[0].table["t"] = moved.val[0].table["t"] + 0.01
    monkeypatch.setattr(allmatch, "verify_dataset", Mock(return_value=moved))
    shutil.rmtree(output / one)
    with pytest.raises(ValueError, match="other times or cameras"):
        flow.main(["evaluate", "configured", "allmatch-v1", one, RUN])


class Stopped(Exception):
    pass


def test_a_stopped_run_goes_on_from_its_last_checkpoint(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``train-group NAME@RUN``, against a run that was never stopped."""
    name = "e034-allmatch-c"
    evaluation_host(world, tmp_path, monkeypatch, {name: config(name)}, {})

    class Store(LocalArtifactStore):
        """The host is lost right after the second checkpoint, at update 20 of 25."""

        def publish_file(self, path: Path) -> Any:
            result = super().publish_file(path)
            if path.name == "checkpoint.json" and path.parent.parent.name == "lost":
                doc = json.loads(path.read_text())
                if doc["file"] == recovery.RECOVERY[0].name:
                    raise Stopped
            return result

    monkeypatch.setattr(flow, "store", lambda directory, _: Store(directory))
    monkeypatch.setenv("TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT", "drive")

    def start(attempt: str, *run: str) -> None:
        (tmp_path / attempt).mkdir()
        monkeypatch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(tmp_path / attempt))
        with ExitStack() as resources:
            prepared = world.place(resources, room=ROOM[1])
            flow.main(["train", "configured", "allmatch-v1", name, *run], prepared)

    start("whole")
    with pytest.raises(Stopped):
        start("lost")
    left = tmp_path / "lost" / name
    doc = json.loads((left / "checkpoint.json").read_text())
    checkpoint = left / LAST.parent / doc["file"]
    # The two latest ones are kept, and the last one exists only at the end.
    assert len(list(checkpoint.parent.glob("*.ckpt"))) == 2
    monkeypatch.setattr(flow, "fetch", lambda *_: checkpoint)
    start("resumed", RUN)
    (state, rows), (other, others) = (
        saved(tmp_path / attempt / name) for attempt in ("whole", "resumed")
    )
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
