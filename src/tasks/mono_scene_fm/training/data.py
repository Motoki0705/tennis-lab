"""Bind the pinned input, feature and teacher rows before any updates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
)
from src.utils.geometry.triangulation import PinholeCamera

from ..features.inputs import INPUT_SHA, MODEL, REVISION, Row, VideoInputs
from ..features.runtime import MODEL_SHA
from ..features.store import check_example, example_key, metadata
from ..generate_dataset.inputs import CAMERAS, Arrays
from ..models.state import Scene, Statistics


@dataclass(frozen=True)
class Example:
    row: Row
    table: Arrays
    teacher: Arrays
    features: Tensor  # immutable CPU mapping

    @property
    def name(self) -> str:
        return str(example_key(self.row))

    @property
    def frames(self) -> int:
        return len(self.table["frame"])

    def camera(self) -> PinholeCamera:
        return PinholeCamera(
            self.row["camera"], self.table["K"], self.table["R"], self.table["t"]
        )

    def target(self) -> Scene:
        t = self.teacher
        return Scene(
            torch.from_numpy(t["ball_3d"]),
            torch.from_numpy(
                np.concatenate(
                    (
                        t["player_position"],
                        t["root_6d"],
                        t["body_6d"].reshape(self.frames, 4, 126),
                    ),
                    -1,
                )
            ),
            torch.from_numpy(np.column_stack((t["smpl_betas"], t["scale"]))),
        )

    def weights(self) -> Scene:
        p = torch.from_numpy(self.teacher["player_weight"])
        return Scene(torch.from_numpy(self.teacher["ball_weight"]), p, p.amax(0))


def check_teacher(t: Arrays, table: Arrays, row: Row, record: Row) -> None:
    f = row["frames"]
    shapes = dict(
        ball_3d=(f, 3),
        ball_weight=(f,),
        player_position=(f, 4, 3),
        root_6d=(f, 4, 6),
        body_6d=(f, 4, 21, 6),
        player_weight=(f, 4),
        smpl_betas=(4, 10),
        scale=(4,),
    )
    masks = dict(
        player_smpl_valid=(f, 4), body_camera_matches=(4,), player_kp_3d_vis=(f, 4, 17)
    )
    kp = t["player_kp_3d"]
    if (
        not np.array_equal(t["frame"], table["frame"])
        or any(
            t[k].shape != shape
            or t[k].dtype != np.float32
            or not np.isfinite(t[k]).all()
            for k, shape in shapes.items()
        )
        or any(t[k].shape != shape or t[k].dtype != bool for k, shape in masks.items())
        or kp.shape != (f, 4, 17, 3)
        or not np.isfinite(kp[t["player_kp_3d_vis"]]).all()
        or not np.isin(t["ball_weight"], [0, 1]).all()
        or not np.array_equal(t["player_weight"], t["player_smpl_valid"])
        or not (t["scale"] > 0).all()
        or t["body_camera"].shape != (4,)
        or not np.isin(t["body_camera"], range(4)).all()
        or not np.array_equal(
            t["body_camera_matches"], t["body_camera"] == CAMERAS.index(row["camera"])
        )
        or record["valid_players"] != t["player_weight"].sum()
        or record["ball_frames"] != t["ball_weight"].sum()
    ):
        raise ValueError(
            f"{example_key(row)}: teacher timing, shape, validity or count mismatch"
        )


@dataclass(frozen=True)
class Dataset:
    train: list[Example]
    val: list[Example]
    identity: Row


def load_dataset(
    source: VideoInputs, features: Path, teacher: Path, *, smoke: bool
) -> Dataset:
    """S2 may have only version.json and two verified examples, before 'all'."""
    teacher = teacher.resolve(strict=True)
    label_path = teacher / "manifest.json"
    labels = json_object(label_path.read_bytes(), "teacher")
    version_path = features / "version.json"
    version = json_object(version_path.read_bytes(), "features")
    identity = version["identity"]
    if (
        version["schema_version"] != 1
        or version["input_manifest_sha256"] != INPUT_SHA
        or identity["version"] != features.name
        or identity["revision"] != REVISION
        or identity["model"] != MODEL
        or identity["model_files_sha256"] != MODEL_SHA
        or identity["frozen"]["trainable"] != 0
        or identity["frozen"]["training_modules"] != 0
        or labels["schema_version"] != 1
        or labels["inputs_sha256"] != INPUT_SHA
        or labels["status"] not in ("draft", "reviewed")
        or not smoke
        and (labels["status"] != "reviewed" or labels["test_only"] is not False)
    ):
        raise ValueError("Incompatible Qwen4 cache, input or unreviewed teacher")
    targets = {example_key(r): r for r in labels["examples"]}
    known = {example_key(r) for r in source.rows}
    if (
        len(targets) != len(labels["examples"])
        or not targets.keys() <= known
        or not smoke
        and targets.keys() != known
    ):
        raise ValueError("Duplicate, missing or unselected teacher examples")
    manifest = features / "manifest.json"
    records = {}
    if not smoke:
        doc = json_object(manifest.read_bytes(), "features manifest")
        if (
            doc["schema_version"] != 1
            or doc["input_manifest_sha256"] != INPUT_SHA
            or doc["identity"] != identity
            or doc["version_sha256"] != file_sha256(version_path)
            or [example_key(r) for r in doc["examples"]]
            != [example_key(r) for r in source.rows]
        ):
            raise ValueError("Feature manifest disagrees with input or version")
        records = {example_key(r): r for r in doc["examples"]}

    splits: dict[str, list[Example]] = {"train": [], "val": []}
    checked = {}
    for row in source.rows:
        key = example_key(row)
        if smoke and key not in {"clip_057-cam0", "clip_035-cam0"}:
            continue
        target = targets[key]
        if any(
            row[k] != target[k] for k in ("file", "frames", "split", "clip", "camera")
        ):
            raise ValueError(f"{key}: teacher row mismatch")
        table = source.read(row)
        ref = FileRef.from_manifest(
            teacher, dict(path=row["file"], sha256=target["sha256"])
        )
        with np.load(ref.verify(), allow_pickle=False) as z:
            t = dict(z)
        check_teacher(t, table, row, target)
        record = check_example(features, metadata(row, table, identity))
        if not smoke and records[key] != record:
            raise ValueError(f"{key}: feature record mismatch")
        checked[key] = record["meta_sha256"]
        tensor = load_file(features / record["file"], device="cpu", backend="mmap")[
            "features"
        ]
        splits[row["split"]].append(Example(row, table, t, tensor))

    if (len(splits["train"]), len(splits["val"])) != ((2, 0) if smoke else (176, 44)):
        raise ValueError("Unexpected split sizes")
    return Dataset(
        **splits,
        identity=dict(
            inputs_sha256=INPUT_SHA,
            teacher=labels["version"],
            teacher_status=labels["status"],
            test_only=labels["test_only"],
            release=labels["release_version"],
            teacher_sha256=file_sha256(label_path),
            features=identity["version"],
            revision=identity["revision"],
            version_sha256=file_sha256(version_path),
            feature_manifest_sha256=None if smoke else file_sha256(manifest),
            feature_metadata_sha256=checked,
            smoke=smoke,
        ),
    )


def statistics(train: list[Example]) -> Statistics:
    """Per coordinate and canonical slot. Static observations count once per clip-view."""
    if not train or any(e.row["split"] != "train" for e in train):
        raise ValueError("Statistics require train examples only")
    targets, weights = [e.target() for e in train], [e.weights() for e in train]
    means, stds = [], []
    for i in range(3):
        join = torch.stack if i == 2 else torch.cat
        x = join([scene[i] for scene in targets]).double()
        w = join([scene[i] for scene in weights]).double().unsqueeze(-1)
        if (w.sum(0) == 0).any():
            raise ValueError("No valid train samples for a slot")
        w = w / w.sum(0)
        mu = (w * x).sum(0)
        std = ((x - mu).square() * w).sum(0).sqrt()
        means.append(mu.float())
        stds.append(std.clamp_min(1e-6).float())
    return Statistics(Scene(*means), Scene(*stds))
