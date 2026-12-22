"""Bind the pinned input, feature and teacher rows before any updates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
)
from src.utils.geometry.triangulation import PinholeCamera

from ..configuration.flow import FeatureSpec
from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..features.store import example_key
from ..generate_dataset.inputs import CAMERAS, Arrays
from ..models.state import Scene, Statistics
from ..models.transformer import FeatureGrid
from .features import Stream


@dataclass(frozen=True)
class Example:
    row: Row
    table: Arrays
    teacher: Arrays
    features: FeatureGrid  # immutable CPU mappings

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
    source: VideoInputs,
    features: Path | tuple[Path, ...],
    teacher: Path,
    *,
    smoke: bool,
    specs: tuple[FeatureSpec, ...] = (),
    probe: bool = False,
) -> Dataset:
    """S2 may have only version.json and two verified examples, before 'all'."""
    if probe and (smoke or [s.kind for s in specs] != ["lm", "vit"]):
        raise ValueError(
            "A probe requires paired LM/vision streams and reviewed labels"
        )
    teacher = teacher.resolve(strict=True)
    label_path = teacher / "manifest.json"
    labels = json_object(label_path.read_bytes(), "teacher")
    roots = (features,) if isinstance(features, Path) else features
    if len(roots) != (len(specs) or 1):
        raise ValueError("Feature directories must match the configured streams")
    if (
        labels["schema_version"] != 1
        or labels["inputs_sha256"] != INPUT_SHA
        or labels["status"] not in ("draft", "reviewed")
        or not smoke
        and (labels["status"] != "reviewed" or labels["test_only"] is not False)
    ):
        raise ValueError("Incompatible input or unreviewed teacher")
    streams = [
        Stream(
            source,
            root,
            specs[i] if specs else None,
            smoke
            or (
                probe
                and specs[i].kind == "vit"
                and not (root / "manifest.json").exists()
            ),
        )
        for i, root in enumerate(roots)
    ]
    targets = {example_key(r): r for r in labels["examples"]}
    known = {example_key(r) for r in source.rows}
    if (
        len(targets) != len(labels["examples"])
        or not targets.keys() <= known
        or not smoke
        and targets.keys() != known
    ):
        raise ValueError("Duplicate, missing or unselected teacher examples")
    splits: dict[str, list[Example]] = {"train": [], "val": []}
    selected = set()
    if probe:
        for split, stride in (("train", 11), ("val", 3)):
            clips = sorted({r["clip"] for r in source.rows if r["split"] == split})
            selected.update(clips[::stride])
    for row in source.rows:
        if probe and row["clip"] not in selected:
            continue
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
        grids = tuple(stream.read(row, table) for stream in streams)
        splits[row["split"]].append(
            Example(row, table, t, grids[0] if len(grids) == 1 else grids)
        )

    expected = (16, 16) if probe else (2, 0) if smoke else (176, 44)
    if (len(splits["train"]), len(splits["val"])) != expected:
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
            **(
                streams[0].provenance()
                if len(streams) == 1
                else {"streams": [s.provenance() for s in streams]}
            ),
            smoke=smoke,
            **({"probe": sorted(selected)} if probe else {}),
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
