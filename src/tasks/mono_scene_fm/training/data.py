"""Bind the pinned input, feature and teacher rows before any updates."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
)
from src.utils.geometry.triangulation import PinholeCamera

from ..ball.store import DP_SHA, BallStore, manifest_sha
from ..compression.packed import Packed
from ..configuration.flow import FeatureSpec, FlowConfig
from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..features.store import example_key
from ..generate_dataset.inputs import CAMERAS, Arrays
from ..models.state import Scene, Statistics
from ..models.transformer import FeatureGrid, PlayerSlots
from ..skeleton.store import MANIFEST_SHA, Skeleton, SkeletonStore
from .disk import DiskGrid, Staging, read
from .features import GridFile, Stream
from .temporal import train_rms

S2_KEYS = {"clip_057-cam0", "clip_035-cam0"}
# Both teachers of match_001 at the times that both support, with the same weights.
COMMON_OLD = "m001-common-old-v1"
COMMON_NEW = "m001-common-new-v1"
CAMERA = ("K", "R", "t")
# The 2D inputs of every run in the comparison. Only the camera and the 3D labels change:
# the skeletons keep the player slots that were assigned with the reviewed calibration.
FIXED_2D = dict(
    skeleton_sha256=MANIFEST_SHA,
    ball_sha256=manifest_sha(None),
    post2_ball_sha256=DP_SHA,
)


@dataclass(frozen=True)
class Example:
    row: Row
    table: Arrays
    teacher: Arrays
    features: (
        FeatureGrid  # read-only host mappings or views into the shared train storage
    )

    pose: Skeleton | None = None
    ball_2d: torch.Tensor | None = (
        None  # F,4: u, v, score, valid, including off-play frames
    )
    player_slots: PlayerSlots | None = None  # None: all four slots hold a player
    # The grid stays on the shared disk, and ``features`` has its shape but no values.
    disk: DiskGrid | None = None
    on_device: bool = False  # ``features`` are where the model is, beside other grids
    # The grid is held as codes. Those in RAM are here, and ``features`` has no values.
    packed: Packed | None = None
    codes: torch.Tensor | None = None

    @property
    def name(self) -> str:
        return str(example_key(self.row))

    @property
    def frames(self) -> int:
        return len(self.table["frame"])

    def loaded(self) -> Example:
        """With its grid, for a use outside the updates. They read ahead instead."""
        if self.disk is None:
            return self
        return replace(self, features=read(self.disk), disk=None)

    def camera(self) -> PinholeCamera:
        return PinholeCamera(
            self.row["camera"], self.table["K"], self.table["R"], self.table["t"]
        )

    def target(self) -> Scene:
        return Scene.from_arrays(self.teacher)

    def weights(self) -> Scene:
        p = torch.from_numpy(self.teacher["player_weight"])
        return Scene(torch.from_numpy(self.teacher["ball_weight"]), p, p.amax(0))

    def pelvis_weight(self) -> torch.Tensor:
        """[F,4] times with a position. Some have no pose, and ``weights`` leaves them
        out: only the losses of the pelvis may use them."""
        return torch.from_numpy(self.teacher["player_pelvis_weight"])


def check_teacher(t: Arrays, table: Arrays, row: Row, record: Row) -> None:
    f = row["frames"]
    shapes = dict(
        ball_3d=(f, 3),
        ball_weight=(f,),
        player_position=(f, 4, 3),
        root_6d=(f, 4, 6),
        body_6d=(f, 4, 21, 6),
        player_weight=(f, 4),
        player_pelvis_weight=(f, 4),
        smpl_betas=(4, 10),
        scale=(4,),
    )
    masks = dict(
        player_smpl_valid=(f, 4),
        player_position_smoothed=(f, 4),
        body_camera_matches=(4,),
        player_kp_3d_vis=(f, 4, 17),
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
        or not np.isin(t["player_pelvis_weight"], [0, 1]).all()
        or not np.array_equal(
            t["player_position_smoothed"],
            t["player_pelvis_weight"] > t["player_weight"],
        )
        or (t["player_pelvis_weight"] < t["player_weight"]).any()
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


def read_teacher(teacher: Path, target: Row, row: Row, table: Arrays) -> Arrays:
    key = example_key(row)
    if any(row[k] != target[k] for k in ("file", "frames", "split", "clip", "camera")):
        raise ValueError(f"{key}: teacher row mismatch")
    ref = FileRef.from_manifest(
        teacher, dict(path=row["file"], sha256=target["sha256"])
    )
    with np.load(ref.verify(), allow_pickle=False) as z:
        t = dict(z)
    # Every position of match_001 is that of a body.
    t["player_pelvis_weight"] = t["player_weight"]
    t["player_position_smoothed"] = np.zeros_like(t["player_smpl_valid"])
    check_teacher(t, table, row, target)
    return t


def camera_sha256(arrays: Arrays) -> str:
    values = [np.ascontiguousarray(arrays[key], "<f8").tobytes() for key in CAMERA]
    return sha256(b"".join(values)).hexdigest()


def save_statistics(stats: Statistics, path: Path) -> Path:
    np.savez(
        path,
        **{
            f"{name}_{field}": value.numpy()
            for name, scene in (("mean", stats.mean), ("std", stats.std))
            for field, value in scene._asdict().items()
        },
    )
    return path


def read_statistics(path: Path) -> Statistics:
    shapes = dict(ball=(3,), players=(4, 135), static=(4, 11))
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    if arrays.keys() != {f"{n}_{f}" for n in ("mean", "std") for f in shapes} or any(
        value.shape != shapes[key.split("_")[1]]
        or value.dtype != np.float32
        or not np.isfinite(value).all()
        or (key.startswith("std") and not (value > 0).all())
        for key, value in arrays.items()
    ):
        raise ValueError(f"{path}: invalid statistics")
    return Statistics(
        *(
            Scene(*(torch.from_numpy(arrays[f"{name}_{f}"]) for f in shapes))
            for name in ("mean", "std")
        )
    )


class CommonTeacher:
    """One bundle of ``generate_dataset.common``: labels, their cameras, statistics."""

    def __init__(self, directory: Path, version: str):
        self.directory = directory.resolve(strict=True)
        self.version = version
        self.sha256 = str(file_sha256(self.directory / "manifest.json"))
        self.doc = FileRef(self.directory / "manifest.json", self.sha256).read_json()
        if (
            version not in (COMMON_OLD, COMMON_NEW)
            or self.doc["schema_version"] != 1
            or self.doc["version"] != version
            or self.doc["inputs_sha256"] != INPUT_SHA
            or self.doc["fixed_2d"]["manifests"] != FIXED_2D
            or self.doc["status"] not in ("provisional", "confirmed")
        ):
            raise ValueError(f"{directory}: expected the teacher {version}")
        self.status: str = self.doc["status"]
        self.records = {example_key(r): r for r in self.doc["examples"]}
        self.statistics = read_statistics(
            FileRef(
                self.directory / "statistics.npz", self.doc["statistics_sha256"]
            ).verify()
        )

    def _open(self, row: Row) -> tuple[Row, Path]:
        record = self.records[example_key(row)]
        if (
            any(
                record[k] != row[k]
                for k in ("file", "frames", "split", "clip", "camera")
            )
            or record["input_sha256"] != row["sha256"]
        ):
            raise ValueError(f"{example_key(row)}: teacher of another input")
        ref = FileRef.from_manifest(
            self.directory, dict(path=record["file"], sha256=record["sha256"])
        )
        return record, ref.verify()

    def camera(self, row: Row, table: Arrays) -> Arrays:
        """The input of a view with the camera of this version. Reads no label."""
        record, path = self._open(row)
        with np.load(path, allow_pickle=False) as data:
            camera = {key: data[key] for key in CAMERA}
        if (
            any(
                camera[k].shape != table[k].shape or camera[k].dtype != table[k].dtype
                for k in CAMERA
            )
            or camera_sha256(camera) != record["camera_sha256"]
            or not np.allclose(camera["R"] @ camera["R"].T, np.eye(3), atol=1e-6)
            # Every view looks from the near side, which is -Y.
            or (camera["R"].T @ camera["t"])[1] <= 0
            or self.version == COMMON_OLD
            and any(not np.array_equal(camera[k], table[k]) for k in CAMERA)
        ):
            raise ValueError(f"{example_key(row)}: unexpected camera")
        return {**table, **camera}

    def read(self, row: Row, table: Arrays) -> Arrays:
        record, path = self._open(row)
        with np.load(path, allow_pickle=False) as data:
            teacher = {key: data[key] for key in data.files if key not in CAMERA}
        check_teacher(teacher, table, row, record)
        spans = teacher["ball_intervals"]
        time = teacher["cam0_frame"][teacher["ball_weight"] > 0, None]
        inside = (time >= spans[:, 0]) & (time <= spans[:, 1])
        if (
            spans.tolist() != self.doc["intervals"][row["clip"]]
            or not inside.any(1).all()
            or record["located_players"] != teacher["player_pelvis_weight"].sum()
        ):
            raise ValueError(f"{example_key(row)}: other points in play or positions")
        return teacher

    def identity(self) -> Row:
        return dict(
            teacher=self.version,
            teacher_version=self.version,
            teacher_status=self.status,
            test_only=False,
            release=self.doc["sources"]["play"]["version"],
            teacher_sha256=self.sha256,
            statistics_sha256=self.doc["statistics_sha256"],
        )


@dataclass(frozen=True)
class Dataset:
    train: list[Example]
    val: list[Example]
    identity: Row
    specs: tuple[FeatureSpec, ...] = ()
    resident: bool = False
    pinned: bool = False
    # Optimizer draws only: three-camera examples, beside those of ``train``.
    meiji_train: tuple[Example, ...] = ()
    stats: Statistics | None = None
    # The buffers of this process for the examples with a grid on disk.
    staging: Staging | None = None
    ends: float | None = None  # ``time.time`` at which the job is ended, if it matters

    def update_examples(self, cfg: FlowConfig) -> list[Example]:
        """Restrict optimizer draws only. All train rows still define the statistics."""
        if cfg.train_clips is None:
            return self.train
        clips = sorted({e.row["clip"] for e in self.train})
        if (
            len(clips) != 44
            or cfg.train_clips != tuple(clips[::2])
            or any(e.row["split"] != "train" for e in self.train)
            or any(e.row["clip"] in clips for e in self.val)
        ):
            raise ValueError(
                "Expected alternating IDs from 44 train clips, disjoint from val"
            )
        samples = [e for e in self.train if e.row["clip"] in cfg.train_clips]
        expected = {(c, v) for c in cfg.train_clips for v in CAMERAS}
        if (
            len(samples) != len(expected)
            or {(e.row["clip"], e.row["camera"]) for e in samples} != expected
        ):
            raise ValueError("Expected all four views for each training clip")
        return samples

    def bind(self, cfg: FlowConfig) -> FlowConfig:
        """Use the verified manifest dimensions and revisions for the checkpoint."""
        if tuple(f.version for f in self.specs) != tuple(
            f.version for f in cfg.features
        ):
            raise ValueError("Unexpected feature versions")
        if cfg.skeleton != ("skeleton_sha256" in self.identity):
            raise ValueError("Skeleton configuration and dataset differ")
        allmatch = self.identity.get("allmatch_version")
        if cfg.allmatch_version != allmatch:
            raise ValueError("All-match configuration and dataset differ")
        if (
            cfg.ball_2d != ("ball_sha256" in self.identity)
            or cfg.ball_version != self.identity.get("ball_version")
            or cfg.ball_2d
            and allmatch is None
            and self.identity["ball_sha256"] != manifest_sha(cfg.ball_version)
        ):
            raise ValueError("Ball configuration and dataset differ")
        if (cfg.web_version is not None) != ("web_2d" in self.identity):
            raise ValueError("Web configuration and dataset differ")
        version = self.identity.get("teacher_version")
        if cfg.teacher_version != version or (self.stats is None) != (version is None):
            raise ValueError("Teacher configuration and dataset differ")
        if (
            version is not None
            and cfg.purpose == "production"
            and self.identity["teacher_status"] != "confirmed"
        ):
            raise ValueError("Production requires a confirmed teacher")
        if self.stats is not None and cfg.temporal_weight:
            raise ValueError("The given statistics have no temporal scale")
        meiji = self.identity.get("meiji_3d", {})
        if cfg.meiji_version != meiji.get("version") or bool(meiji) != bool(
            self.meiji_train
        ):
            raise ValueError("Three-camera configuration and dataset differ")
        resolved: FlowConfig = cfg.model_copy(update={"features": self.specs})
        return resolved


@dataclass(frozen=True)
class VerifiedExample:
    row: Row
    table: Arrays
    teacher: Arrays
    files: tuple[GridFile, ...]
    player_slots: PlayerSlots | None = None
    disk: DiskGrid | None = None  # stays on the shared disk, also in pinned training
    on_device: bool = False  # in a storage on the GPU, also in pinned training

    def open(self, resident: torch.Tensor | None = None) -> Example:
        features: FeatureGrid
        # No stream at all is a training from poses or the ball alone.
        packed = self.files[0].packed if self.files else None
        if resident is not None and packed is None:
            features = resident.view(self.files[0].shape)
        elif resident is not None or self.disk is not None:
            # Any use of its values is an error, so none can be read past the checks, and
            # no codes can be taken for a grid.
            features = torch.empty(
                self.files[0].shape, dtype=torch.bfloat16, device="meta"
            )
        else:
            grids = tuple(file.open() for file in self.files)
            features = grids[0] if len(grids) == 1 else grids
        return Example(
            self.row,
            self.table,
            self.teacher,
            features,
            player_slots=self.player_slots,
            disk=self.disk,
            on_device=self.on_device,
            packed=packed,
            codes=None if packed is None else resident,
        )


@dataclass(frozen=True)
class VerifiedDataset:
    train: list[VerifiedExample]
    val: list[VerifiedExample]
    identity: Row
    specs: tuple[FeatureSpec, ...]

    poses: torch.Tensor | None = None
    balls: torch.Tensor | None = None
    stats: Statistics | None = None

    def with_ball(self, source: VideoInputs, version: str | None) -> VerifiedDataset:
        """Keep verified features, poses and labels. Bind the requested points separately."""
        if self.poses is None:
            raise ValueError("Ball detections require calibrated skeletons")
        store = BallStore(source, version=version)
        balls = torch.cat([store.read(e.row, e.table) for e in self.train + self.val])
        identity = dict(self.identity, ball_sha256=manifest_sha(version))
        if version is not None:
            identity["ball_version"] = version
        else:
            identity.pop("ball_version", None)
        return replace(self, balls=balls, identity=identity)

    def train_sizes(self, on_device: bool = False) -> list[int]:
        """Of the grids in the storages given to ``open``, in the order of ``train``."""
        if not self.train or any(len(e.files) != 1 for e in self.train):
            raise ValueError("Resident training requires a single stream")
        return [
            e.files[0].elements
            for e in self.train
            if e.disk is None and e.on_device == on_device
        ]

    def open(
        self,
        storage: torch.Tensor | None = None,
        device_storage: torch.Tensor | None = None,
    ) -> Dataset:
        if storage is None:
            train = [e.open() for e in self.train]
        else:
            views = {}
            for on_device, flat in ((False, storage), (True, device_storage)):
                sizes = self.train_sizes(on_device)
                if flat is None:
                    flat = storage[:0]
                if flat.dtype != torch.bfloat16 or flat.shape != (sum(sizes),):
                    raise ValueError("Expected flat BF16 train storage")
                views[on_device] = iter(flat.split(sizes))
            train = [
                e.open(next(views[e.on_device]) if e.disk is None else None)
                for e in self.train
            ]
        val = [e.open() for e in self.val]
        if self.poses is not None:
            samples = train + val
            views = self.poses.split([e.frames * 4 * 17 * 4 + 21 for e in samples])
            samples = [
                replace(e, pose=Skeleton.unpack(v, e.frames))
                for e, v in zip(samples, views, strict=True)
            ]
            if self.balls is not None:
                points = self.balls.split([e.frames for e in samples])
                samples = [
                    replace(e, ball_2d=v) for e, v in zip(samples, points, strict=True)
                ]
            train, val = samples[: len(train)], samples[len(train) :]
        return Dataset(
            train,
            val,
            self.identity,
            self.specs,
            resident=storage is not None
            or (self.poses is not None and self.poses.is_cuda),
            stats=self.stats,
        )


def load_dataset(
    source: VideoInputs,
    features: Path | tuple[Path, ...],
    teacher: Path,
    *,
    smoke: bool,
    specs: tuple[FeatureSpec, ...] = (),
    probe: bool = False,
    skeleton: bool = False,
    ball_2d: bool = False,
    ball_version: str | None = None,
    teacher_version: str | None = None,
) -> Dataset:
    return verify_dataset(
        source,
        features,
        teacher,
        smoke=smoke,
        specs=specs,
        probe=probe,
        skeleton=skeleton,
        ball_2d=ball_2d,
        ball_version=ball_version,
        teacher_version=teacher_version,
    ).open()


def verify_dataset(
    source: VideoInputs,
    features: Path | tuple[Path, ...],
    teacher: Path,
    *,
    smoke: bool,
    specs: tuple[FeatureSpec, ...] = (),
    probe: bool = False,
    skeleton: bool = False,
    ball_2d: bool = False,
    ball_version: str | None = None,
    teacher_version: str | None = None,
) -> VerifiedDataset:
    """S2 may have only version.json and two verified examples, before 'all'.

    ``teacher_version`` names a common teacher, and ``teacher`` is then its directory.
    """
    if ball_version is not None and not ball_2d:
        raise ValueError("Ball input version requires ball_2d")
    if ball_2d and not skeleton:
        raise ValueError("Ball detections require calibrated skeletons")
    if probe and (smoke or len(specs) != 1):
        raise ValueError(
            "A probe requires a single feature version and reviewed labels"
        )
    teacher = teacher.resolve(strict=True)
    common = None
    if teacher_version is not None:
        if probe:
            raise ValueError("A probe requires the reviewed labels")
        common = CommonTeacher(teacher, teacher_version)
        if not smoke and common.status != "confirmed":
            raise ValueError("Training requires a confirmed teacher")
    label_path = teacher / "manifest.json"
    labels = json_object(label_path.read_bytes(), "teacher")
    roots = (features,) if isinstance(features, Path) else features
    if len(roots) != (len(specs) if skeleton else len(specs) or 1):
        raise ValueError("Feature directories must match the configured streams")
    if common is None and (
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
            (smoke or probe) and not (root / "manifest.json").exists(),
        )
        for i, root in enumerate(roots)
    ]
    if streams and len({stream.spec.grid for stream in streams}) != 1:
        raise ValueError("Cannot concatenate mismatched spatial grids")
    targets = {example_key(r): r for r in labels["examples"]}
    known = {example_key(r) for r in source.rows}
    if (
        len(targets) != len(labels["examples"])
        or not targets.keys() <= known
        or not smoke
        and targets.keys() != known
    ):
        raise ValueError("Duplicate, missing or unselected teacher examples")
    splits: dict[str, list[VerifiedExample]] = {"train": [], "val": []}
    selected = set()
    if probe:
        for split, stride in (("train", 11), ("val", 3)):
            clips = sorted({r["clip"] for r in source.rows if r["split"] == split})
            selected.update(clips[::stride])
    for row in source.rows:
        if probe and row["clip"] not in selected:
            continue
        key = example_key(row)
        if smoke and key not in S2_KEYS:
            continue
        table = source.read(row)
        if common is None:
            t = read_teacher(teacher, targets[key], row, table)
        else:
            t = common.read(row, table)
            table = common.camera(row, table)
        files = tuple(stream.verify(row, table) for stream in streams)
        splits[row["split"]].append(VerifiedExample(row, table, t, files))

    expected = (16, 16) if probe else (2, 0) if smoke else (176, 44)
    if (len(splits["train"]), len(splits["val"])) != expected:
        raise ValueError("Unexpected split sizes")
    poses = None
    if skeleton:
        store = SkeletonStore(source)
        poses = torch.cat(
            [
                x.flatten()
                for group in ("train", "val")
                for e in splits[group]
                for x in store.read(e.row, e.table)
            ]
        )
    data = VerifiedDataset(
        poses=poses,
        stats=None if common is None else common.statistics,
        **splits,
        specs=tuple(stream.spec for stream in streams) if specs else (),
        identity=dict(
            inputs_sha256=INPUT_SHA,
            **({"skeleton_sha256": MANIFEST_SHA} if skeleton else {}),
            **(
                dict(
                    teacher=labels["version"],
                    teacher_status=labels["status"],
                    test_only=labels["test_only"],
                    release=labels["release_version"],
                    teacher_sha256=file_sha256(label_path),
                )
                if common is None
                else common.identity()
            ),
            **(
                streams[0].provenance()
                if len(streams) == 1
                else {"streams": [s.provenance() for s in streams]}
            ),
            smoke=smoke,
            **({"probe": sorted(selected)} if probe else {}),
        ),
    )
    return data.with_ball(source, ball_version) if ball_2d else data


def statistics(train: list[Example], *, temporal: bool = False) -> Statistics:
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
    stats = Statistics(Scene(*means), Scene(*stds))
    if temporal:
        rms = train_rms(
            (stats.normalize(t).players, w.players)
            for t, w in zip(targets, weights, strict=True)
        )
        stats = stats._replace(temporal_rms=rms)
    return stats
