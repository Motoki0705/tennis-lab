"""The three-camera recordings as scene examples, for training and for scoring.

The input version calls every row "val", and the video features are bound to those
rows. How a recording is used is decided here and nowhere else.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Literal

import torch

from src.tennis_scene.analytics.ingest.input_files import file_sha256

from ..configuration.flow import FlowConfig
from ..features.inputs import Row
from ..features.paths import shared_feature_directory
from ..training.data import Dataset, VerifiedDataset, VerifiedExample
from ..training.features import Stream
from ..web.data import feature_identity, same_backbone
from .ball2d import MeijiBalls
from .inputs import FEATURES, VERSION, MeijiInputs
from .skeletons import MeijiSkeletons
from .teacher import MeijiTeacher

Use = Literal["train", "val"]
# Decided by the user on 2026-12-25. Clips of one recording never fall on both sides.
RECORDINGS: dict[str, Use] = {
    "video_000": "train",
    "video_001": "train",
    "video_002": "val",
}
# The ball version of the model's training, and the same method on these videos.
BALLS = {None: "i935", "m001-ball-a1024dp-v1": "a1024"}


def use_of(clip: str) -> Use:
    return RECORDINGS[clip.split("-")[0]]


def recordings(use: Use) -> list[str]:
    return [name for name, value in RECORDINGS.items() if value == use]


def with_balls(data: VerifiedDataset, cfg: FlowConfig, root: Path) -> VerifiedDataset:
    """Bind the 2D ball of the model's detector. Grids, poses and labels stay."""
    kept = {k: v for k, v in data.identity.items() if not k.startswith("ball_")}
    if not cfg.ball_2d:
        return replace(data, balls=None, identity=kept)
    if cfg.ball_version not in BALLS:
        raise ValueError(f"No {cfg.ball_version} points for these recordings")
    method = BALLS[cfg.ball_version]
    directory = root / f"balls-{method}"
    digest = str(file_sha256(directory / "manifest.json"))
    source = MeijiInputs(root / "inputs")
    store = MeijiBalls(source, directory, digest=digest, method=method)
    points = [store.read(e.row, e.table) for e in data.train + data.val]
    return replace(
        data,
        balls=torch.cat(points),
        identity=dict(kept, ball_method=method, ball_sha256=digest),
    )


def verify_meiji(
    cfg: FlowConfig, root: Path, uses: Sequence[Use] = ("train", "val")
) -> VerifiedDataset:
    """``root`` holds inputs, skeletons, teacher and balls-METHOD directories.

    ``train`` and ``val`` follow RECORDINGS. The poses are always read: they also
    say which slots are occupied, for models without a pose input too.
    """
    (spec,) = cfg.features
    source = MeijiInputs(root / "inputs")
    stream = Stream(
        source,
        shared_feature_directory(FEATURES),
        spec.model_copy(update=dict(version=FEATURES)),
        smoke=False,
    )
    same_backbone(
        stream.identity, feature_identity(shared_feature_directory(spec.version))
    )

    def digest(name: str) -> str:
        return str(file_sha256(root / name / "manifest.json"))

    skeletons = MeijiSkeletons(source, root / "skeletons", digest("skeletons"))
    teacher = MeijiTeacher(source, root / "teacher", digest("teacher"))
    examples: dict[Use, list[VerifiedExample]] = {"train": [], "val": []}
    poses: dict[Use, list[torch.Tensor]] = {"train": [], "val": []}
    for row in source.rows:
        use = use_of(row["clip"])
        if use not in uses:
            continue
        table = source.read(row)
        pose, slots = skeletons.read(row, table)
        labels = teacher.read(row, table, slots)
        files = (stream.verify(row, table),)
        examples[use].append(VerifiedExample(row, table, labels, files, slots))
        poses[use].extend(x.flatten() for x in pose)
    if not examples["train"] and not examples["val"]:
        raise ValueError(f"No clips of the recordings for {' or '.join(uses)}")
    data = VerifiedDataset(
        train=examples["train"],
        val=examples["val"],
        identity=dict(
            version=VERSION,
            recordings=dict(RECORDINGS),
            inputs_sha256=source.manifest_sha,
            skeletons_sha256=skeletons.sha256,
            undetected_sides=skeletons.undetected,
            teacher_sha256=teacher.sha256,
            teacher_status=teacher.status,
            features=stream.provenance(),
        ),
        specs=(stream.spec,),
        poses=torch.cat(poses["train"] + poses["val"]),
    )
    return with_balls(data, cfg, root)


def load_meiji(
    cfg: FlowConfig, verified: VerifiedDataset | None = None
) -> VerifiedDataset:
    """The training recordings on the server, for the mixture of ``cfg``.

    ``verified`` is the result for another run of the group with the same features.
    Then only the ball points are read again.
    """
    root = Path("/hpc_share") / os.environ["USER"] / "data/mono_scene_fm/meiji3"
    if verified is not None:
        return with_balls(verified, cfg, root)
    data = verify_meiji(cfg, root, ("train",))
    if data.identity["teacher_status"] != "confirmed":
        raise ValueError("Training requires points in play that a person confirmed")
    # The manifest fixes every grid, whichever recordings this process has read.
    del data.identity["features"]["feature_metadata_sha256"]
    return data


def mix_meiji(
    data: Dataset, meiji: VerifiedDataset, storage: torch.Tensor | None = None
) -> Dataset:
    """Only updates see these examples. Statistics and val stay with match_001."""
    if not meiji.train or any(use_of(e.row["clip"]) != "train" for e in meiji.train):
        raise ValueError("Only the training recordings may enter the updates")
    extra = tuple(meiji.open(storage).train)
    identity: Row = dict(
        data.identity,
        meiji_3d=dict(meiji.identity, examples=[e.name for e in extra]),
    )
    return replace(data, meiji_train=extra, identity=identity)
