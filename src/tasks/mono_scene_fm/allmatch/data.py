"""The scene examples of all matches, and what binds a checkpoint to them.

640 views of match_001 to match_005 and match_007 train. The 44 validation views of
match_001 watch the training. The 111 views of match_006 are scored apart from them: no
update and no statistic sees that match, but its day, place and cameras are not new.

Everything is read from finished versions, and one missing view stops a run at the start.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from ..configuration.flow import FeatureSpec, FlowConfig
from ..features.inputs import Row, VideoInputs
from ..features.paths import feature_directory, shared_feature_directory
from ..generate_dataset.inputs import Arrays
from ..models.transformer import PlayerSlots
from ..multiview.inputs import FEATURES as MEIJI3_FEATURES
from ..multiview.inputs import MeijiInputs
from ..skeleton.store import Skeleton
from ..training.data import (
    COMMON_NEW,
    Dataset,
    Example,
    VerifiedDataset,
    VerifiedExample,
    statistics,
    verify_dataset,
)
from ..training.disk import DiskGrid, survey
from ..training.features import FeatureFile, GridFile, Stream
from ..web.data import same_backbone
from .balls import AllMatchBalls
from .earlier import Earlier
from .inputs import VERSION, AllMatchInputs, recording_of
from .skeletons import AllMatchSkeletons, pose_of
from .teacher import AllMatchTeacher

NAME = "allmatch-v1"  # the directory of these versions on the server
# The jobs that extracted what the two older versions do not hold.
PARTS = ("match_002", "match_003-1of2", "match_003-2of2", "match_006", "match_007")
HELD_OUT = "match_006"


def part_version(part: str) -> str:
    return f"allmatch-{part}-vjepa21-g-v1"


class Located(NamedTuple):
    file: FeatureFile
    version: str
    local: bool  # on the disk of the host, else on NFS


class AllMatchFeatures:
    """The grids of all views, from the versions that hold them."""

    def __init__(self, source: AllMatchInputs, earlier: Earlier, spec: FeatureSpec):
        self.source, self.earlier = source, earlier
        self.streams: dict[str, Stream] = {}
        self.versions: dict[str, str] = {}

        def add(version: str, stream: Stream, files: Iterable[str]) -> None:
            for file in files:
                if self.versions.setdefault(file, version) != version:
                    raise ValueError(f"{file}: in {self.versions[file]} and {version}")
            self.streams[version] = stream

        for older, version in (
            (earlier.match001, spec.version),
            (earlier.meiji3, MEIJI3_FEATURES),
        ):
            stream = Stream(
                older,
                feature_directory(version),
                spec.model_copy(update=dict(version=version)),
                smoke=False,
            )
            rows = [r for r in source.rows if earlier.source(r) is older]
            add(version, stream, (r["file"] for r in rows))
        for part in PARTS:
            version = part_version(part)
            own = AllMatchInputs(
                source.directory, part=part, digest=source.manifest_sha
            )
            stream = Stream(
                own,
                shared_feature_directory(version),
                spec.model_copy(update=dict(version=version)),
                smoke=False,
            )
            add(version, stream, (r["file"] for r in own.rows))
        first = self.streams[spec.version]
        for stream in self.streams.values():
            same_backbone(stream.identity, first.identity)
        self.spec: FeatureSpec = first.spec
        source.require(
            (r["file"] for r in source.rows if r["file"] in self.versions), "features"
        )

    def find(self, row: Row, table: Arrays) -> Located:
        version = self.versions[row["file"]]
        stream = self.streams[version]
        older = self.earlier.source(row)
        if older is None:
            return Located(stream.find(row, table), version, False)
        return Located(stream.find(*self.earlier.find(row, table)), version, True)

    def identity(self) -> Row:
        """The manifests fix every grid, whichever views this process has read."""
        return {
            version: dict(
                version_sha256=stream.version_sha, manifest_sha256=stream.manifest_sha
            )
            for version, stream in self.streams.items()
        }


@dataclass(frozen=True)
class View:
    """One example without its video."""

    row: Row
    table: Arrays
    labels: Arrays
    pose: Skeleton
    ball: torch.Tensor
    slots: PlayerSlots

    def example(self, file: GridFile, disk: DiskGrid | None = None) -> VerifiedExample:
        return VerifiedExample(
            self.row, self.table, self.labels, (file,), self.slots, disk
        )


class AllMatch:
    """``root`` holds inputs, skeletons, balls-i935 and teacher."""

    def __init__(self, root: Path, source: AllMatchInputs | None = None):
        self.root = root
        self.source = source or AllMatchInputs(root / "inputs")
        self.skeletons = AllMatchSkeletons(self.source, root / "skeletons")
        self.balls = AllMatchBalls(self.source, root / "balls-i935", "i935")
        self.teacher = AllMatchTeacher(self.source, root / "teacher", self.skeletons)

    def require_all(self) -> None:
        for name in ("skeletons", "balls", "teacher"):
            self.source.require(getattr(self, name).records, name)

    def view(self, row: Row) -> View:
        table = self.source.read(row)
        pose, slots = pose_of(self.skeletons.arrays(row, table), table)
        labels = self.teacher.read(row, table, slots)
        return View(row, table, labels, pose, self.balls.read(row, table), slots)

    def identity(self, features: AllMatchFeatures) -> Row:
        return dict(
            allmatch_version=VERSION,
            inputs_sha256=self.source.manifest_sha,
            skeleton_sha256=self.skeletons.sha256,
            ball_sha256=self.balls.sha256,
            teacher_sha256=self.teacher.sha256,
            undetected_sides=self.skeletons.undetected,
            features=features.identity(),
            smoke=False,
        )

    def training_rows(self) -> tuple[list[Row], list[Row]]:
        """The updates and statistics, and the views that watch them."""
        rows = self.source.rows
        train = [r for r in rows if r["split"] == "train"]
        val = [r for r in rows if r["split"] == "val" and r["match"] != HELD_OUT]
        if any(r["match"] == HELD_OUT for r in train):
            raise ValueError(f"{HELD_OUT} never trains")
        return train, val

    def scored_rows(self) -> dict[str, list[Row]]:
        """Two sets that are never averaged together."""
        rows = [r for r in self.source.rows if r["split"] == "val"]
        held = [r for r in rows if r["match"] == HELD_OUT]
        return {
            "match_001": [r for r in rows if r["match"] != HELD_OUT],
            HELD_OUT: held,
        }


def dataset(
    data: AllMatch,
    features: AllMatchFeatures,
    train: Sequence[tuple[View, VerifiedExample]],
    val: Sequence[tuple[View, VerifiedExample]],
) -> VerifiedDataset:
    views = [view for view, _ in (*train, *val)]
    return VerifiedDataset(
        train=[example for _, example in train],
        val=[example for _, example in val],
        identity=data.identity(features),
        specs=(features.spec,),
        poses=torch.cat([x.flatten() for view in views for x in view.pose]),
        balls=torch.cat([view.ball for view in views]),
    )


def earlier_versions(server_data: Path) -> Earlier:
    """``/hpc_share/$USER/data``: the inputs that the older features name."""
    return Earlier(
        VideoInputs(server_data / "4891-match001-v1"),
        MeijiInputs(server_data / "mono_scene_fm/meiji3/inputs"),
    )


def load_scored(
    data: AllMatch, features: AllMatchFeatures, name: str
) -> VerifiedDataset:
    """One set for scoring, with the identity that the checkpoints carry."""
    pairs = []
    for row in data.scored_rows()[name]:
        view = data.view(row)
        found = features.find(row, view.table)
        pairs.append((view, view.example(survey(found.file).file)))
    return dataset(data, features, [], pairs)


def scored_beside(cfg: FlowConfig) -> bool:
    """Whether a run on match_001 alone can be scored on the same views.

    The runs of E033 with the new calibration can. They read the skeletons and the ball
    of the same methods, and nobody trained them on another match or on Web clips.
    """
    return bool(cfg.teacher_version == COMMON_NEW)


def match001_dataset(
    cfg: FlowConfig, server_data: Path, scored: Sequence[Example]
) -> Dataset:
    """What a run of E033 was bound to, to open its checkpoint with its own statistics.

    ``scored`` are the validation views of match_001 as all matches hold them. They must
    have the cameras that the run was trained with.
    """
    if not scored_beside(cfg):
        raise ValueError("Expected a run on match_001 with the new calibration")
    own = verify_dataset(
        VideoInputs(server_data / "4891-match001-v1"),
        tuple(feature_directory(f.version) for f in cfg.features),
        server_data / "mono_scene_fm" / COMMON_NEW / "teacher",
        smoke=False,
        specs=cfg.features,
        skeleton=cfg.skeleton,
        ball_2d=cfg.ball_2d,
        ball_version=cfg.ball_version,
        teacher_version=COMMON_NEW,
        grids=False,
    )
    tables = {f"match_001-{e.row['clip']}-{e.row['camera']}": e.table for e in own.val}
    if tables.keys() != {e.name for e in scored} or any(
        not np.array_equal(tables[e.name][key], e.table[key])
        for e in scored
        for key in ("frame", "pts", "K", "R", "t")
    ):
        raise ValueError("The run and the scored views have other times or cameras")
    return Dataset([], [], own.identity, own.specs, stats=own.stats)


def look(data: AllMatch, rows: Sequence[Row]) -> Row:
    """What these views hold, without any video feature. No model can train on it."""
    views = [data.view(row) for row in rows]
    # Statistics come from the training views alone, as in training.
    train = [
        Example(v.row, v.table, v.labels, torch.empty(0), player_slots=v.slots)
        for v in views
        if v.row["split"] == "train"
    ]
    groups: dict[str, dict[str, int]] = {}
    for v in views:
        name = f"{v.row['match']}/{v.row['split']}/{recording_of(v.row['clip'])}"
        group = groups.setdefault(name, {})
        for key, value in dict(
            views=1,
            times=v.row["frames"],
            ball_labels=int((v.labels["ball_weight"] > 0).sum()),
            ball_detections=int(v.ball[:, 3].sum()),
            bodies=int(v.labels["player_weight"].sum()),
            positions=int(v.labels["player_pelvis_weight"].sum()),
            joints=int(v.pose.joints[..., 3].sum()),
            empty_slots=4 - sum(v.slots),
        ).items():
            group[key] = group.get(key, 0) + value
    result: Row = dict(groups=groups, slots=data.teacher.slots)
    if train:
        stats = statistics(train)
        result["statistics"] = {
            name: dict(ball=scene.ball.tolist(), pelvis=scene.players[:, :3].tolist())
            for name, scene in (("mean", stats.mean), ("std", stats.std))
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=look.__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--inputs", type=Path, help="if they are not under ROOT")
    parser.add_argument("--only", nargs="+", help="recordings or clips")
    args = parser.parse_args()
    source = AllMatchInputs(args.inputs or args.root / "inputs")
    data = AllMatch(args.root, source)
    if args.only is None:
        data.require_all()
    rows = source.rows if args.only is None else source.select(args.only)
    print(json.dumps(look(data, rows), indent=1))


if __name__ == "__main__":
    main()
