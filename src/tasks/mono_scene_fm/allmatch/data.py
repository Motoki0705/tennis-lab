"""The scene examples of all matches, and what binds a checkpoint to them.

640 views of match_001 to match_005 and match_007 train. The 44 validation views of
match_001 watch the training. The 111 views of match_006 are scored apart from them: no
update and no statistic sees that match, but its day, place and cameras are not new.

The model reads the video and how many players a side has. The calibration is there for
the projected part of the loss and for errors in pixels. No 2D detection is read.

Everything is read from finished versions, and one missing view stops a run at the start.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import torch

from ..configuration.flow import FeatureSpec
from ..features.inputs import Row, VideoInputs
from ..features.paths import shared_feature_directory
from ..generate_dataset.inputs import Arrays
from ..models.state import Statistics
from ..models.transformer import PlayerSlots
from ..multiview.inputs import FEATURES as MEIJI3_FEATURES
from ..multiview.inputs import MeijiInputs
from ..training.data import (
    Example,
    VerifiedDataset,
    VerifiedExample,
    statistics,
)
from ..training.disk import DiskGrid, SharedDisk, each, inspect
from ..training.features import FeatureFile, GridFile, Stream, file_identity
from ..web.data import same_backbone
from .earlier import Earlier
from .inputs import VERSION, AllMatchInputs, occupied, recording_of
from .teacher import AllMatchTeacher

NAME = "allmatch-v1"  # the directory of these versions on the server
# The jobs that extracted what the two older versions do not hold.
PARTS = ("match_002", "match_003-1of2", "match_003-2of2", "match_006", "match_007")
HELD_OUT = "match_006"
# Every checkpoint carries it, see ``Dataset.identity``.
MODEL_INPUTS = dict(
    video="used",
    players_per_side="used",
    skeletons="not used",
    ball_2d="not used",
    camera="not used, only in the loss and the scores",
)


def part_version(part: str) -> str:
    return f"allmatch-{part}-vjepa21-g-v1"


class Located(NamedTuple):
    file: FeatureFile
    version: str


class Features(Protocol):
    """Where the grid of every view is, and what its version is."""

    spec: FeatureSpec

    def find(self, row: Row, table: Arrays) -> Located: ...
    def identity(self) -> Row: ...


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
                shared_feature_directory(version),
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
            return Located(stream.find(row, table), version)
        return Located(stream.find(*self.earlier.find(row, table)), version)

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
    slots: PlayerSlots

    def example(
        self,
        file: FeatureFile,
        disk: DiskGrid | None = None,
        *,
        on_device: bool = False,
    ) -> VerifiedExample:
        """With ``disk`` its grid stays there. Else a storage already holds it."""
        named = GridFile(file.path, file.shape, file_identity(file.path), file.packed)
        return VerifiedExample(
            self.row, self.table, self.labels, (named,), self.slots, disk, on_device
        )


class AllMatch:
    """``root`` holds inputs and teacher."""

    def __init__(self, root: Path, source: AllMatchInputs | None = None):
        self.root = root
        self.source = source or AllMatchInputs(root / "inputs")
        self.teacher = AllMatchTeacher(self.source, root / "teacher")

    def require_all(self) -> None:
        self.source.require(self.teacher.records, "teacher")

    def view(self, row: Row) -> View:
        table = self.source.read(row)
        return View(row, table, self.teacher.read(row, table), occupied(row))

    def statistics(self, train: Sequence[View]) -> Statistics | None:
        """For all processes of a job. None: each computes its own."""
        return None

    def identity(self, features: Any) -> Row:
        return dict(
            allmatch_version=VERSION,
            inputs_sha256=self.source.manifest_sha,
            teacher_sha256=self.teacher.sha256,
            model_inputs=MODEL_INPUTS,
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
    features: Features,
    train: list[VerifiedExample],
    val: list[VerifiedExample],
) -> VerifiedDataset:
    return VerifiedDataset(
        train=train,
        val=val,
        identity=data.identity(features),
        specs=(features.spec,),
    )


def earlier_versions(server_data: Path) -> Earlier:
    """``/hpc_share/$USER/data``: the inputs that the older features name."""
    return Earlier(
        VideoInputs(server_data / "4891-match001-v1"),
        MeijiInputs(server_data / "mono_scene_fm/meiji3/inputs"),
    )


def load_scored(
    data: AllMatch, features: Features, name: str, disk: SharedDisk
) -> VerifiedDataset:
    """One set for scoring, with the identity that the checkpoints carry.

    Every grid stays on the shared disk, and is checked when it is read for its scores.
    """
    return load_views(data, features, data.scored_rows()[name], disk)


def load_views(
    data: AllMatch, features: Features, rows: Sequence[Row], disk: SharedDisk
) -> VerifiedDataset:
    """Any of the views, as ``load_scored`` has its own."""
    views = [data.view(row) for row in rows]
    files = [features.find(v.row, v.table).file for v in views]
    grids = each(lambda file: inspect(file, disk), files)
    examples = [v.example(g.file, g) for v, g in zip(views, grids, strict=True)]
    return dataset(data, features, [], examples)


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
            bodies=int(v.labels["player_weight"].sum()),
            positions=int(v.labels["player_pelvis_weight"].sum()),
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
