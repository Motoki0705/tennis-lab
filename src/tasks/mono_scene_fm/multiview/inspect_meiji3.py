"""The three-camera clips of this package in the form of ``inspection``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
)

from ..features.inputs import Row
from ..generate_dataset.inputs import Arrays
from .ball2d import identity, load_view
from .inputs import MeijiInputs
from .inspection import SINGLES, Clip
from .people import Videos
from .players import load_tracked, read_views
from .source import CAMERAS
from .teacher import verified

VALIDATION = ("video_002",)


@dataclass(frozen=True)
class Versions:
    """The versions shown. ``other`` is a second version of the observations."""

    videos: Videos
    inputs: MeijiInputs
    players: Path
    observations: Path
    ball2d: Path  # every frame, from ``ball2d detect``
    ball3d: Path
    events: Mapping[str, Sequence[Row]]
    points: Sequence[Row]
    other: Path | None = None
    bodies: Path | None = None  # the output of placement

    @property
    def names(self) -> list[str]:
        raw = (self.players / "manifest.json").read_bytes()
        return [r["clip"] for r in json_object(raw, "players")["clips"]]

    @property
    def label(self) -> str:
        digest: str = file_sha256(self.players / "manifest.json")
        return f"{self.players.parent.name}-{digest[:8]}"

    @cached_property
    def placed(self) -> Mapping[str, FileRef]:
        """The files of the bodies, which must come from the players shown."""
        if self.bodies is None:
            return {}
        files: Mapping[str, FileRef]
        files, digest = verified(self.bodies)
        manifest = FileRef(self.bodies / "manifest.json", digest).read_json()
        if manifest["players_sha256"] != file_sha256(self.players / "manifest.json"):
            raise ValueError(f"{self.bodies}: placed on another version of the players")
        return files

    def read(self, name: str) -> Clip:
        source, cameras = self.videos.source(name), self.videos.cameras(name)
        stores = [self.observations, self.other]
        ball = arrays(verified(self.ball3d)[0][name])
        rows = {r["camera"]: r for r in self.inputs.rows if r["clip"] == name}
        detected = []
        for camera in CAMERAS:
            row = rows[camera]
            meta = identity(row, self.inputs.manifest_sha)
            raw = load_view(self.ball2d / row["file"], meta, row["num_frames"])
            found = raw["a1024_dp"]
            detected.append(np.where(found[:, 3:] > 0, found[:, :2], np.nan))
        players = load_tracked(self.players, name)
        if (players["joint_valid"].any(-1) & players["undecided"]).any():
            raise ValueError(
                f"{name}: 3D joints at times without a decided left and right"
            )
        return Clip(
            name,
            "val" if name.split("-")[0] in VALIDATION else "train",
            SINGLES,
            cameras,
            source,
            tuple(read_views(s / name, source, cameras)[0] for s in stores if s),
            players,
            ball,
            tuple(detected),
            None,
            self.events[name.replace("-", "/", 1)],
            [p for p in self.points if p["clip"].replace("/", "-") == name],
            "release",
            None if self.bodies is None else arrays(self.placed[name]),
        )


def arrays(file: FileRef) -> Arrays:
    with np.load(file.verify(), allow_pickle=False) as data:
        return dict(data)
