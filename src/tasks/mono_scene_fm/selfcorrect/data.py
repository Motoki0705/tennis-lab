"""The training views as they are and mirrored, and the versions that hold their grids.

The 640 views come first and their mirrored ones after them in the same order. Neither
validation nor scoring sees a mirrored view.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch

from ..allmatch.data import AllMatch, Features, Located, View
from ..allmatch.inputs import VERSION, AllMatchInputs
from ..features.inputs import Inputs, Row
from ..features.paths import shared_feature_directory
from ..generate_dataset.inputs import Arrays
from ..models.state import Statistics
from ..redraw.film import VERSION as FRAMES
from ..redraw.film import Frames
from ..redraw.flip import MirroredInputs, flip_labels, flip_table
from ..training.data import Example, statistics
from ..training.features import Stream
from ..web.data import same_backbone
from .config import Config

FLIPPED = "flipped"  # in the row of a mirrored example, beside the values of the inputs
MODEL_INPUTS = dict(
    video="used",
    players_per_side="used",
    skeletons="not used",
    ball_2d="not used",
    camera="projects and draws the model's own estimates, and is no input itself",
)


def is_mirrored(row: Row) -> bool:
    return bool(row.get(FLIPPED))


def original(row: Row) -> Row:
    return {k: v for k, v in row.items() if k != FLIPPED}


def mirrored(view: View) -> View:
    """A side with one player keeps the first slot, so the same slots are taken."""
    return View(
        {**view.row, FLIPPED: True},
        flip_table(view.table),
        flip_labels(view.labels, view.row["players_per_side"]),
        view.slots,
    )


class Views(AllMatch):
    """``frames`` holds the original frames, if not at their place on the server."""

    def __init__(
        self,
        root: Path,
        source: AllMatchInputs | None = None,
        frames: Path | None = None,
    ):
        super().__init__(root, source)
        self.frames = Frames(self.source, frames or shared_feature_directory(FRAMES))

    def original_rows(self) -> tuple[list[Row], list[Row]]:
        rows: tuple[list[Row], list[Row]] = super().training_rows()
        return rows

    def training_rows(self) -> tuple[list[Row], list[Row]]:
        train, val = self.original_rows()
        return [*train, *({**row, FLIPPED: True} for row in train)], val

    def view(self, row: Row) -> View:
        plain = super().view(original(row))
        return mirrored(plain) if is_mirrored(row) else plain

    def statistics(self, train: Sequence[View]) -> Statistics:
        """Once for all processes of the job: 1,280 views take 7 GB for a moment."""
        return statistics(
            [
                Example(v.row, v.table, v.labels, torch.empty(0), player_slots=v.slots)
                for v in train
            ]
        )

    def identity(self, features: Features) -> Row:
        return dict(
            allmatch_version=VERSION,
            inputs_sha256=self.source.manifest_sha,
            teacher_sha256=self.teacher.sha256,
            model_inputs=MODEL_INPUTS,
            features=features.identity(),
            frames=self.frames.identity(),
            smoke=False,
        )


class Grids:
    """One version with all views, and one with the mirrored training views."""

    def __init__(self, data: Views, cfg: Config, root: Path | None = None):
        """``root`` holds the versions, if they are not at their place on the server."""

        def stream(version: str, inputs: Inputs) -> Stream:
            where = (
                shared_feature_directory(version) if root is None else root / version
            )
            spec = cfg.features.model_copy(update=dict(version=version))
            return Stream(inputs, where, spec, smoke=False)

        self.plain = stream(cfg.features.version, data.source)
        self.flipped = stream(cfg.flipped, MirroredInputs(data.source))
        same_backbone(self.flipped.identity, self.plain.identity)
        self.spec = self.plain.spec

    def find(self, row: Row, table: Arrays) -> Located:
        stream = self.flipped if is_mirrored(row) else self.plain
        return Located(stream.find(original(row), table), stream.root.name)

    def identity(self) -> Row:
        """The manifests fix every grid, whichever views this process has read."""
        return {
            stream.root.name: dict(
                version_sha256=stream.version_sha, manifest_sha256=stream.manifest_sha
            )
            for stream in (self.plain, self.flipped)
        }
