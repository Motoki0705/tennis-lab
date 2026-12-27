"""Skeletons for the times at which one camera alone gives none of a player.

Two sources, the first one first:

* ``MATCHED``: the camera alone chose nobody, although the match of the views found the
  player among its detections.
* ``DRAWN``: the detector saw nobody there. The pose model read a box drawn from the 3D
  of the other views and times.

A time keeps an added skeleton only while the views then agree on shoulders and hips.
The two belong together: the first one alone failed its limits (E028). Nothing that a
camera chose is ever replaced, and every added skeleton is recorded, so a later step can
leave it out again. The single-view input of the scene model stays as it was.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from enum import IntEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)

from . import handedness

if TYPE_CHECKING:
    from .players import Views

DRAWN_VERSION = "meiji3-fills-v1"
Rows: TypeAlias = NDArray[np.int64]


class Source(IntEnum):
    """Where the skeleton of one player, view and frame comes from."""

    NONE = -1
    DETECTED = 0
    MATCHED = 1
    DRAWN = 2


@dataclass(frozen=True)
class FillRule:
    """Decided on video_000 and 002 before video_001 was looked at (E028)."""

    agree: float = 0.13  # torso heights, the view that fits worst


RULE = FillRule()


@dataclass(frozen=True)
class Drawn:
    """[n] skeletons of one clip that the pose model read in drawn boxes.

    ``frame`` is on the view's own axis. ``reference_views`` [n,3] and
    ``reference_frames`` [n,2] say what the box was drawn from: the views read at that
    time, and the closest decided frames of cam0 before and after it (-1 without one).
    """

    model_identity: str
    index: Rows  # place in the file
    player: Rows
    view: Rows
    frame: Rows
    boxes: NDArray[np.float32]
    keypoints: NDArray[np.float32]
    reference_views: NDArray[np.bool_]
    reference_frames: Rows

    @property
    def at(self) -> tuple[Rows, Rows, Rows]:
        return self.player, self.view, self.frame

    def take(self, which: NDArray[np.bool_]) -> Drawn:
        parts = {f.name: getattr(self, f.name) for f in fields(self)}
        name = parts.pop("model_identity")
        return Drawn(name, **{k: value[which] for k, value in parts.items()})


class DrawnFiles:
    """``manifest.json`` and one npz per clip.

    ``made`` says which 3D the boxes were drawn from and how the pose model read them.
    """

    def __init__(self, directory: Path) -> None:
        manifest = directory / "manifest.json"
        self.directory, self.sha256 = directory, file_sha256(manifest)
        record = FileRef(manifest, self.sha256).read_json()
        if record["version"] != DRAWN_VERSION:
            raise ValueError(f"{directory}: expected {DRAWN_VERSION}")
        self.model_identity = str(record["model_identity"])
        self.made: dict[str, Any] = record["made"]
        self.files = {r["clip"]: r["sha256"] for r in record["clips"]}

    def read(self, name: str) -> Drawn:
        path = FileRef(self.directory / f"{name}.npz", self.files[name]).verify()
        with np.load(path, allow_pickle=False) as data:
            names = [f.name for f in fields(Drawn)][2:]
            return Drawn(
                self.model_identity,
                np.arange(len(data["player"]), dtype=np.int64),
                *(data[k] for k in names),
            )


@dataclass(frozen=True)
class Extended:
    """``views`` with the drawn skeletons behind the detections of their frames.

    ``detected`` holds, per view, the row of the store of every row of ``views``, or -1
    for a drawn one. ``drawn`` is the reverse: its place in :class:`Drawn`, or -1.
    ``index`` leads from there to the place in the file.
    """

    views: Views
    detected: tuple[Rows, ...]
    drawn: tuple[Rows, ...]
    index: Rows


def extend(views: Views, drawn: Drawn) -> Extended:
    detections, poses, stored, places = [], [], [], []
    for v, (detection, pose) in enumerate(
        zip(views.detections, views.poses, strict=True)
    ):
        if pose.model_identity != drawn.model_identity:
            raise ValueError(
                f"{pose.camera_id}: the drawn boxes were read by another pose model"
            )
        frames = len(detection.frame_offsets) - 1
        own: Rows = np.repeat(np.arange(frames), np.diff(detection.frame_offsets))
        new = np.flatnonzero(drawn.view == v)
        frame = np.r_[own, drawn.frame[new]]
        order = np.argsort(frame, kind="stable")
        offsets = np.r_[0, np.cumsum(np.bincount(frame, minlength=frames))]
        rows: Rows = np.arange(len(frame), dtype=np.int64)
        boxes = np.concatenate((detection.boxes_xyxy, drawn.boxes[new]))[order]
        score = np.r_[detection.confidence, np.ones(len(new), np.float32)][order]
        points = np.concatenate((pose.keypoints, drawn.keypoints[new]))[order]
        detections.append(
            PersonDetectionOutput(
                detection.camera_id, offsets.astype(np.int64), boxes, score, rows
            )
        )
        poses.append(
            PersonPoseFeaturesOutput(
                pose.camera_id,
                offsets.astype(np.int64),
                rows,
                points,
                pose.model_identity,
                pose.preprocessing_identity,
            )
        )
        stored.append(np.r_[np.arange(len(own)), np.full(len(new), -1)][order])
        places.append(np.r_[np.full(len(own), -1), new][order])
    return Extended(
        replace(views, detections=tuple(detections), poses=tuple(poses)),
        tuple(stored),
        tuple(places),
        drawn.index,
    )


def moved(rows: Rows, extended: Extended) -> Rows:
    """[player,view,own frame] rows of the store -> rows of ``extended.views``."""
    result = np.full_like(rows, -1)
    for v, stored in enumerate(extended.detected):
        place = np.flatnonzero(stored >= 0)
        found = rows[:, v] >= 0
        result[:, v][found] = place[rows[:, v][found]]
    return result


@dataclass(frozen=True)
class Filled:
    """The clip with its additions.

    ``rows`` [player,view,own frame] is the completed choice, as rows of
    ``extended.views``. ``source`` tells the :class:`Source` of each.
    """

    extended: Extended
    rows: Rows
    source: NDArray[np.int8]


def _placed(views: Views, stored: Rows, drawn: Drawn) -> tuple[Extended, Rows]:
    """``stored`` rows of the store together with every one of ``drawn``."""
    extended = extend(views, drawn)
    rows = moved(stored, extended)
    for v, place in enumerate(extended.drawn):
        row = np.flatnonzero(place >= 0)
        rows[drawn.player[place[row]], v, drawn.frame[place[row]]] = row
    return extended, rows


def together(first: Rows, second: Rows) -> Rows:
    """``first`` and, where it is empty, what ``second`` has and nobody in ``first``."""
    taken = ((second[:, None] == first) & (second[:, None] >= 0)).any(1)
    result: Rows = np.where(first >= 0, first, np.where(taken, -1, second))
    return result


def complete(
    views: Views,
    chosen: Rows,
    matched: Rows,
    drawn: Drawn,
    shift: Rows,
    names: handedness.Rule,
    rule: FillRule = RULE,
) -> Filled:
    """``chosen`` [player,view,own frame] of each camera alone, with the additions.

    ``matched`` are the rows of the match of the views. A drawn skeleton whose shoulders
    or hips the pose model did not see is no candidate. What does not fit the other
    views is taken out again, so that no later step can read it.
    """
    stored = together(chosen, matched)
    source = np.full(chosen.shape, Source.NONE, np.int8)
    source[stored >= 0] = Source.MATCHED
    source[chosen >= 0] = Source.DETECTED
    seen = (drawn.keypoints[:, handedness.TORSO, 2] >= names.min_score).all(1)
    given = drawn.take(seen & (stored[drawn.at] < 0))
    source[given.at] = Source.DRAWN
    extended, rows = _placed(views, stored, given)
    compared = handedness.on_reference_frames(rows, shift)
    added = handedness.on_reference_frames(source.astype(np.int64), shift) > 0
    for player, row in enumerate(compared):
        points, present = handedness.torsos(extended.views, row, names)
        worst = handedness.decide(views.cameras, points, present, names).worst
        told = present.sum(0) >= handedness.VIEWS
        view, frame = np.nonzero(added[player] & told & (worst > rule.agree))
        source[player, view, frame + shift[view, frame]] = Source.NONE
    stored = np.where(np.isin(source, (Source.DETECTED, Source.MATCHED)), stored, -1)
    kept = given.take(source[given.at] == Source.DRAWN)
    return Filled(*_placed(views, stored, kept), source)


def origin(rows: Rows, filled: Filled) -> tuple[Rows, Rows, NDArray[np.int8]]:
    """What the 3D read, [player,view,own frame] each.

    ``rows`` are those of the last match, in ``filled.extended.views``. Returns the row
    of the store, the place in the fills file (-1 elsewhere in both) and the
    :class:`Source`. ``MATCHED`` is a detection that only the match had found.
    """
    stored, place = np.full_like(rows, -1), np.full_like(rows, -1)
    extended = filled.extended
    for v in range(rows.shape[1]):
        found = rows[:, v] >= 0
        stored[:, v][found] = extended.detected[v][rows[:, v][found]]
        # The last place of ``index`` stands for no drawn skeleton.
        index = np.r_[extended.index, -1]
        place[:, v][found] = index[extended.drawn[v][rows[:, v][found]]]
    kind = np.full(rows.shape, Source.NONE, np.int8)
    kind[stored >= 0] = Source.DETECTED
    kind[(stored >= 0) & (filled.source == Source.MATCHED)] = Source.MATCHED
    kind[place >= 0] = Source.DRAWN
    return stored, place, kind
