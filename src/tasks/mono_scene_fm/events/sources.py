"""The shots, bounces and net contacts that were recorded for every clip of the study.

Nobody confirmed a list of contacts by hand. They come from two places:

- ``ai``: an AI looked at the videos (match_001, 002, 003, 007 and the later clips of 006)
- ``computed``: from the kinks of the 3D ball (match_004, 005 and the first clips of 006).
  Whatever is fitted to the 3D ball may not be checked against these.

Frames are frames of cam0 as filmed. The sides are those of cam0 too: an annotator chose
the camera that ``near`` and ``far`` refer to, and it often stood at the other end.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias

from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.tennis_scene.ball_events.annotation import (
    BallEventAnnotation,
    UnlabelableInterval,
)
from src.tennis_scene.match_pipeline.ai_annotation import read_document
from src.tennis_scene.match_pipeline.annotation_import import ImportedClip

from ..allmatch.inputs import AllMatchInputs
from ..features.inputs import Row

FPS = 60000 / 1001
Kind: TypeAlias = Literal["shot", "bounce", "net"]
KINDS: tuple[Kind, ...] = ("shot", "bounce", "net")
Side: TypeAlias = Literal["near", "far"]
Source: TypeAlias = Literal["ai", "computed"]
Span: TypeAlias = tuple[int, int]  # first and last frame of cam0
OTHER: dict[Side, Side] = {"near": "far", "far": "near"}
# Where the contacts of a version of the inventory are.
IMPORTED = ("002", "003", "006b", "007")
COMPUTED = ("004", "005", "006")


@dataclass(frozen=True)
class Contact:
    id: str
    kind: Kind
    frame: int
    source: Source
    certain: bool  # as the source says. A computed one is certain without a doubt
    # Computed: the frames around it at which the ball was seen. None: it was not.
    half_width: float | None
    in_play: bool
    side: Side | None = None  # of the hitter
    subtype: str | None = None


@dataclass(frozen=True)
class ClipRecord:
    clip: str
    match: str
    split: str
    frames: int
    players_per_side: int
    source: Source
    contacts: tuple[Contact, ...]
    play: tuple[Span, ...]  # from the release of the toss to the last contact
    unlabelable: tuple[Span, ...]

    def inside(self) -> list[Contact]:
        """The contacts of the ball in play."""
        return [
            c
            for c in self.contacts
            if c.in_play and any(a <= c.frame <= b for a, b in self.play)
        ]


def _spans(intervals: Sequence[UnlabelableInterval]) -> tuple[Span, ...]:
    return tuple((u.start, u.end) for u in intervals)


def of_match001(path: Path) -> tuple[list[Contact], tuple[Span, ...]]:
    doc: BallEventAnnotation = read_document(
        path.read_bytes(), BallEventAnnotation, path.name
    )
    if doc.player_hint_camera != "cam0":
        raise ValueError(f"{path}: expected sides as seen from cam0")
    found = [
        Contact(
            e.id,
            e.kind,
            e.frame,
            "ai",
            e.status == "certain",
            e.frame_uncertainty,
            True,
            e.player_hint,
            e.subtype,
        )
        for e in doc.events
        if e.kind != "unknown"
    ]
    if len(found) != len(doc.events):
        raise ValueError(f"{path}: a contact of an unknown kind")
    return found, _spans(doc.unlabelable)


def of_import(
    path: Path, turned: Callable[[str], bool]
) -> tuple[list[Contact], tuple[Span, ...]]:
    """``turned`` tells if a camera stands at the other end than cam0."""
    doc: ImportedClip = read_document(path.read_bytes(), ImportedClip, path.name)
    note = doc.annotation
    swap = turned(note.reference_camera)
    found = []
    for e in note.events:
        if e.kind == "unknown":
            raise ValueError(f"{path}: a contact of an unknown kind")
        side = e.player_hint
        found.append(
            Contact(
                e.id,
                e.kind,
                e.frame,
                "ai",
                e.status == "certain",
                e.frame_uncertainty,
                e.in_point,
                OTHER[side] if side is not None and swap else side,
                e.subtype,
            )
        )
    return found, _spans(note.unlabelable)


def of_ball(events: Sequence[Mapping[str, Any]]) -> list[Contact]:
    """The confirmed version of ``multiview.propose``. cam0 is on the side of y < 0."""
    found = []
    for e in events:
        seen, position = e["seen_between"], e["position_m"]
        side: Side | None = None
        if e["kind"] == "shot":
            side = "near" if position[1] < 0 else "far"
        found.append(
            Contact(
                e["id"],
                e["kind"],
                e["frame"],
                "computed",
                not e["doubts"],
                None if seen is None else (seen[1] - seen[0]) / 2,
                e["in_point"],
                side,
                e["subtype"],
            )
        )
    return found


class RecordedContacts:
    """``lock`` is the input lock of the adopted labels. It pins the contacts and plays.

    ``match001`` holds the annotations of match_001, ``imports`` one directory per match.
    Only clips of ``inputs`` are opened, so the test clips of match_001 stay closed.
    """

    def __init__(
        self, inputs: AllMatchInputs, lock: FileRef, match001: Path, imports: Path
    ):
        self.inputs, self.match001, self.imports = inputs, match001, imports
        pinned = lock.read_json()
        self.pins = {k: pinned[k]["sha256"] for k in ("inventory", "intervals")}
        inventory, intervals = (
            FileRef(Path(pinned[k]["path"]), pinned[k]["sha256"]).read_json()
            for k in ("inventory", "intervals")
        )
        self.listed: dict[str, Row] = {r["id"]: r for r in inventory["clips"]}
        self.play: dict[str, list[Span]] = {}
        for rally in intervals["rallies"]:
            first, last = rally["safe_inclusive"]
            self.play.setdefault(rally["clip"], []).append((first, last))
        self.rows = {r["clip"]: r for r in inputs.rows if r["camera"] == "cam0"}

    def _turned(self, clip: str) -> Callable[[str], bool]:
        rows = {r["camera"]: r for r in self.inputs.rows if r["clip"] == clip}
        return lambda camera: bool(self.inputs.read(rows[camera])["half_turn"])

    def read(self, clip: str) -> ClipRecord:
        row, listed = self.rows[clip], self.listed[clip]
        version, name = listed["source_version"], listed["clip"]
        unlabelable: tuple[Span, ...] = ()
        if version == "001":
            contacts, unlabelable = of_match001(self.match001 / f"{name}.json")
        elif version in IMPORTED:
            path = self.imports / row["match"] / f"{name}.json"
            contacts, unlabelable = of_import(path, self._turned(clip))
        elif version in COMPUTED:
            contacts = of_ball(listed["events"])
        else:
            raise ValueError(f"{clip}: no contacts for version {version}")
        record = ClipRecord(
            clip,
            row["match"],
            row["split"],
            row["num_frames"],
            row["players_per_side"],
            "computed" if version in COMPUTED else "ai",
            tuple(sorted(contacts, key=lambda c: (c.frame, c.kind))),
            tuple(sorted(self.play[clip])),
            unlabelable,
        )
        # The plays end at these contacts, so both have to be from the same list. A ball
        # left over from a fault can bounce next to the one in play: it is ignored.
        pinned = {
            (e["frame"], e["kind"])
            for e in listed["events"]
            if e["in_point"]
            and not e.get("ignored", False)
            and any(a <= e["frame"] <= b for a, b in record.play)
        }
        if {(c.frame, c.kind) for c in record.inside()} != pinned:
            raise ValueError(f"{clip}: other contacts than the adopted labels used")
        return record

    def all(self) -> list[ClipRecord]:
        return [self.read(clip) for clip in self.rows]
