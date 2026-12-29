"""What an AI read from the videos, as it was kept: which contact, when, and by whom.

``looks`` holds the judgements that were made blind (see ``looks.py``) and four short lists
that were written when these had been compared with the records:

- ``settled.jsonl``: contacts for which the record and the look disagreed or that both
  lacked, looked at again. ``id`` names a recorded contact, null adds one.
  ``none`` without an ``id`` is a place that was looked at because of the 3D ball.
- ``strokes.jsonl``: strokes that do not follow from the contact before
- ``players.jsonl``: the hand that holds the racket, by match or by player of a clip
- ``spans.jsonl``: stretches that the annotator could not judge and that hide nothing
  (``other_ball``: only a ball out of play was lost, ``seen``: a look found the contact).
  ``end``: for the play until ``first``, the ``last`` frame at which nothing is missing,
  where the ball could not be followed for six more frames
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from src.tennis_scene.analytics.ingest.input_files import file_sha256

from ..features.inputs import Row
from .looks import task_of
from .sheets import letters, shown

FILES = (
    "tasks.json",
    "judged.jsonl",
    "judged-2.jsonl",
    "settled.jsonl",
    "strokes.jsonl",
    "players.jsonl",
    "spans.jsonl",
)
PLAYERS = 4  # letters are drawn for all four, also where one of them is not seen


@dataclass(frozen=True)
class Hit:
    tag: str
    player: int | None  # in the numbers of the adopted 3D
    hand: str


class Readings:
    def __init__(self, looks: Path):
        self.looks = looks
        self.sha256 = {name: file_sha256(looks / name) for name in FILES}
        tasks = json.loads((looks / "tasks.json").read_text())
        judged: dict[str, Row] = {}
        for name in ("judged.jsonl", "judged-2.jsonl"):
            judged |= {row["tag"]: row for row in self._lines(name)}
        asked = [*tasks["moments"], *tasks["hitters"]]
        if judged.keys() != {row["tag"] for row in asked}:
            raise ValueError(f"{looks}: not every task is judged once")
        # By clip and recorded contact, or by clip where the 3D ball only has a kink.
        self.moments: dict[tuple[str, str], Row] = {}
        self.kinks: dict[str, list[Row]] = {}
        for row in tasks["moments"]:
            found = judged[row["tag"]] | dict(
                why=row["why"], at=row["frame"], seen_until=shown(task_of(row)) + 7
            )
            if row["id"] is None:
                self.kinks.setdefault(row["clip"], []).append(found)
            elif (row["clip"], row["id"]) in self.moments:
                raise ValueError(f"{row['clip']}: two looks at {row['id']}")
            else:
                self.moments[row["clip"], row["id"]] = found
        self.hits: dict[tuple[str, str], Hit] = {}
        for row in tasks["hitters"]:
            read, player = judged[row["tag"]], None
            if read["letter"] != "unsure":
                order = letters(row["tag"] + row["clip"], PLAYERS)
                player = order.index(read["letter"])
            self.hits[row["clip"], row["id"]] = Hit(row["tag"], player, read["hand"])

    def _lines(self, name: str) -> list[Row]:
        return [json.loads(x) for x in (self.looks / name).read_text().splitlines()]

    def _by_clip(self, name: str) -> dict[str, list[Row]]:
        found: dict[str, list[Row]] = {}
        for row in self._lines(name):
            found.setdefault(row["clip"], []).append(row)
        return found

    @cached_property
    def settled(self) -> dict[str, list[Row]]:
        return self._by_clip("settled.jsonl")

    @cached_property
    def spans(self) -> dict[str, list[Row]]:
        return self._by_clip("spans.jsonl")

    @cached_property
    def strokes(self) -> dict[tuple[str, float], str]:
        rows = self._lines("strokes.jsonl")
        return {(r["clip"], r["frame"]): r["stroke"] for r in rows}

    @cached_property
    def _holds(self) -> dict[tuple[str, str | None, int | None], str]:
        rows = self._lines("players.jsonl")
        return {(r["match"], r["clip"], r["player"]): r["hand"] for r in rows}

    def racket_hand(self, match: str, clip: str, player: int) -> str | None:
        """The hand of the player: from another shot in the clip, or from the lists."""
        shots = {
            hit.hand
            for (name, _), hit in self.hits.items()
            if name == clip and hit.player == player and hit.hand in ("left", "right")
        }
        for key in ((match, clip, player), (match, None, None)):
            if (hand := self._holds.get(key)) is not None:
                shots.add(hand)
        if len(shots) > 1:
            raise ValueError(f"{clip}: player {player} holds the racket in both hands")
        return next(iter(shots), None)
