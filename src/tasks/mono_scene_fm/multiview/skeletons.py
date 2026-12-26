"""Single-view 2D skeletons of the two players, in the slots of the scene models.

Tracking, side and slot rules are those of the match_001 version, with at most one
player per side. Only the joining of tracks differs: these cameras are too low to
measure travel on the ground, so it is measured in the image.
Only one camera is read. No triangulated identity enters.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import Arrays
from ..models.transformer import PlayerSlots
from ..skeleton.build import observe
from ..skeleton.slots import rule
from ..skeleton.store import Skeleton, checked
from ..skeleton.tracks import View
from .inputs import MeijiInputs

VERSION = "meiji3-single-view-pose-v2"
RULES = dict(rule("image"), per_side=1)


def index_of(stores: Path, clip: str) -> FileRef:
    path = stores / clip / "scene.json"
    return FileRef(path, file_sha256(path))


def view_of(index: FileRef, row: Row) -> View:
    videos = index.read_json()["source"]["videos"]
    hashes = {v["camera_id"]: v["sha256"] for v in videos}
    if hashes[row["camera"]] != row["media_sha256"]:
        raise ValueError(f"{row['file']}: observations of another video")
    return View(
        index, row["camera"], dict(video=row["media_sha256"], input=row["sha256"])
    )


def build(
    source: MeijiInputs,
    rows: Sequence[Row],
    stores: Path,
    checkpoint: Path,
    output: Path,
) -> str:
    examples, undetected = [], []
    with publish(output) as pending:
        for row in rows:
            view = view_of(index_of(stores, row["clip"]), row)
            arrays, choices = observe(
                view, source.read(row), checkpoint, per_side=1, joining="image"
            )
            path = pending / row["file"]
            np.savez_compressed(path, **arrays)
            for side in choices["undetected_sides"]:
                undetected.append(f"{row['clip']}-{row['camera']}/{side}")
            examples.append(
                dict(
                    file=path.name,
                    sha256=file_sha256(path),
                    choices=choices,
                    source_sha256=view.hashes,
                )
            )
        save_json(
            dict(
                schema_version=1,
                version=VERSION,
                rules=RULES,
                inputs_sha256=source.manifest_sha,
                # The input assumes the left slot there. Look before scoring.
                undetected_sides=undetected,
                examples=examples,
            ),
            pending / "manifest.json",
        )
        result = str(file_sha256(pending / "manifest.json"))
    print(f"undetected sides: {len(undetected)} of {2 * len(rows)}", *undetected)
    return result


def by_player(rows: np.ndarray, half_turn: bool) -> np.ndarray:
    """[time,slot] -> [player,time]. Player 0 stands on the negative side of the court.

    One slot per side is filled, the other holds -1.
    """
    sides: np.ndarray = np.stack([rows[:, :2].max(1), rows[:, 2:].max(1)])
    return sides[::-1] if half_turn else sides


class MeijiSkeletons:
    def __init__(self, source: MeijiInputs, directory: Path, digest: str):
        self.directory, self.sha256 = directory, digest
        doc = FileRef(directory / "manifest.json", digest).read_json()
        if (
            doc["schema_version"] != 1
            or doc["version"] != VERSION
            or doc["rules"] != RULES
            or doc["inputs_sha256"] != source.manifest_sha
        ):
            raise ValueError("Incompatible Meiji skeletons")
        self.records = {r["file"]: r for r in doc["examples"]}
        self.undetected: list[str] = doc["undetected_sides"]

    def arrays(self, row: Row, table: Arrays) -> Arrays:
        record = self.records[row["file"]]
        path = FileRef(self.directory / row["file"], record["sha256"]).verify()
        with np.load(path, allow_pickle=False) as z:
            data = dict(z)
        slots = data["player_slots"]
        if (
            record["source_sha256"]["input"] != row["sha256"]
            or not np.array_equal(data["frame"], table["frame"])
            or slots.shape != (4,)
            or slots.dtype != bool
            or slots[:2].sum() != 1
            or slots[2:].sum() != 1
            or data["valid"][:, ~slots].any()
        ):
            raise ValueError(f"{row['file']}: invalid players or timetable")
        return data

    def read(self, row: Row, table: Arrays) -> tuple[Skeleton, PlayerSlots]:
        data = self.arrays(row, table)
        pose = checked(table, data["uv"], data["score"], data["valid"])
        return pose, cast(PlayerSlots, tuple(data["player_slots"].tolist()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "stores", "aflink", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    source = MeijiInputs(args.inputs)
    rows = source.trial() if args.trial else source.rows
    print(build(source, rows, args.stores, args.aflink, args.output))


if __name__ == "__main__":
    main()
