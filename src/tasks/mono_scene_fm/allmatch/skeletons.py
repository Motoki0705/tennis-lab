"""Single-view 2D skeletons of all matches, in the player slots of the scene models.

The rules are those of the two versions before: match_001 joins tracks on the ground,
the three-camera matches in the image, with one player per side in singles. match_002 and
match_003 have the four places and the format of match_001, and follow it. Only the
camera differs for match_001: the slots are assigned again with its new calibration.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..features.inputs import Row, VideoInputs
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import Arrays
from ..models.transformer import PlayerSlots
from ..multiview.skeletons import index_of, view_of
from ..skeleton.build import observe
from ..skeleton.slots import Joining, rule
from ..skeleton.store import Skeleton, checked
from ..skeleton.tracks import View
from .inputs import PLAYERS_PER_SIDE, AllMatchInputs, recording_of

VERSION = "allmatch-single-view-pose-v1"
JOINING: dict[str, Joining] = {
    "match_001": "ground",
    "match_002": "ground",
    "match_003": "ground",
    "match_004": "image",
    "match_005": "image",
    "match_006": "image",
    "match_007": "image",
}
RULES = {
    match: dict(rule(joining), per_side=PLAYERS_PER_SIDE[match])
    for match, joining in JOINING.items()
}


def observations(row: Row, match001: VideoInputs, stores: Sequence[Path]) -> View:
    """What was detected in this one video. Each clip is in exactly one store."""
    if row["match"] == "match_001":
        old = {(f"match_001-{r['clip']}", r["camera"]): r for r in match001.rows}
        view = View.of_match(
            match001, dict(old[row["clip"], row["camera"]], sha256=row["sha256"])
        )
        if view.hashes["video"] != row["media_sha256"]:
            raise ValueError(f"{row['file']}: observations of another video")
        return view
    found = [store for store in stores if (store / row["clip"] / "scene.json").exists()]
    if len(found) != 1:
        raise ValueError(f"{row['clip']}: observed in {len(found)} stores, expected 1")
    return view_of(index_of(found[0], row["clip"]), row)


def build(
    source: AllMatchInputs,
    rows: Sequence[Row],
    match001: VideoInputs,
    stores: Sequence[Path],
    checkpoint: Path,
    output: Path,
) -> str:
    """``rows`` may be some recordings, to look at. Training needs all of them."""
    examples, undetected = [], []
    with publish(output) as pending:
        for row in rows:
            view = observations(row, match001, stores)
            arrays, choices = observe(
                view,
                source.read(row),
                checkpoint,
                per_side=row["players_per_side"],
                joining=JOINING[row["match"]],
            )
            path = pending / row["file"]
            np.savez_compressed(path, **arrays)
            for side in choices.get("undetected_sides", ()):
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
                recordings=sorted({recording_of(r["clip"]) for r in rows}),
                # Singles: the input assumes the left slot there. Look before scoring.
                undetected_sides=undetected,
                examples=examples,
            ),
            pending / "manifest.json",
        )
    print(f"{len(rows)} views, undetected sides: {len(undetected)}", *undetected)
    return str(file_sha256(output / "manifest.json"))


class AllMatchSkeletons:
    def __init__(self, source: AllMatchInputs, directory: Path):
        self.directory = directory.resolve(strict=True)
        self.sha256 = str(file_sha256(self.directory / "manifest.json"))
        doc = FileRef(self.directory / "manifest.json", self.sha256).read_json()
        if (
            doc["schema_version"] != 1
            or doc["version"] != VERSION
            or doc["rules"] != RULES
            or doc["inputs_sha256"] != source.manifest_sha
        ):
            raise ValueError(f"{directory}: not the skeletons of these inputs")
        self.records: dict[str, Row] = {r["file"]: r for r in doc["examples"]}
        self.undetected: list[str] = doc["undetected_sides"]

    def arrays(self, row: Row, table: Arrays) -> Arrays:
        record = self.records[row["file"]]
        path = FileRef(self.directory / row["file"], record["sha256"]).verify()
        with np.load(path, allow_pickle=False) as z:
            data = dict(z)
        slots, count = data["player_slots"], row["players_per_side"]
        if (
            record["source_sha256"]["input"] != row["sha256"]
            or record["source_sha256"]["video"] != row["media_sha256"]
            or not np.array_equal(data["frame"], table["frame"])
            or slots.shape != (4,)
            or slots.dtype != bool
            or slots[:2].sum() != count
            or slots[2:].sum() != count
            or data["valid"][:, ~slots].any()
        ):
            raise ValueError(f"{row['file']}: invalid players or timetable")
        return data


def pose_of(data: Arrays, table: Arrays) -> tuple[Skeleton, PlayerSlots]:
    """An empty slot is no player. An occupied one without joints was not detected."""
    pose = checked(table, data["uv"], data["score"], data["valid"])
    return pose, cast(PlayerSlots, tuple(data["player_slots"].tolist()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"), help="match_001")
    parser.add_argument("--stores", type=Path, nargs="*", default=[])
    parser.add_argument("--aflink", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", nargs="+", help="recordings or clips, for a look")
    args = parser.parse_args()
    source = AllMatchInputs(args.inputs)
    rows = source.rows if args.only is None else source.select(args.only)
    print(
        build(
            source,
            rows,
            VideoInputs(args.data),
            args.stores,
            args.aflink,
            args.output.resolve(),
        )
    )


if __name__ == "__main__":
    main()
