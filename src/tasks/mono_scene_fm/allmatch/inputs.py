"""One row per clip and camera of match_001 to match_007, for single-view inputs only.

The tables are the files of the adopted teacher version. Its manifest is not used past
``build``: it also holds counts and player orders that come from several cameras. A row
here names one video, its timetable with the camera, and the format of the match.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..features.inputs import Row, decode_video
from ..generate_dataset.dataset import example_name, load_input, publish
from ..generate_dataset.inputs import Arrays, display_pts, timetable

VERSION = "allmatch-fm-v1"
MANIFEST_SHA = "7c87e1d4eece469a1c38ad832bdc4f3b67cd6149e8eedaa394f62a3d6fa61f45"
ADOPTED_SHA = "4c77b757e370a40ff04291c2973183a3b84f54870649e1922c0d2a70e0f9c1c3"
# The first three matches of the three cameras keep the names of their recordings.
RECORDINGS = {
    "video_000": "match_004",
    "video_001": "match_005",
    "video_002": "match_006",
}
# Doubles or singles. Known before a rally, like the court. No camera decides it.
PLAYERS_PER_SIDE = {
    "match_001": 2,
    "match_002": 2,
    "match_003": 2,
    "match_004": 1,
    "match_005": 1,
    "match_006": 1,
    "match_007": 1,
}
# Rows of the adopted version by role. match_008 is practice and stays out.
ROLES = dict(train=640, val=44, val_match=111)
SPLITS = dict(train="train", val="val", val_match="val")
# Everything of an adopted row that enters a row here.
KEPT = ("clip", "camera", "file", "frames", "num_frames", "media_sha256")
TABLE = {
    "k",
    "seconds",
    "frame",
    "pts",
    "num_frames",
    "patch_center_s",
    "K",
    "R",
    "t",
    "camera_side",
    "half_turn",
}
# The clips without video features and without the ball of the scene models' detector.
NEW = ("match_002", "match_003", "match_006", "match_007")
PART = re.compile(r"(match_\d{3})(?:-([1-9])of([2-9]))?")


def recording_of(clip: str) -> str:
    return clip.split("-")[0]


def match_of(clip: str) -> str:
    name = recording_of(clip)
    return RECORDINGS.get(name, name)


def occupied(row: Row) -> tuple[bool, bool, bool, bool]:
    """Near players in slots 0 and 1, far ones in 2 and 3. Singles leave 1 and 3 empty."""
    second = row["players_per_side"] == 2
    return True, second, True, second


def media(row: Row) -> str:
    return f"media/{row['clip']}/{row['camera']}.mp4"


def row_sha(row: Row) -> str:
    text = json.dumps(row, sort_keys=True, ensure_ascii=False)
    return sha256(text.encode()).hexdigest()


def convert(adopted: Row) -> Row:
    """The single-view facts of one adopted row."""
    match = match_of(adopted["clip"])
    row = {name: adopted[name] for name in KEPT}
    return dict(
        row,
        match=match,
        split=SPLITS[adopted["role"]],
        players_per_side=PLAYERS_PER_SIDE[match],
        media=media(row),
        sha256=adopted["input"]["sha256"],
    )


def check_table(row: Row, table: Arrays) -> None:
    """The arrays of a video and its camera, and nothing else."""
    if (
        set(table) != TABLE
        or len(table["k"]) != row["frames"]
        or table["num_frames"] != row["num_frames"]
    ):
        raise ValueError(f"{row['file']}: not a table of one view")


def of_part(rows: Iterable[Row], part: str) -> list[Row]:
    """``match_003`` or ``match_003-2of4``: whole clips, in order, of similar length."""
    found = PART.fullmatch(part)
    if found is None or found[1] not in NEW:
        raise ValueError(f"Expected one of {NEW}, or a share of it such as -1of2")
    chosen = [r for r in rows if r["clip"].startswith(f"{found[1]}-")]
    if found[2] is not None:
        index, count = int(found[2]) - 1, int(found[3])
        length: dict[str, int] = {}
        for row in chosen:
            length[row["clip"]] = length.get(row["clip"], 0) + row["num_frames"]
        middle = np.cumsum(list(length.values())) - np.array(list(length.values())) / 2
        share = (middle * count / sum(length.values())).astype(int)
        kept = {c for c, s in zip(length, share, strict=True) if s == index}
        chosen = [r for r in chosen if r["clip"] in kept]
    if not chosen:
        raise ValueError(f"{part}: no clips")
    return chosen


class AllMatchInputs:
    """The reading interface of VideoInputs. ``videos`` is needed only to decode."""

    def __init__(
        self,
        directory: Path,
        videos: Path | None = None,
        *,
        part: str | None = None,
        digest: str = MANIFEST_SHA,
        threads: int = 1,
    ):
        self.directory = directory.resolve(strict=True)
        self.videos, self.threads = videos, threads
        self.manifest_sha = digest
        manifest = FileRef(self.directory / "manifest.json", digest).read_json()
        self.rows: list[Row] = manifest["examples"]
        if manifest["schema_version"] != 1 or manifest["version"] != VERSION:
            raise ValueError("Incompatible inputs of all matches")
        if part is not None:
            self.rows = of_part(self.rows, part)

    def select(self, names: Iterable[str]) -> list[Row]:
        """The rows of recordings (``video_000``) or clips, in the order of the inputs."""
        names = set(names)
        found = [r for r in self.rows if {r["clip"], recording_of(r["clip"])} & names]
        known = {r["clip"] for r in found} | {recording_of(r["clip"]) for r in found}
        if not names or names - known:
            raise ValueError(
                f"{sorted(names - known)}: not for training or scoring here. match_008 "
                "is practice, and the test clips of match_001 stay closed"
            )
        return found

    def require(self, files: Iterable[str], what: str) -> None:
        """Every view, in this order. Anything less stops before the first update."""
        expected, files = [r["file"] for r in self.rows], list(files)
        missing = [name for name in expected if name not in set(files)]
        if missing:
            raise ValueError(
                f"{what}: {len(missing)} of {len(expected)} views are missing, "
                f"first {missing[0]}"
            )
        if files != expected:
            raise ValueError(f"{what}: other views, or another order")

    def video(self, row: Row) -> FileRef:
        if self.videos is None:
            raise ValueError("Decoding requires the videos")
        return FileRef(self.videos / row["media"], row["media_sha256"])

    def read(self, row: Row) -> Arrays:
        return load_input(self.directory, row)

    def decode(self, row: Row, table: Arrays) -> NDArray[np.uint8]:
        return decode_video(self.video(row).verify(), row, table, self.threads)


def build(adopted: Path, output: Path, digest: str = ADOPTED_SHA) -> str:
    """``adopted`` is the inputs directory of the teacher version. It is only read."""
    source = FileRef(adopted / "manifest.json", digest).read_json()
    rows = [r for r in source["examples"] if r["role"] in ROLES]
    if {k: sum(r["role"] == k for r in rows) for k in ROLES} != ROLES:
        raise ValueError(f"Expected {ROLES} adopted views")
    examples = []
    output = output.resolve()
    with publish(output) as pending:
        for old in rows:
            row = convert(old)
            path = FileRef(adopted / old["file"], row["sha256"]).verify()
            copyfile(path, pending / row["file"])
            table = load_input(pending, row)
            check_table(row, table)
            again = timetable(display_pts(Path(old["media"]), row["num_frames"]))
            if any(not np.array_equal(table[k], v) for k, v in again.items()):
                raise ValueError(f"{row['file']}: the table belongs to another video")
            examples.append(row)
        if [r["file"] for r in examples] != [
            example_name(r["clip"], r["camera"]) for r in examples
        ] or len({r["file"] for r in examples}) != len(examples):
            raise ValueError("Every view needs its own name")
        save_json(
            dict(
                schema_version=1,
                version=VERSION,
                # Which adopted row a view was, without its contents.
                adopted=dict(
                    manifest_sha256=digest,
                    rows={r["file"]: row_sha(r) for r in rows},
                ),
                examples=examples,
            ),
            pending / "manifest.json",
        )
    return str(file_sha256(output / "manifest.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adopted", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.adopted, args.output))


if __name__ == "__main__":
    main()
