"""Shots and bounces of the scored clips, for the ball error near them.

The adopted labels do not hold them, so they come from the three places that do. All are
frames of cam0. No model and no post2 reads them. They were found in different ways, so
the sets are not to be compared with each other near a contact:

- match_001: the annotation that E033 is scored with
- the first clips of match_006 (video_002): computed from the 3D ball path
- the added clips of match_006: an AI annotation of the videos
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..ball.audit import TEACHER
from ..features.inputs import Row
from ..generate_dataset.inputs import Arrays
from ..multiview.recorded_clips import RECORD, imported
from .inputs import RECORDINGS, AllMatchInputs, recording_of

VERSION = "allmatch-contacts-v1"
KINDS = ("shot", "bounce", "net")
Found = tuple[str, list[tuple[float, str]]]  # the source, then frame and kind


def of_match001(teacher: Path, rows: Sequence[Row]) -> dict[str, Found]:
    """``teacher`` is the reviewed one, whose contacts both common teachers copy."""
    doc = FileRef(teacher / "manifest.json", TEACHER).read_json()
    records = {(r["clip"], r["camera"]): r for r in doc["examples"]}
    result: dict[str, Found] = {}
    for row in rows:
        clip = row["clip"].removeprefix("match_001-")
        record = records[clip, row["camera"]]
        path = FileRef(teacher / record["file"], record["sha256"]).verify()
        with np.load(path, allow_pickle=False) as z:
            frames, kinds = z["event_frame"].tolist(), z["event_kind"].tolist()
        found = "annotation", list(zip(map(float, frames), kinds, strict=True))
        if result.setdefault(row["clip"], found) != found:
            raise ValueError(f"{row['clip']}: other contacts in {row['camera']}")
    return result


def of_recordings(events: Path, rows: Sequence[Row]) -> dict[str, Found]:
    """``events`` is the confirmed version of the first clips of the three cameras."""
    doc = FileRef(
        events / "manifest.json", file_sha256(events / "manifest.json")
    ).read_json()
    if doc["status"] != "confirmed" or doc["time_base"] != "cam0":
        raise ValueError(f"{events}: expected confirmed contacts in frames of cam0")
    clips = FileRef(events / "events.json", doc["files"]["events.json"]).read_json()
    return {
        clip: (
            "computed from the 3D ball",
            [
                (float(e["frame"]), e["kind"])
                for e in clips["/".join(clip.split("-", 1))]
            ],
        )
        for clip in {r["clip"] for r in rows}
    }


def of_added(record: Path, rows: Sequence[Row]) -> dict[str, Found]:
    """``record`` holds the annotated balls of the clips that were added later."""
    doc = FileRef(record / RECORD, file_sha256(record / RECORD)).read_json()
    clips = {f"{doc['match']}-{r['clip']}": r for r in doc["clips"]}
    result: dict[str, Found] = {}
    for row in rows:
        own = clips[row["clip"]]
        media = {v["sha256"] for v in own["videos"]}
        if row["media_sha256"] not in media or own["frames"] < row["num_frames"]:
            raise ValueError(f"{row['file']}: contacts of another video")
        path = FileRef(record / own["ball"], own["ball_sha256"]).verify()
        events = imported(path).annotation.events
        result[row["clip"]] = (
            "AI annotation",
            sorted((float(e.frame), str(e.kind)) for e in events),
        )
    return result


def build(
    source: AllMatchInputs, teacher: Path, events: Path, record: Path, output: Path
) -> Row:
    val = [r for r in source.rows if r["split"] == "val"]
    first = [r for r in val if r["match"] == "match_001"]
    named = [r for r in val if recording_of(r["clip"]) in RECORDINGS]
    added = [r for r in val if r not in first and r not in named]
    clips = {
        **of_match001(teacher, first),
        **of_recordings(events, named),
        **of_added(record, added),
    }
    if any(kind not in KINDS for _, found in clips.values() for _, kind in found):
        raise ValueError(f"Expected {KINDS}")
    doc = dict(
        schema_version=1,
        version=VERSION,
        inputs_sha256=source.manifest_sha,
        sources=dict(
            match_001=TEACHER,
            first=file_sha256(events / "manifest.json"),
            added=file_sha256(record / RECORD),
        ),
        clips={c: dict(source=s, contacts=e) for c, (s, e) in sorted(clips.items())},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    save_json(doc, output)
    return {
        name: {
            kind: sum(k == kind for c in chosen for _, k in clips[c][1])
            for kind in KINDS
        }
        for name, chosen in (
            ("match_001", {r["clip"] for r in first}),
            ("first clips of match_006", {r["clip"] for r in named}),
            ("added clips of match_006", {r["clip"] for r in added}),
        )
    }


class Contacts:
    def __init__(self, path: Path, source: AllMatchInputs):
        self.sha256 = str(file_sha256(path))
        doc = FileRef(path, self.sha256).read_json()
        scored = {r["clip"] for r in source.rows if r["split"] == "val"}
        if (
            doc["schema_version"] != 1
            or doc["version"] != VERSION
            or doc["inputs_sha256"] != source.manifest_sha
            or doc["clips"].keys() != scored
        ):
            raise ValueError(f"{path}: not the contacts of the scored clips")
        self.clips: dict[str, Row] = doc["clips"]

    def arrays(self, clip: str) -> Arrays:
        """As in the teachers of match_001."""
        found = self.clips[clip]["contacts"]
        return dict(
            event_frame=np.array([frame for frame, _ in found], np.float64),
            event_kind=np.array([kind for _, kind in found], "<U6"),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--match001", type=Path, required=True, help="reviewed teacher")
    parser.add_argument("--events", type=Path, required=True, help="of video_002")
    parser.add_argument("--record", type=Path, required=True, help="the added clips")
    parser.add_argument("--output", type=Path, required=True, help="a JSON file")
    args = parser.parse_args()
    print(
        build(
            AllMatchInputs(args.inputs),
            args.match001,
            args.events,
            args.record,
            args.output,
        )
    )


if __name__ == "__main__":
    main()
