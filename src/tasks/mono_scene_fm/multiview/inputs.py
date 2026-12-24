"""One example per clip and camera, read like the match and Web inputs.

Every table comes from a single lens-free video and its shared calibration. The 2D
skeletons, ball points and teachers are separate versions beside this one.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

from ..features.inputs import Row, decode_video
from ..generate_dataset.dataset import example_name, load_input, publish
from ..generate_dataset.inputs import Arrays, calibration, display_pts, timetable
from .rectify import EXCLUDED
from .rectify import VERSION as VIDEOS
from .source import CAMERAS, CLIPS

VERSION = "meiji3-fm-v1"
FEATURES = "meiji3-vjepa21-g-v1"
MANIFEST_SHA = "f4a230fd0c5b156816c8046398c095e7406ba7c9667a9a52192607c0f6fbf6dc"
# One short clip per recording: the trial before all clips.
TRIAL = ("video_000-clip_009", "video_001-clip_006", "video_002-clip_011")
EXAMPLES = (CLIPS - len(EXCLUDED)) * len(CAMERAS)


class MeijiInputs:
    """Same reading interface as VideoInputs. ``videos`` is needed only to decode."""

    def __init__(
        self,
        directory: Path,
        videos: Path | None = None,
        *,
        digest: str = MANIFEST_SHA,
    ):
        self.directory = directory.resolve(strict=True)
        self.videos = videos
        self.manifest_sha = digest
        manifest = FileRef(self.directory / "manifest.json", digest).read_json()
        self.rows: list[Row] = manifest["examples"]
        clips = list(dict.fromkeys(r["clip"] for r in self.rows))
        if (
            manifest["schema_version"] != 1
            or manifest["version"] != VERSION
            or [(r["clip"], r["camera"]) for r in self.rows]
            != [(clip, camera) for clip in clips for camera in CAMERAS]
            or any(r["split"] != "val" for r in self.rows)
        ):
            raise ValueError("Incompatible Meiji inputs")

    def trial(self) -> list[Row]:
        rows = [r for r in self.rows if r["clip"] in TRIAL]
        if len(rows) != len(TRIAL) * len(CAMERAS):
            raise ValueError("Missing a trial clip")
        return rows

    def video(self, row: Row) -> FileRef:
        if self.videos is None:
            raise ValueError("Decoding requires the lens-free videos")
        return FileRef(self.videos / row["media"], row["media_sha256"])

    def read(self, row: Row) -> Arrays:
        return load_input(self.directory, row)

    def decode(self, row: Row, table: Arrays) -> NDArray[np.uint8]:
        return decode_video(self.video(row).verify(), row, table)


def build(videos: Path, digest: str, output: Path) -> str:
    """``digest`` is the manifest of the complete lens-free video version."""
    source = FileRef(videos / "manifest.json", digest).read_json()
    if source["version"] != VIDEOS or len(source["videos"]) != EXAMPLES:
        raise ValueError("Expected the complete lens-free videos")
    rows = []
    with publish(output) as pending:
        for item in source["videos"]:
            recording, camera = item["clip"].split("/")[0], item["camera"]
            view = source["cameras"][recording][camera]
            path = FileRef(videos / item["media"], item["sha256"]).verify()
            table = {
                **timetable(display_pts(path, item["num_frames"])),
                **calibration(
                    PinholeCamera(camera, *(np.array(view[k]) for k in "KRt"))
                ),
            }
            clip = item["clip"].replace("/", "-")
            file = pending / example_name(clip, camera)
            np.savez(file, **table)
            rows.append(
                dict(
                    clip=clip,
                    camera=camera,
                    recording=recording,
                    # No recording is in training yet. To train on one, assign the
                    # recordings in the reader: features are bound to these rows.
                    split="val",
                    media=item["media"],
                    media_sha256=item["sha256"],
                    file=file.name,
                    sha256=file_sha256(file),
                    frames=len(table["k"]),
                    num_frames=item["num_frames"],
                )
            )
        save_json(
            dict(
                schema_version=1,
                version=VERSION,
                videos_sha256=digest,
                excluded=EXCLUDED,
                code_sha256=file_sha256(Path(__file__)),
                examples=rows,
            ),
            pending / "manifest.json",
        )
        result: str = file_sha256(pending / "manifest.json")
        reader = MeijiInputs(pending, digest=result)
        for row in reader.rows:
            reader.read(row)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--videos-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.videos, args.videos_sha256, args.output))


if __name__ == "__main__":
    main()
