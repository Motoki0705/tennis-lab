"""The v1 allow-list is applied before looking up any clip's files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.tennis_scene.evaluation.match import read_match_splits
from src.tennis_scene.match_layout import MatchLayout
from src.utils.geometry.triangulation import PinholeCamera

from .inputs import CAMERAS, SOURCE_SIZE, STEP, TIME_BASE

SPLIT_SHA = "7a31ae7875b3dad7c309ba7cf6e790e78f59838a5631e4b39a365ecf69102133"
MATCH_SHA = "d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d"
EXCLUDED = {
    "clip_013": "unresolved player identity",
    "clip_054": "unresolved player identity",
    "clip_062": "mixed player tracks",
}


@dataclass(frozen=True)
class Clip:
    name: str
    split: str
    root: Path
    index: dict[str, Any]
    metadata: dict[str, Any]
    count: int
    hashes: dict[str, str]

    def video(self, camera: str) -> FileRef:
        row = self.index["source"]["videos"][CAMERAS.index(camera)]
        path = self.root.parent / "media" / f"{camera}.mp4"
        if (
            row["camera_id"] != camera
            or row["path"] != f"clips/{self.name}/media/{camera}.mp4"
            or (row["width"], row["height"]) != SOURCE_SIZE
            or row["fps"] != TIME_BASE / STEP
            or row["num_frames"] != self.count
            or path.resolve() != path
        ):
            raise ValueError(f"{self.name}/{camera}: video source mismatch")
        return FileRef(path, row["sha256"])

    def camera(self, camera: str) -> PinholeCamera:
        fit = self.metadata["court_reference"]["camera_fits"][CAMERAS.index(camera)]
        if fit["calibration_frame_index"] != 0:
            raise ValueError(
                f"{self.name}/{camera}: expected fixed frame 0 calibration"
            )
        return PinholeCamera(
            camera, *(np.asarray(fit[key], np.float64) for key in ("K", "R", "t"))
        )


@dataclass(frozen=True)
class Match:
    layout: MatchLayout
    selected: dict[str, str]
    indexes: dict[str, dict[str, Any]]

    @classmethod
    def open(cls, directory: Path) -> Match:
        layout = MatchLayout(directory.resolve(strict=True))
        splits, digest = read_match_splits(layout)
        if digest != SPLIT_SHA or layout.match_id != "match_001":
            raise ValueError("Expected the frozen match_001 v1 split")
        selected = {
            name: split
            for name, split in splits.assignments().items()
            if split in ("train", "val") and name not in EXCLUDED
        }
        manifest = FileRef(layout.manifest_json, MATCH_SHA).read_json()
        indexes = {row["clip_id"]: row["scene"] for row in manifest["clips"]}
        return cls(layout, selected, indexes)

    def clip(self, name: str) -> Clip:
        if name not in self.selected:
            raise ValueError(f"Forbidden clip: {name}")
        clip_id = self.layout.clip_id(name)
        root = self.layout.clip_scene_dir(name)
        ref = FileRef.from_manifest(
            self.layout.root, self.indexes[clip_id], within=root
        )
        if ref.path != root / "scene.json":
            raise ValueError(f"{clip_id}: invalid scene index")
        index = ref.read_json()
        export = index["exports"]["scene"]
        meta = FileRef.from_manifest(root, export["files"]["metadata"])
        metadata = meta.read_json()
        reference = metadata["court_reference"]
        videos = index["source"]["videos"]
        if (
            index["source"]["clip_id"] != clip_id
            or metadata["dataset_clip_id"] != clip_id
            or metadata["scene_schema_version"] != 5
            or metadata["camera_ids"] != list(CAMERAS)
            or reference["camera_ids"] != list(CAMERAS)
            or len(reference["camera_fits"]) != 4
            or len(videos) != 4
            or metadata["normalization"] != "image_width_height"
        ):
            raise ValueError(f"{clip_id}: inconsistent camera or scene metadata")
        hashes = {self.layout.relative(f.path): f.sha256 for f in (ref, meta)}
        return Clip(
            name,
            self.selected[name],
            root,
            index,
            metadata,
            videos[0]["num_frames"],
            hashes,
        )
