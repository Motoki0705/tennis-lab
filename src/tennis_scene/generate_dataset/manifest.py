"""Metadata and on-disk inventory for synchronized match clips."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.tennis_scene.match_layout import (
    CLIP_MANIFEST_FILENAME,
    HUMAN_AUTHOR,
    MatchLayout,
    match_lock,
    split_match_clip_id,
)
from src.utils.checksum import dual_sha256
from src.utils.io import load_json

CLIP_SCHEMA_VERSION = 1
AUTO_WINDOW_RELEASE_SCHEMA = "tennis_scene_auto_windows_v1"

_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]+")


class DatasetManifestError(ValueError):
    """A clip or associated input violates its manifest contract."""


class UnsupportedDatasetVersionError(DatasetManifestError):
    """A manifest declares an unsupported version."""


def _require_exact_keys(data: dict[str, Any], expected: set[str], *, name: str) -> None:
    if set(data) != expected:
        raise DatasetManifestError(
            f"{name} keys must be exactly {sorted(expected)}, got {sorted(data)}."
        )


def validate_id_component(value: str, *, field_name: str) -> str:
    """Validate one identifier without allowing a path component escape."""
    if (
        not isinstance(value, str)
        or not _ID_PATTERN.fullmatch(value)
        or value in {".", ".."}
    ):
        raise DatasetManifestError(f"Invalid {field_name}: {value!r}")
    return value


def split_clip_id(clip_id: str) -> tuple[str, str]:
    """Split an opaque namespaced identifier used in releases and sidecars."""
    namespace, separator, name = clip_id.partition("/")
    if not separator:
        raise DatasetManifestError(
            f"Expected a namespaced identifier, got {clip_id!r}."
        )
    return (
        validate_id_component(namespace, field_name="namespace"),
        validate_id_component(name, field_name="name"),
    )


def file_sha256(path: str | Path) -> str:
    """Return the raw hexadecimal SHA-256 used by annotation markers."""
    digest: str = dual_sha256(path)
    return digest


@dataclass(frozen=True)
class DatasetClipRecord:
    """In-memory inventory entry derived from one clip.json."""

    clip_id: str
    match_id: str
    clip_name: str
    path: str
    num_cameras: int
    num_frames: int
    fps: float
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "match_id": self.match_id,
            "clip_name": self.clip_name,
            "path": self.path,
            "num_cameras": self.num_cameras,
            "num_frames": self.num_frames,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
        }

    @classmethod
    def from_clip(cls, clip: ClipManifest, *, relative_to: Path) -> DatasetClipRecord:
        return cls(
            clip.clip_id,
            clip.match_id,
            clip.clip_name,
            clip.clip_dir.relative_to(relative_to).as_posix(),
            len(clip.camera_ids),
            clip.num_frames,
            clip.fps,
            clip.width,
            clip.height,
        )


@dataclass(frozen=True)
class ClipManifest:
    """One completed synchronized clip and its match-relative media references."""

    clip_dir: Path
    clip_id: str
    match_id: str
    clip_name: str
    fps: float
    num_frames: int
    width: int
    height: int
    camera_ids: tuple[str, ...]
    video_paths: tuple[str, ...]
    cameras: tuple[dict[str, Any], ...]

    @classmethod
    def load(cls, clip_dir: str | Path) -> ClipManifest:
        directory = Path(clip_dir)
        layout = MatchLayout(directory.parent.parent)
        path = layout.clip_json(directory.name)
        if path.parent != directory:
            raise DatasetManifestError(
                f"Clip directory is outside the match layout: {directory}"
            )
        layout.relative(path)
        if not path.is_file():
            raise DatasetManifestError(f"clip manifest not found: {path}")
        return cls.from_dict(load_json(path), clip_dir=directory)

    @classmethod
    def from_dict(cls, payload: object, *, clip_dir: Path) -> ClipManifest:
        path = clip_dir / CLIP_MANIFEST_FILENAME
        if not isinstance(payload, dict):
            raise DatasetManifestError(f"{path} must contain a JSON object.")
        version = payload.get("schema_version")
        if type(version) is not int or version != CLIP_SCHEMA_VERSION:
            raise UnsupportedDatasetVersionError(
                f"{path} declares schema_version={version!r}; supported: {CLIP_SCHEMA_VERSION}."
            )
        _require_exact_keys(
            payload,
            {
                "schema_version",
                "created_by",
                "clip_id",
                "fps",
                "num_frames",
                "width",
                "height",
                "global_start_sec",
                "global_end_sec",
                "camera_ids",
                "video_paths",
                "cameras",
                "exported_at",
            },
            name="clip manifest",
        )
        clip_id = payload["clip_id"]
        if not isinstance(clip_id, str) or payload["created_by"] != HUMAN_AUTHOR:
            raise DatasetManifestError(f"{path}: invalid clip_id or created_by.")
        match_id, name = split_match_clip_id(clip_id)
        layout = MatchLayout(clip_dir.parent.parent)
        if clip_dir != layout.clip_dir(name) or match_id != layout.match_id:
            raise DatasetManifestError(f"{path}: clip_id disagrees with directory.")
        fps = payload["fps"]
        if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
            raise DatasetManifestError(f"{path}: fps must be positive and finite.")
        frames, width, height = (
            payload[key] for key in ("num_frames", "width", "height")
        )
        if any(
            type(value) is not int or value <= 0 for value in (frames, width, height)
        ):
            raise DatasetManifestError(
                f"{path}: frame count and dimensions must be positive ints."
            )
        start, end = payload["global_start_sec"], payload["global_end_sec"]
        if (
            any(
                type(value) not in (int, float) or not math.isfinite(value)
                for value in (start, end)
            )
            or end <= start
        ):
            raise DatasetManifestError(f"{path}: invalid global clip bounds.")
        ids, videos, cameras = (
            payload[key] for key in ("camera_ids", "video_paths", "cameras")
        )
        if (
            not isinstance(ids, list)
            or not ids
            or not all(isinstance(value, str) for value in ids)
            or len(set(ids)) != len(ids)
            or not isinstance(cameras, list)
            or len(ids) != len(cameras)
            or not isinstance(videos, list)
            or len(ids) != len(videos)
        ):
            raise DatasetManifestError(
                f"{path}: camera IDs, paths and metadata must align."
            )

        for camera, media, block in zip(ids, videos, cameras, strict=True):
            expected = layout.relative(layout.clip_video(name, camera))
            expected_source = layout.relative(layout.raw_video(camera))
            if isinstance(block, dict) and block.get("calibrated"):
                raise DatasetManifestError(
                    f"{path}: calibrated camera metadata is unsupported."
                )
            if (
                not isinstance(block, dict)
                or block.get("camera_id") != camera
                or media != expected
                or block.get("video") != expected
                or block.get("source_path") != expected_source
            ):
                raise DatasetManifestError(
                    f"{path}: invalid paths or metadata for camera {camera!r}."
                )
        return cls(
            clip_dir,
            clip_id,
            match_id,
            name,
            float(fps),
            frames,
            width,
            height,
            tuple(ids),
            tuple(videos),
            tuple(cameras),
        )

    @property
    def manifest_path(self) -> Path:
        return self.clip_dir / CLIP_MANIFEST_FILENAME

    def media_path(self, camera_id: str, *, must_exist: bool = True) -> Path:
        layout = MatchLayout(self.clip_dir.parent.parent)
        path = layout.root / self.video_paths[self.camera_index(camera_id)]
        layout.relative(path)
        if must_exist and not path.is_file():
            raise DatasetManifestError(f"{self.clip_id}: media file missing: {path}")
        return path

    def camera_index(self, camera_id: str) -> int:
        try:
            return self.camera_ids.index(camera_id)
        except ValueError:
            raise DatasetManifestError(
                f"{self.clip_id}: unknown camera_id {camera_id!r}; known: {list(self.camera_ids)}."
            ) from None

    def digest(self) -> str:
        return file_sha256(self.manifest_path)


def load_match_clips(match_root: Path) -> dict[str, DatasetClipRecord]:
    """Derive the clip inventory from the per-clip manifests on disk."""
    layout = MatchLayout(match_root)
    with match_lock(layout, exclusive=False):
        layout.relative(layout.match_json)
        if not layout.match_json.is_file():
            raise FileNotFoundError(
                f"Match registration not found: {layout.match_json}"
            )
        records = {}
        for name in layout.clip_names():
            clip = ClipManifest.load(layout.clip_dir(name))
            records[clip.clip_id] = DatasetClipRecord.from_clip(
                clip, relative_to=match_root
            )
        return records
