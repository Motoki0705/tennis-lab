"""Clip metadata embedded in the pinned published releases.

The release reader supplies the verified payload. The match input reader has
its own schema and never opens published-format clip files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.tennis_scene.generate_dataset.manifest import (
    DatasetManifestError,
    UnsupportedDatasetVersionError,
    _require_exact_keys,
    file_sha256,
    split_clip_id,
    validate_id_component,
)
from src.tennis_scene.match_layout import (
    camera_filename,
    split_match_clip_id,
    validate_clip_name,
)

CLIP_MANIFEST_FILENAME = "clip.json"
CLIP_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class PublishedClipManifest:
    """Parsed canonical ``clip.json`` with safe media resolution helpers."""

    clip_dir: Path
    dataset_id: str
    clip_id: str
    video_id: str
    clip_name: str
    fps: float
    num_frames: int
    width: int
    height: int
    camera_ids: tuple[str, ...]
    video_paths: tuple[str, ...]
    cameras: tuple[dict[str, Any], ...]

    @classmethod
    def from_dict(cls, payload: object, *, clip_dir: Path) -> PublishedClipManifest:
        path = clip_dir / CLIP_MANIFEST_FILENAME
        if not isinstance(payload, dict):
            raise DatasetManifestError(f"{path} must contain a JSON object.")
        _require_exact_keys(
            payload,
            {
                "version",
                "dataset_id",
                "clip_id",
                "video_id",
                "clip_name",
                "fps",
                "num_frames",
                "width",
                "height",
                "global_start_sec",
                "global_end_sec",
                "camera_ids",
                "video_paths",
                "cameras",
                "sync_source",
                "exported_at",
            },
            name="clip manifest",
        )
        version = payload.get("version")
        if version != CLIP_SCHEMA_VERSION:
            raise UnsupportedDatasetVersionError(
                f"{path} declares version={version!r}; supported: {CLIP_SCHEMA_VERSION}."
            )

        clip_id = payload.get("clip_id")
        if not isinstance(clip_id, str):
            raise DatasetManifestError(f"{path}: missing string clip_id.")
        video_id, clip_name = split_clip_id(clip_id)
        raw_dataset_id = payload["dataset_id"]
        if not isinstance(raw_dataset_id, str):
            raise DatasetManifestError(f"{path}: dataset_id must be a string.")
        dataset_id = validate_id_component(raw_dataset_id, field_name="dataset_id")
        if payload.get("video_id") != video_id or payload.get("clip_name") != clip_name:
            raise DatasetManifestError(
                f"{path}: video_id/clip_name disagree with clip_id={clip_id!r}."
            )

        fps = payload.get("fps")
        num_frames = payload.get("num_frames")
        width = payload.get("width")
        height = payload.get("height")
        if not isinstance(fps, (int, float)) or fps <= 0:
            raise DatasetManifestError(f"{path}: fps must be positive.")
        if not isinstance(num_frames, int) or num_frames <= 0:
            raise DatasetManifestError(f"{path}: num_frames must be a positive int.")
        if (
            not isinstance(width, int)
            or not isinstance(height, int)
            or width <= 0
            or height <= 0
        ):
            raise DatasetManifestError(f"{path}: width/height must be positive ints.")

        raw_camera_ids = payload.get("camera_ids")
        raw_video_paths = payload.get("video_paths")
        raw_cameras = payload.get("cameras")
        if not isinstance(raw_camera_ids, list) or not raw_camera_ids:
            raise DatasetManifestError(f"{path}: camera_ids must be a non-empty list.")
        if not isinstance(raw_video_paths, list) or len(raw_video_paths) != len(
            raw_camera_ids
        ):
            raise DatasetManifestError(
                f"{path}: video_paths must align one-to-one with camera_ids."
            )
        if not isinstance(raw_cameras, list):
            raise DatasetManifestError(f"{path}: cameras must be a list.")
        if raw_cameras and len(raw_cameras) != len(raw_camera_ids):
            raise DatasetManifestError(
                f"{path}: non-empty cameras must align with camera_ids."
            )

        camera_ids = tuple(
            validate_id_component(str(value), field_name="camera_id")
            for value in raw_camera_ids
        )
        if len(set(camera_ids)) != len(camera_ids):
            raise DatasetManifestError(f"{path}: camera_ids contains duplicates.")
        video_paths = tuple(str(value) for value in raw_video_paths)
        for relative in video_paths:
            media_path = Path(relative)
            if media_path.is_absolute() or ".." in media_path.parts:
                raise DatasetManifestError(
                    f"{path}: video path {relative!r} escapes the clip directory."
                )

        cameras: list[dict[str, Any]] = []
        if raw_cameras:
            for expected_id, block in zip(camera_ids, raw_cameras, strict=True):
                if (
                    not isinstance(block, dict)
                    or str(block.get("camera_id")) != expected_id
                ):
                    raise DatasetManifestError(
                        f"{path}: camera metadata must follow camera_ids order."
                    )
                if block.get("calibrated"):
                    raise DatasetManifestError(
                        f"{path}: camera {expected_id!r} declares calibrated=true, but the "
                        "canonical calibrated-camera contract is not defined."
                    )
                cameras.append(dict(block))

        return cls(
            clip_dir=clip_dir,
            dataset_id=dataset_id,
            clip_id=clip_id,
            video_id=video_id,
            clip_name=clip_name,
            fps=float(fps),
            num_frames=num_frames,
            width=width,
            height=height,
            camera_ids=camera_ids,
            video_paths=video_paths,
            cameras=tuple(cameras),
        )

    @property
    def manifest_path(self) -> Path:
        return self.clip_dir / CLIP_MANIFEST_FILENAME

    def media_path(self, camera_id: str, *, must_exist: bool = True) -> Path:
        """Resolve the video corresponding to ``camera_id``."""
        index = self.camera_index(camera_id)
        path = self.clip_dir / self.video_paths[index]
        if must_exist and not path.is_file():
            raise DatasetManifestError(f"{self.clip_id}: media file missing: {path}")
        return path

    def camera_index(self, camera_id: str) -> int:
        try:
            return self.camera_ids.index(camera_id)
        except ValueError:
            raise DatasetManifestError(
                f"{self.clip_id}: unknown camera_id {camera_id!r}; "
                f"known: {list(self.camera_ids)}."
            ) from None

    def digest(self) -> str:
        """Return the canonical raw SHA-256 digest of ``clip.json``."""
        digest: str = file_sha256(self.manifest_path)
        return digest


# The pinned releases and reviewed GT still use the recording's published IDs.
# All translation between that namespace and match inputs lives at this boundary.
PUBLISHED_RECORDING = ("meiji_4cam", "video_000")
PUBLISHED_SCORE_SHA256 = (
    "950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0"
)
MATCH_ID = "match_001"
MATCH_ANNOTATION_SHA256 = (
    "202507f5b69b650c63ab240da76a51805bb06e161503bcccd26d41e9db2d3ab1"
)


def match_clip_key(dataset_id: str, clip_id: str, *, match_id: str) -> str:
    video_id, clip_name = split_clip_id(clip_id)
    if (dataset_id, video_id) != PUBLISHED_RECORDING or match_id != MATCH_ID:
        raise ValueError(
            f"No published clip mapping for {dataset_id}/{clip_id} and {match_id}"
        )
    checked_name: str = validate_clip_name(clip_name)
    return checked_name


def published_clip_id(clip_id: str) -> str:
    """Resolve a match clip for an array saved under the published recording ID."""
    match_id, name = split_match_clip_id(clip_id)
    if match_id != MATCH_ID:
        raise ValueError(f"No published recording mapping for {match_id}")
    return f"{PUBLISHED_RECORDING[1]}/{name}"


def published_raw_suffix(camera_id: str) -> tuple[str, ...]:
    return ("tennis_multiview", "raw", *PUBLISHED_RECORDING, camera_filename(camera_id))


def annotation_digest_for_review(dataset_id: str, video_id: str, digest: str) -> str:
    """Translate the one legacy reference pin verified by the migration."""
    if (
        dataset_id,
        video_id,
    ) == PUBLISHED_RECORDING and digest == PUBLISHED_SCORE_SHA256:
        return MATCH_ANNOTATION_SHA256
    return digest
