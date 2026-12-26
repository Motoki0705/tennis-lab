"""Filesystem and identifier contract for a tennis match."""

from __future__ import annotations

import fcntl
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

MATCHES_DIRECTORY = Path("tennis_multiview", "matches")
CLIP_MANIFEST_FILENAME = "clip.json"
SCENE_DIRECTORY = "scene"
HUMAN_AUTHOR = "human"
_MATCH_ID = re.compile(r"match_[0-9]{3,}")
_CLIP_NAME = re.compile(r"clip_[0-9]{3,}")
_CAMERA_ID = re.compile(r"cam(?:0|[1-9][0-9]*)")


def validate_match_id(match_id: str) -> str:
    if not isinstance(match_id, str) or not _MATCH_ID.fullmatch(match_id):
        raise ValueError(f"match_id must have the form match_NNN, got {match_id!r}")
    return match_id


def validate_clip_name(clip_name: str) -> str:
    if not isinstance(clip_name, str) or not _CLIP_NAME.fullmatch(clip_name):
        raise ValueError(f"clip name must have the form clip_NNN, got {clip_name!r}")
    return clip_name


def split_match_clip_id(clip_id: str) -> tuple[str, str]:
    match_id, separator, clip_name = clip_id.partition("/")
    if not separator:
        raise ValueError(
            f"clip_id must have the form match_NNN/clip_NNN, got {clip_id!r}"
        )
    return validate_match_id(match_id), validate_clip_name(clip_name)


def camera_filename(camera_id: str) -> str:
    if not isinstance(camera_id, str) or not _CAMERA_ID.fullmatch(camera_id):
        raise ValueError(f"Invalid camera ID: {camera_id!r}")
    return f"{camera_id}.mp4"


@dataclass(frozen=True)
class MatchLayout:
    """Paths under one match root, with helpers for persisted relative paths."""

    root: Path

    def __post_init__(self) -> None:
        validate_match_id(self.root.name)

    @classmethod
    def under(cls, data_root: Path, match_id: str) -> MatchLayout:
        return cls(data_root / MATCHES_DIRECTORY / validate_match_id(match_id))

    @property
    def match_id(self) -> str:
        return self.root.name

    @property
    def match_json(self) -> Path:
        return self.root / "match.json"

    @property
    def manifest_json(self) -> Path:
        return self.root / "manifest.json"

    @property
    def checksums(self) -> Path:
        return self.root / "SHA256SUMS"

    @property
    def raw_dir(self) -> Path:
        return self.root / "raw"

    def raw_video(self, camera_id: str) -> Path:
        return self.raw_dir / camera_filename(camera_id)

    def discover_camera_paths(self) -> tuple[Path, ...]:
        self.relative(self.raw_dir)
        paths = tuple(self.raw_dir.glob("*.mp4"))
        if not paths:
            raise FileNotFoundError(f"No camera videos in {self.raw_dir}")
        required = tuple(self.raw_video(f"cam{index}") for index in range(len(paths)))
        if set(paths) != set(required) or not all(path.is_file() for path in required):
            raise ValueError(
                f"{self.raw_dir}: camera files must be contiguous from cam0.mp4"
            )
        for path in required:
            self.relative(path)
        return required

    @property
    def annotation_dir(self) -> Path:
        return self.root / "human_annotation"

    @property
    def sync_json(self) -> Path:
        return self.annotation_dir / "sync.json"

    @property
    def clips_json(self) -> Path:
        return self.annotation_dir / "clips.json"

    @property
    def score_json(self) -> Path:
        return self.annotation_dir / "score.json"

    @property
    def point_outcome_review_json(self) -> Path:
        return self.annotation_dir / "point_outcome_review.json"

    @property
    def camera_calibration_json(self) -> Path:
        return self.root / "camera_calibration.json"

    @property
    def annotation_files(self) -> tuple[Path, ...]:
        return self.match_json, self.sync_json, self.clips_json, self.score_json

    @property
    def ball_events_dir(self) -> Path:
        return self.root / "ai_annotation" / "ball_events"

    def ball_events_json(self, name: str) -> Path:
        return self.ball_events_dir / f"{validate_clip_name(name)}.json"

    def ball_positions_json(self, name: str) -> Path:
        return self.root / "ai_annotation" / "ball_positions" / f"{validate_clip_name(name)}.json"

    @property
    def evaluation_dir(self) -> Path:
        return self.root / "evaluation"

    @property
    def evaluation_splits_json(self) -> Path:
        return self.evaluation_dir / "splits.json"

    @property
    def evaluation_player_identity_json(self) -> Path:
        return self.evaluation_dir / "player_identity.json"

    @property
    def evaluation_visual_hitters_json(self) -> Path:
        return self.evaluation_dir / "visual_hitters.json"

    @property
    def clips_dir(self) -> Path:
        return self.root / "clips"

    def clip_dir(self, name: str) -> Path:
        return self.clips_dir / validate_clip_name(name)

    def clip_id(self, name: str) -> str:
        return f"{self.match_id}/{validate_clip_name(name)}"

    def clip_name(self, clip_id: str) -> str:
        match_id, name = split_match_clip_id(clip_id)
        if match_id != self.match_id:
            raise ValueError(f"{clip_id}: clip ID does not belong to {self.match_id}")
        return name

    def clip_json(self, name: str) -> Path:
        return self.clip_dir(name) / CLIP_MANIFEST_FILENAME

    def clip_scene_dir(self, name: str) -> Path:
        return self.clip_dir(name) / SCENE_DIRECTORY

    @property
    def shared_scene_dir(self) -> Path:
        return self.root / SCENE_DIRECTORY

    @property
    def court_store(self) -> Path:
        return self.shared_scene_dir / "court"

    @property
    def court_side_store(self) -> Path:
        return self.shared_scene_dir / "court_side"

    @property
    def court_drift_store(self) -> Path:
        return self.shared_scene_dir / "court_drift"

    @property
    def camera_clock_json(self) -> Path:
        return self.shared_scene_dir / "camera_clock.json"

    @property
    def player_identity_store(self) -> Path:
        return self.shared_scene_dir / "player_identity"

    def clip_video(self, name: str, camera_id: str) -> Path:
        return self.clip_dir(name) / "media" / camera_filename(camera_id)

    def relative(self, path: Path) -> str:
        # Contract paths are lexical. An installation may store the match itself
        # on a different tier, but descendants must not escape its resolved root.
        relative = path.relative_to(self.root)
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError(f"Path escapes {self.match_id}: {relative}")
        return relative.as_posix()

    def clip_names(self) -> tuple[str, ...]:
        if not self.clips_dir.exists():
            return ()
        self.relative(self.clips_dir)
        return tuple(
            sorted(
                (
                    entry.name
                    for entry in self.clips_dir.iterdir()
                    if _CLIP_NAME.fullmatch(entry.name)
                ),
                key=lambda name: (int(name[5:]), name),
            )
        )

    @staticmethod
    def match_directories(root: Path) -> tuple[Path, ...]:
        """Enumerate the match roots under a matches directory."""
        return tuple(
            sorted(
                (entry for entry in root.iterdir() if _MATCH_ID.fullmatch(entry.name)),
                key=lambda entry: (int(entry.name[6:]), entry.name),
            )
        )


@contextmanager
def match_lock(layout: MatchLayout, *, exclusive: bool = True) -> Iterator[None]:
    descriptor = os.open(layout.root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        os.close(descriptor)
