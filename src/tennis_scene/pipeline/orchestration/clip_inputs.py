"""Shared media binding, structured-clip selection and input integrity checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from src.tennis_scene.generate_dataset.manifest import DatasetClipRecord
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.orchestration.source import build_clip_source
from src.utils.checksum import dual_sha256, files_read_once, hash_files


@dataclass(frozen=True)
class InputSnapshot:
    files: tuple[tuple[Path, str], ...]

    def assert_unchanged(self) -> None:
        digests = hash_files(path for path, _ in self.files)
        if any(digests[path] != digest for path, digest in self.files):
            raise ValueError("Clip inputs changed during reconstruction")


@dataclass(frozen=True)
class SourceInputs:
    source: ClipSource
    snapshot: InputSnapshot


def prepare_clip_source(paths: Sequence[Path], camera_ids: Sequence[str], *, max_frames: int | None = None,
                        clip_id: str | None = None) -> SourceInputs:
    """Validate actual media frame counts, FPS and synchronization once."""
    source = build_clip_source(paths, camera_ids, max_frames=max_frames, clip_id=clip_id)
    return SourceInputs(source, InputSnapshot(tuple((v.path, v.sha256) for v in source.videos)))


@dataclass(frozen=True)
class DatasetClipInputs:
    record: DatasetClipRecord
    manifest_path: Path
    video_paths: tuple[Path, ...]
    camera_ids: tuple[str, ...]
    manifest_sha256: str
    media_sha256: Mapping[str, str]
    snapshot: InputSnapshot

    @property
    def clip_dir(self) -> Path:
        return self.manifest_path.parent

    @property
    def scene_dir(self) -> Path:
        layout = MatchLayout(self.clip_dir.parent.parent)
        root: Path = layout.clip_scene_dir(self.record.clip_name)
        layout.relative(root)
        return root


@dataclass(frozen=True)
class PreparedDatasetClip:
    inputs: DatasetClipInputs
    media: SourceInputs


@files_read_once()
def prepare_video_inputs(match_directory: Path, clip_ids: Sequence[str] | None = None
                         ) -> tuple[PreparedDatasetClip, ...]:
    """Freeze and validate the whole match selection before creating outputs."""
    from src.tennis_scene.generate_dataset.manifest import ClipManifest

    records = select_dataset_clips(match_directory, clip_ids)
    manifests = [ClipManifest.load(match_directory / record.path) for record in records]
    # The checks of each clip below find these digests instead of reading the videos.
    hash_files(manifest.media_path(camera) for manifest in manifests for camera in manifest.camera_ids)
    prepared = []
    for record in records:
        bound = resolve_dataset_clip(match_directory, record)
        if len(set(path.resolve() for path in bound.video_paths)) != len(bound.camera_ids):
            raise ValueError(f"Camera media must be one-to-one: {record.clip_id}")
        media = prepare_clip_source(bound.video_paths, bound.camera_ids, clip_id=record.clip_id)
        source = media.source
        if ((source.num_frames, *source.size) != (record.num_frames, record.width, record.height)
                or abs(source.fps - record.fps) > 1e-6):
            raise ValueError(f"Actual media timeline disagrees with clip.json: {record.clip_id}")
        bound.snapshot.assert_unchanged()
        prepared.append(PreparedDatasetClip(bound, media))
    return tuple(prepared)


def select_dataset_clips(match_directory: Path, clip_ids: Sequence[str] | None = None
                         ) -> tuple[DatasetClipRecord, ...]:
    """Resolve an explicit selection of exported clips before loading models."""
    from src.tennis_scene.generate_dataset.manifest import load_match_clips

    if not match_directory.is_absolute() or match_directory.resolve(strict=False) != match_directory:
        raise ValueError("match_directory must be an absolute normalized Path from PathResolver.")
    records = load_match_clips(match_directory)
    selected = tuple(records) if clip_ids is None else tuple(clip_ids)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Match selection must contain nonempty, unique clip IDs")
    unknown = set(selected) - records.keys()
    if unknown:
        raise KeyError(f"Unknown clip IDs: {sorted(unknown)}")
    return tuple(records[clip_id] for clip_id in selected)


def resolve_dataset_clip(match_directory: Path, record: DatasetClipRecord) -> DatasetClipInputs:
    """Bind a manifest and existing media, and pin their hashes before execution.

    The record and clip manifest must describe the same timeline. Actual media
    synchronization is checked by prepare_clip_source at the pipeline boundary;
    this step also works for callers publishing an already reconstructed scene.
    """
    from src.tennis_scene.generate_dataset.manifest import ClipManifest

    clip_dir = match_directory / record.path
    manifest_path = clip_dir / "clip.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"clip manifest not found: {manifest_path}")
    manifest_hash = dual_sha256(manifest_path)
    manifest = ClipManifest.load(clip_dir)
    if manifest.clip_id != record.clip_id:
        raise ValueError(f"clip_id mismatch: dataset has {record.clip_id!r}, clip manifest has {manifest.clip_id!r}")
    if ((len(manifest.camera_ids), manifest.num_frames, manifest.width, manifest.height)
            != (record.num_cameras, record.num_frames, record.width, record.height)
            or abs(manifest.fps - record.fps) > 1e-6):
        raise ValueError(f"Clip manifest timeline disagrees with dataset record: {record.clip_id}")
    paths = tuple(manifest.media_path(camera) for camera in manifest.camera_ids)
    media_hashes = {camera: dual_sha256(path) for camera, path in zip(manifest.camera_ids, paths, strict=True)}
    snapshot = InputSnapshot(((manifest_path, manifest_hash),
                             *((path, media_hashes[camera]) for camera, path in zip(manifest.camera_ids, paths, strict=True))))
    snapshot.assert_unchanged()
    return DatasetClipInputs(record, manifest_path, paths, manifest.camera_ids, manifest_hash, media_hashes, snapshot)
