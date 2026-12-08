"""Combine match annotations and pinned SceneResult exports for post-training."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from src.tasks.ball_refiner_3d.models.components.temporal_transformer import MAX_FRAMES
from src.tasks.ball_refiner_3d.post_training.labels import Annotations, Event
from src.tasks.ball_refiner_3d.post_training.motion import (
    BodySkeleton,
    MotionFeatures,
    extract_motion,
)
from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.ball_events.annotation import read_event_annotation
from src.tennis_scene.evaluation.match import read_match_splits
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_manifest import MatchInventory, read_match_inventory
from src.tennis_scene.pipeline.storage.scene_index import resolve_indexed_scene
from src.tennis_scene.schema import SceneResult
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

PREPARED_SCHEMA = "ball_refiner_3d.meiji_motion.v1"
SPLIT_COUNTS = {"train": 47, "val": 11, "test": 11}
INDEPENDENT_LABEL_DIRECTORY = "independent_ball_events"
INDEPENDENT_LABEL_COUNT = 6


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_file(path: Path, expected: str) -> None:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch at {path}: {actual} != {expected}")


def _within(root: Path, relative: str) -> Path:
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Input path escapes the dataset: {relative}")
    return path


@dataclass(frozen=True, slots=True)
class Clip:
    clip_id: str
    fps: float
    motion: MotionFeatures
    labels: Annotations
    reference: Annotations | None


@dataclass(frozen=True, slots=True)
class MatchTrainingInputs:
    inventory: MatchInventory
    split_sha256: str
    splits: dict[str, list[str]]
    clips: dict[str, ClipManifest]
    timeline: dict[str, tuple[float, float]]
    independent_clip_ids: frozenset[str]

    @classmethod
    def load(
        cls, match_directory: Path, manifest_sha256: str, checksums_sha256: str
    ) -> MatchTrainingInputs:
        inventory = read_match_inventory(match_directory, manifest_sha256=manifest_sha256)
        if inventory.checksums_sha256 != checksums_sha256:
            raise ValueError("Match SHA256SUMS digest differs from the pinned input")
        layout = inventory.layout
        assignments, split_sha = read_match_splits(layout)
        if inventory.reference(layout.evaluation_splits_json)["sha256"] != split_sha:
            raise ValueError("Match evaluation splits differ from SHA256SUMS")
        splits = {
            role: [layout.clip_id(name) for name in names]
            for role, names in assignments.model_dump().items()
        }
        if (
            {clip_id for ids in splits.values() for clip_id in ids} != inventory.clips.keys()
            or {split: len(ids) for split, ids in splits.items()} != SPLIT_COUNTS
        ):
            raise ValueError("Split and scene inventory must cover 47/11/11 clips")
        reference_dir = layout.relative(layout.evaluation_dir / INDEPENDENT_LABEL_DIRECTORY)
        independent_clip_ids = frozenset(
            layout.clip_id(path.stem)
            for path in map(Path, inventory.checksums)
            if path.parent.as_posix() == reference_dir and path.suffix == ".json"
        )
        if (
            len(independent_clip_ids) != INDEPENDENT_LABEL_COUNT
            or not independent_clip_ids.issubset(splits["test"])
        ):
            raise ValueError("The match must inventory six independent scoring labels in the test split")

        clips = {}
        timeline = {}
        source_timelines: dict[str, dict[str, tuple[int, int]]] = {}
        for clip_id in inventory.clips:
            name = layout.clip_name(clip_id)
            raw = inventory.read_json(layout.clip_json(name))
            clip = ClipManifest.from_dict(raw, clip_dir=layout.clip_dir(name))
            start, stop = raw["global_start_sec"], raw["global_end_sec"]
            if (
                start < 0
                or clip.num_frames > MAX_FRAMES
                or abs((stop - start) * clip.fps - clip.num_frames) > 1.01
            ):
                raise ValueError(f"Unexpected source timeline for {clip_id}")
            clips[clip_id] = clip
            timeline[clip_id] = (start, stop)
            for camera in raw["cameras"]:
                first = camera.get("source_frame_start")
                last = camera.get("source_frame_end")
                source = camera["source_path"]
                if type(first) is not int or type(last) is not int or not 0 <= first <= last:
                    raise ValueError(f"Invalid source frame range for {clip_id} in {source}")
                # The exporter records the inclusive endpoints of sampled frames.
                source_timelines.setdefault(source, {})[clip_id] = (first, last + 1)
        _check_disjoint_timeline(timeline, splits)
        for source, intervals in source_timelines.items():
            _check_disjoint_timeline(intervals, splits, source=source)
        return cls(inventory, split_sha, splits, clips, timeline, independent_clip_ids)

    def _media_hashes(self, clip: ClipManifest) -> dict[str, str]:
        return {
            camera: self.inventory.reference(clip.media_path(camera))["sha256"]
            for camera in clip.camera_ids
        }

    def labels(self, clip_id: str) -> tuple[Annotations, str]:
        clip = self.clips[clip_id]
        path = self.inventory.layout.ball_events_json(clip.clip_name)
        digest = self.inventory.reference(path)["sha256"]
        annotation = read_event_annotation(path, expected_sha256=digest)
        if (
            (annotation.clip_id, annotation.fps, annotation.num_frames)
            != (clip_id, clip.fps, clip.num_frames)
            or annotation.media_sha256 != self._media_hashes(clip)
        ):
            raise ValueError(f"Event annotations disagree with the scene media or frame grid for {clip_id}")
        return Annotations.from_match(annotation), digest

    def independent_labels(self, clip_id: str) -> tuple[Annotations, str]:
        clip = self.clips[clip_id]
        path = self.inventory.layout.evaluation_dir / INDEPENDENT_LABEL_DIRECTORY / f"{clip.clip_name}.json"
        doc = self.inventory.read_json(path)
        expected = {
            "schema": "tennis_scene.independent_ball_event_labels.v1",
            "source": "ai",
            "role": "scoring",
            "clip_id": clip_id,
            "fps": clip.fps,
            "frames": clip.num_frames,
            "media_sha256": self._media_hashes(clip),
        }
        if any(doc.get(name) != value for name, value in expected.items()):
            raise ValueError(f"Independent label grid/provenance differs for {clip_id}")
        return Annotations.from_document(doc), self.inventory.reference(path)["sha256"]

    def scene(self, clip_id: str) -> tuple[SceneResult, str]:
        clip = self.clips[clip_id]
        root, index = self.inventory.scene_index(clip_id)
        media = self._media_hashes(clip)
        expected = [
            (camera, path, media[camera], clip.fps, clip.num_frames)
            for camera, path in zip(clip.camera_ids, clip.video_paths, strict=True)
        ]
        if [
            (video["camera_id"], video["path"], video["sha256"], video["fps"], video["num_frames"])
            for video in index["source"]["videos"]
        ] != expected:
            raise ValueError(f"Scene index media or frame grid differs for {clip_id}")
        archive = resolve_indexed_scene(index, root)
        for role in ("scene", "metadata"):
            reference = index["exports"]["scene"]["files"][role]
            if self.inventory.reference(root / reference["path"])["sha256"] != reference["sha256"]:
                raise ValueError(f"Scene {role} differs from SHA256SUMS for {clip_id}")
        scene = load_scene_result(archive)
        if (
            scene.metadata["dataset_clip_id"],
            scene.num_frames,
            scene.fps,
            scene.width,
            scene.height,
        ) != (clip_id, clip.num_frames, clip.fps, clip.width, clip.height):
            raise ValueError(f"Scene timeline/provenance differs from match for {clip_id}")
        return scene, self.inventory.reference(archive)["sha256"]


def _check_disjoint_timeline(
    timeline: Mapping[str, tuple[float, float]],
    splits: Mapping[str, list[str]],
    *,
    source: str | None = None,
) -> None:
    roles = {clip_id: role for role, ids in splits.items() for clip_id in ids}
    previous_ends: dict[str, float] = {}
    for clip_id, (start, stop) in sorted(timeline.items(), key=lambda item: item[1]):
        role = roles[clip_id]
        if any(start < end for other, end in previous_ends.items() if role != other):
            if source is not None:
                raise ValueError(f"Source frames overlap across splits in {source} at {clip_id}")
            raise ValueError(f"Source intervals overlap across splits at {clip_id}")
        previous_ends[role] = max(stop, previous_ends.get(role, 0.0))


def prepare_clip(
    scene: SceneResult,
    clip_id: str,
    skeleton: BodySkeleton,
    labels: Annotations,
    reference: Annotations | None = None,
) -> Clip:
    return Clip(
        clip_id,
        scene.fps,
        extract_motion(scene, skeleton),
        labels,
        reference,
    )



def save_clip(path: Path, clip: Clip) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    m = clip.motion
    arrays = {
        "ball_m": m.ball_m,
        "ball_valid": m.ball_valid,
        "players": m.players,
        "root_valid": m.root_valid,
        "smpl_valid": m.smpl_valid,
        "coverage": clip.labels.coverage,
    }
    if clip.reference is not None:
        arrays["reference_coverage"] = clip.reference.coverage
    np.savez(path, **arrays)
    result: dict[str, Any] = {
        "path": path.name,
        "sha256": sha256_file(path),
        "fps": clip.fps,
        "frames": len(m.ball_valid),
        "track_ids": m.track_ids,
        "events": [asdict(e) for e in clip.labels.events],
        "reference_events": None
        if clip.reference is None
        else [asdict(e) for e in clip.reference.events],
    }
    if clip.labels.unknown_frames:
        result["unknown_frames"] = list(clip.labels.unknown_frames)
    if clip.reference is not None and clip.reference.unknown_frames:
        result["reference_unknown_frames"] = list(clip.reference.unknown_frames)
    return result


def prepare_match(inputs: MatchTrainingInputs, smplx: Path, output: Path) -> Path:
    inventory = inputs.inventory
    if output.resolve().is_relative_to(inventory.layout.root):
        raise ValueError("Prepared inputs require their own output directory")
    if output.exists():
        raise FileExistsError(output)
    references = {
        clip_id: inputs.independent_labels(clip_id) for clip_id in sorted(inputs.independent_clip_ids)
    }
    supervision = {clip_id: inputs.labels(clip_id) for clip_id in inputs.clips}
    asset_sha256 = sha256_file(smplx)
    skeleton = BodySkeleton.load(smplx)
    verify_file(smplx, asset_sha256)
    output.parent.mkdir(parents=True, exist_ok=True)
    prepared = {}
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
        stage = Path(temporary)
        for clip_id, source in inputs.clips.items():
            reference, reference_sha = references.get(clip_id, (None, None))
            labels, annotation_sha = supervision[clip_id]
            scene, archive_sha = inputs.scene(clip_id)
            clip = prepare_clip(scene, clip_id, skeleton, labels, reference)
            path = stage / "clips" / f"{clip_id.replace('/', '--')}.npz"
            prepared[clip_id] = {
                **save_clip(path, clip),
                "source_interval_s": inputs.timeline[clip_id],
                "scene_index_sha256": inventory.clips[clip_id]["scene"]["sha256"],
                "scene_archive_sha256": archive_sha,
                "annotation_sha256": annotation_sha,
                "reference_annotation_sha256": reference_sha,
            }
            print(f"Prepared {clip_id} ({source.num_frames} frames)", flush=True)
        write_json_atomic(
            stage / "inputs.json",
            {
                "schema": PREPARED_SCHEMA,
                "manifest_sha256": inventory.manifest_sha256,
                "match_checksums_sha256": inventory.checksums_sha256,
                "match_evaluation_splits_sha256": inputs.split_sha256,
                "smplx_sha256": asset_sha256,
                "splits": inputs.splits,
                "clips": prepared,
            },
        )
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return output / "inputs.json"


@dataclass(frozen=True, slots=True)
class PreparedDataset:
    root: Path
    sha256: str
    inputs: dict[str, Any]

    @classmethod
    def load(
        cls, root: Path, prepared_sha256: str, manifest_sha256: str
    ) -> PreparedDataset:
        inputs = read_pinned_json(root / "inputs.json", prepared_sha256)
        if (
            inputs["schema"] != PREPARED_SCHEMA
            or inputs["manifest_sha256"] != manifest_sha256
        ):
            raise ValueError("Prepared inputs do not match the pinned release")
        return cls(root, prepared_sha256, inputs)

    def split(self, role: str) -> list[Clip]:
        return [self.clip(clip_id) for clip_id in self.inputs["splits"][role]]

    def clip(self, clip_id: str) -> Clip:
        row = self.inputs["clips"][clip_id]
        path = _within(self.root / "clips", row["path"])
        verify_file(path, row["sha256"])
        with np.load(path, allow_pickle=False) as arrays:
            motion = MotionFeatures(
                arrays["ball_m"],
                arrays["ball_valid"],
                arrays["players"],
                arrays["root_valid"],
                arrays["smpl_valid"],
                tuple(row["track_ids"]),
            )
            labels = Annotations(
                tuple(Event(**e) for e in row["events"]),
                arrays["coverage"],
                tuple(row.get("unknown_frames", ())),
            )
            refs = row["reference_events"]
            reference = (
                None
                if refs is None
                else Annotations(
                    tuple(Event(**e) for e in refs),
                    arrays["reference_coverage"],
                    tuple(row.get("reference_unknown_frames", ())),
                )
            )
        return Clip(clip_id, row["fps"], motion, labels, reference)
