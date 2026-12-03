"""Resolve the immutable media and upstream revisions named by multiview-v5."""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import file_digest, sha256
from io import BufferedReader
from pathlib import Path
from typing import Any, BinaryIO, TypeVar

from src.tennis_scene.ball_events.annotation import (
    ANNOTATION_SCHEMA_FILENAME_V2,
    MEIJI_V3_MANIFEST_SHA256,
    annotation_path,
)
from src.tennis_scene.ball_events.meiji_benchmark import (
    ANNOTATION_SCHEMA_V2_SHA256,
    CLIP_IDS,
    SPLIT_SIZES,
    BenchmarkInputs,
    read_benchmark_sums,
)
from src.tennis_scene.multiview_pose.schema import FramePoseCandidates
from src.tennis_scene.multiview_scene.inputs import INPUT_NODE, RECIPE
from src.tennis_scene.multiview_scene.publication import PUBLICATION
from src.tennis_scene.multiview_tracking.schema import NODE as TRACK_NODE
from src.tennis_scene.multiview_tracking.schema import SCHEMA as TRACK_SCHEMA
from src.tennis_scene.multiview_tracking.schema import VERSION as TRACK_VERSION
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.orchestration.dataset_publication import (
    ANNOTATION_RELATIVE_DIR,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.video_artifact import validate_digest
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec, restore_type
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.tennis_scene.pipeline.storage.scene_pointers import stable_scene_pointers
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.inference_benchmark_inputs import read_pinned_json

V5_MANIFEST_SHA256 = "50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7"
V5_SUMS_SHA256 = "d9a1d0ce37955b811ee4550d9f4839bd0007ae891faba60a6653df98a8fa6e0b"
PROGRESS_SHA256 = "4686dc79649d7b16b9cc33fd13c6a9ad36776adf515796153886ddcecc95f426"
MANIFEST = Path("manifest.json")
SUMS = Path("SHA256SUMS")
_T = TypeVar("_T")


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def regular_file(root: Path, relative: Path | str) -> Path:
    path = root / relative
    if not path.is_relative_to(root) or path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing or non-regular pinned file: {path}")
    return path


@dataclass
class FileChecks:
    """Share SHA-256 work for hardlinked files within one invocation."""

    digests: dict[tuple[int, ...], str] = field(default_factory=dict)

    @contextmanager
    def open(self, path: Path, expected: str) -> Iterator[BinaryIO]:
        """Verify and expose the same open file, including on a cache hit."""
        with path.open("rb") as stream:
            self._check_open(stream, path, expected)
            yield stream

    def _check_open(self, stream: BufferedReader, path: Path, expected: str) -> None:
        def identity() -> tuple[int, ...]:
            stat = os.fstat(stream.fileno())
            return (
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            )

        key = identity()
        if key not in self.digests:
            actual = file_digest(stream, "sha256").hexdigest()
            if identity() != key:
                raise ValueError(f"File changed while reading its SHA-256: {path}")
            self.digests[key] = actual
        if self.digests[key] != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")
        stream.seek(0)

    def check(self, path: Path, expected: str) -> None:
        with self.open(path, expected):
            pass


@dataclass(frozen=True)
class PinnedArtifact:
    directory: Path
    reference: dict[str, Any]
    descriptor: dict[str, Any]

    @classmethod
    def read(
        cls,
        root: Path,
        reference: dict[str, Any],
        source_key: str,
        *,
        nodes: tuple[str, ...],
        checks: FileChecks | None = None,
    ) -> PinnedArtifact:
        path = regular_file(root, reference["path"])
        descriptor = read_component_descriptor(
            root, reference, node=None, source_sha256=source_key
        )
        if (
            descriptor["node"] not in nodes
            or descriptor["status"] != "complete"
            or descriptor["execution_key"] != reference["execution_key"]
            or document_digest(descriptor["identity"]) != reference["execution_key"]
        ):
            raise ValueError(f"Incomplete or inconsistent pinned artifact: {path}")
        if checks is not None:
            for name, array in descriptor["arrays"].items():
                if Path(name).name != name:
                    raise ValueError(f"Invalid pinned array name: {name}")
                checks.check(regular_file(path.parent, name), array["sha256"])
        return cls(path.parent, reference, descriptor)

    def load(self, output: type[_T]) -> _T:
        value: _T = ArtifactCodec(output).load(
            self.descriptor["payload"],
            self.directory,
            self.descriptor["arrays"],
        )
        return value


def read_published_tracking(
    root: Path, row: dict[str, Any], checks: FileChecks
) -> PinnedArtifact:
    """Read a V6 tracking revision using only the checksum-pinned release row."""
    reference = row["tracking"]
    if (reference["schema"], reference["version"]) != (TRACK_SCHEMA, TRACK_VERSION):
        raise ValueError("Expected the published multiview pose tracks contract")
    return PinnedArtifact.read(
        root,
        reference,
        row["scene"]["source_sha256"],
        nodes=(TRACK_NODE,),
        checks=checks,
    )


def _legacy_observations(
    root: Path, frozen_reference: dict[str, Any], legacy_sha256: str
) -> StoreReader:
    """Use the live pointers to locate the v5-pinned immutable generation."""
    index = regular_file(root, "scene.json")
    with stable_scene_pointers(root):
        active_bytes = index.read_bytes()
        active = json.loads(active_bytes)
        if active["artifacts"].get(INPUT_NODE) != frozen_reference:
            raise ValueError("The i2363 publication does not bind the frozen v5 inputs")
        revision = validate_digest(active[PUBLICATION])
        path = regular_file(root, f"updates/multiview_scene/{revision}.json")
        receipt = json.loads(path.read_bytes())
        if (
            receipt["revision"] != revision
            or receipt["after"]["scene.json"].encode("utf-8") != active_bytes
        ):
            raise ValueError(
                "The i2363 publication receipt disagrees with its live index"
            )
        legacy = receipt["before"]["scene.json"].encode("utf-8")
        if sha256(legacy).hexdigest() != legacy_sha256:
            raise ValueError("The i2363 legacy index SHA-256 disagrees with v5")
    return StoreReader(index, document=json.loads(legacy))


def split_membership(manifest: dict[str, Any]) -> dict[str, str]:
    splits = manifest["splits"]
    members = [
        (clip, split) for split in SPLIT_SIZES for clip in splits[split]["clip_ids"]
    ]
    if (
        Counter(clip for clip, _ in members) != Counter(CLIP_IDS)
        or {split: len(splits[split]["clip_ids"]) for split in SPLIT_SIZES}
        != SPLIT_SIZES
    ):
        raise ValueError("Expected the disjoint 47/11/11 Meiji v5 split")
    return dict(members)


@dataclass(frozen=True)
class FixedClip:
    row: dict[str, Any]
    source: ClipSource
    metadata: dict[str, Any]
    index: Path
    archive: Path
    frozen: PinnedArtifact
    events: PinnedArtifact
    pins: dict[str, Any]
    observations: Path
    candidate: PinnedArtifact
    appearance: dict[str, dict[str, Any]]

    @property
    def key(self) -> str:
        return str(self.source.clip_id)

    def candidates(self) -> FramePoseCandidates:
        value = self.candidate.load(FramePoseCandidates)
        if (
            value.camera_ids != self.source.camera_ids
            or len(value.frame_offsets) != self.source.num_frames + 1
        ):
            raise ValueError(f"{self.key}: candidate camera/frame axes differ from v5")
        return value

    def source_range(self) -> dict[str, Any]:
        return {
            "global_start_sec": self.metadata["global_start_sec"],
            "global_end_sec": self.metadata["global_end_sec"],
            "cameras": [
                {
                    key: row[key]
                    for key in (
                        "camera_id",
                        "source_fps",
                        "source_frame_start",
                        "source_frame_end",
                    )
                }
                for row in self.metadata["cameras"]
            ],
        }


@dataclass(frozen=True)
class FixedInputs:
    v5: BenchmarkInputs
    progress: dict[str, Any]
    dataset: Path
    candidates: Path
    annotation_dir: Path
    annotation_manifest: Path
    splits: dict[str, str]
    checks: FileChecks

    @classmethod
    def read(
        cls,
        base: Path,
        progress: Path,
        dataset: Path,
        candidates: Path,
        annotations: Path,
        annotation_manifest: Path,
    ) -> FixedInputs:
        base = base.resolve()
        manifest = read_pinned_json(regular_file(base, MANIFEST), V5_MANIFEST_SHA256)
        files = read_benchmark_sums(
            regular_file(base, SUMS), expected_sha256=V5_SUMS_SHA256
        )
        if (
            manifest["benchmark_id"] != "meiji_4cam/multiview-v5"
            or manifest["scene_schema_version"] != 5
            or tuple(row["clip_id"] for row in manifest["clips"]) != CLIP_IDS
            or files.get(MANIFEST) != V5_MANIFEST_SHA256
        ):
            raise ValueError("Expected the fixed 69-clip Meiji multiview-v5 manifest")
        saved = read_pinned_json(progress, PROGRESS_SHA256)
        if (saved["schema"], saved["dataset_id"], saved["video_id"]) != (
            "tennis_scene_video_batch_v1",
            "meiji_4cam",
            "video_000",
        ) or saved["clips"].keys() != set(CLIP_IDS):
            raise ValueError("Saved i2363 batch and Meiji v5 clip inventory disagree")
        checks = FileChecks()
        checks.check(annotation_manifest, MEIJI_V3_MANIFEST_SHA256)
        checks.check(
            annotations / ANNOTATION_SCHEMA_FILENAME_V2, ANNOTATION_SCHEMA_V2_SHA256
        )
        return cls(
            BenchmarkInputs(base, manifest, files),
            saved,
            dataset.resolve(),
            candidates.resolve(),
            annotations.resolve(),
            annotation_manifest.resolve(),
            split_membership(manifest),
            checks,
        )

    def select(self, selection: list[str] | None) -> list[dict[str, Any]]:
        if selection is not None and (
            not selection
            or len(set(selection)) != len(selection)
            or not set(selection) <= set(CLIP_IDS)
        ):
            raise ValueError(
                "Select distinct Meiji clips by full video_000/clip_NNN ID"
            )
        return [
            row
            for row in self.v5.manifest["clips"]
            if selection is None or row["clip_id"] in selection
        ]

    def _release_path(self, reference: dict[str, Any]) -> Path:
        relative = Path(reference["path"])
        if self.v5.files.get(relative) != reference["sha256"]:
            raise ValueError(f"v5 manifest and SHA256SUMS disagree: {relative}")
        return regular_file(self.v5.root, relative)

    def release_file(self, reference: dict[str, Any]) -> Path:
        path = self._release_path(reference)
        self.checks.check(path, reference["sha256"])
        return path

    def read_clip(
        self, row: dict[str, Any], *, verify_upstream: bool = True
    ) -> FixedClip:
        key = row["clip_id"]
        try:
            return self._read_clip(row, verify_upstream=verify_upstream)
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{key}: {error}") from error

    def _clip_documents(
        self, row: dict[str, Any]
    ) -> tuple[Path, Path, dict[str, Any], dict[str, Any]]:
        index_path = self._release_path(row["scene"])
        clip_json = self._release_path(row["clip_json"])
        index = read_pinned_json(index_path, row["scene"]["sha256"])
        metadata = read_pinned_json(clip_json, row["clip_json"]["sha256"])
        self.v5.clip_paths(row, documents=(index, metadata))
        return index_path, clip_json, index, metadata

    def _read_clip(self, row: dict[str, Any], *, verify_upstream: bool) -> FixedClip:
        index_path, clip_json, index, metadata = self._clip_documents(row)
        source_key = row["scene"]["source_sha256"]
        if document_digest(index["source"]) != source_key:
            raise ValueError("v5 source identity mismatch")
        source: ClipSource = restore_type(index["source"], ClipSource)
        clip_root = (
            self.dataset
            / clip_json.relative_to(self.v5.root).relative_to("videos").parent
        )
        self.checks.check(
            regular_file(clip_root, "clip.json"), row["clip_json"]["sha256"]
        )
        for video, record, cut in zip(
            source.videos, row["cameras"], metadata["cameras"], strict=True
        ):
            self.release_file(record)
            upstream = regular_file(clip_root, cut["video"])
            if cut["camera_id"] != video.camera_id:
                raise ValueError(
                    f"Recorded video camera disagrees with the i2363 clip: {video.camera_id}"
                )
            self.checks.check(upstream, video.sha256)
            self.checks.check(video.path, video.sha256)
            if (
                cut["source_frame_end"] + 1 - cut["source_frame_start"]
                != source.num_frames
            ):
                raise ValueError(f"Invalid original frame range: {video.camera_id}")
        self.checks.check(
            annotation_path(self.annotation_dir, source.clip_id),
            row["ball_events"]["annotation_sha256"],
        )
        archive = self.release_file(row["exports"]["scene/scene"])
        self.release_file(row["exports"]["scene/metadata"])
        checks = self.checks if verify_upstream else None
        frozen = PinnedArtifact.read(
            index_path.parent,
            index["artifacts"][INPUT_NODE],
            source_key,
            nodes=(INPUT_NODE,),
            checks=checks,
        )
        pins = frozen.descriptor["identity"]["pins"]
        if (
            pins != frozen.descriptor["payload"]["pins"]
            or pins["source_sha256"] != source_key
            or pins["recipe"] != RECIPE
        ):
            raise ValueError(
                "v5 multiview_scene_inputs pins disagree with its source or payload"
            )
        event_ref = row["ball_events"]["component"]
        if event_ref != index["artifacts"]["event_detection"]:
            raise ValueError("v5 scene does not adopt the pinned event annotation")
        events = PinnedArtifact.read(
            index_path.parent, event_ref, source_key, nodes=("event_detection",)
        )
        if (
            events.descriptor["identity"]["settings"]["annotation_sha256"]
            != row["ball_events"]["annotation_sha256"]
        ):
            raise ValueError("v5 event component uses a different annotation")

        observation_root = clip_root / ANNOTATION_RELATIVE_DIR
        legacy = _legacy_observations(
            observation_root, frozen.reference, pins["legacy_index_sha256"]
        )
        if (
            legacy.source_sha256 != source_key
            or legacy.references["scene_assembly"] != pins["legacy_scene"]
            or INPUT_NODE in legacy.references
            or PUBLICATION in legacy.document
        ):
            raise ValueError(
                "The original i2363 scene disagrees with v5's pinned legacy index"
            )
        appearance = {
            f"person_appearance_features/{camera}": legacy.references[
                f"person_appearance_features/{camera}"
            ]
            for camera in source.camera_ids
        }
        if any(
            legacy.references.get(node) != ref
            for node, ref in pins["observations"].items()
        ):
            raise ValueError("The i2363 observation references disagree with v5")
        if pins["calibration"] != pins["observations"]["court_calibration"]:
            raise ValueError("The v5 local court calibration references disagree")
        refs = {
            **pins["observations"],
            **appearance,
            "camera_alignment": pins["alignment"],
            "ball_triangulation": pins["ball"],
        }
        if verify_upstream:
            for node, ref in refs.items():
                names = (
                    (node, "external_ball_camera_geometry")
                    if node == "camera_alignment"
                    else (node,)
                )
                artifact = PinnedArtifact.read(
                    observation_root, ref, source_key, nodes=names, checks=checks
                )
                if node.startswith("person_appearance_features/"):
                    camera = node.split("/")[1]
                    if artifact.descriptor["dependencies"] != {
                        "detections": refs[f"person_detection/{camera}"]
                    }:
                        raise ValueError(
                            f"Appearance and pinned detection rows disagree: {camera}"
                        )

        # v5 pins a historical component revision. The live i2444 pointer can drift.
        candidate = PinnedArtifact.read(
            self.candidates / source.clip_id,
            pins["candidates"],
            source_key,
            nodes=("multiview_pose", "frame_pose_candidates"),
            checks=checks,
        )
        if candidate.descriptor["provenance"]["observations"] != pins["observations"]:
            raise ValueError(
                "The i2444 candidate descriptor uses different i2363 observations"
            )
        return FixedClip(
            row,
            source,
            metadata,
            index_path,
            archive,
            frozen,
            events,
            pins,
            observation_root,
            candidate,
            appearance,
        )
