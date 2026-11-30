"""Pinned SceneResult v5 identity inputs for an existing V4 ingest."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest
from math import isclose, isfinite
from pathlib import Path
from typing import Any

import numpy as np

from src.tennis_scene.analytics.hitter_v4 import FileRef
from src.tennis_scene.analytics.ingest.input_files import sha256_value
from src.tennis_scene.analytics.ingest.score_adapter import TIME_TOLERANCE_SEC
from src.tennis_scene.analytics.ingest.v4_reader import SPLITS
from src.tennis_scene.ball_event_labels import (
    EVENT_CLASSES_V4,
    EVENT_STATUS,
    EVENT_SUBTYPES_V4,
)
from src.tennis_scene.ball_event_schema import (
    BALL_EVENT_FIELDS,
    validate_ball_event_columns,
)
from src.tennis_scene.generate_dataset.manifest import split_clip_id
from src.tennis_scene.player_identity.sidecars import (
    PlayerIdentitySidecars,
    load_player_identity_sidecars,
)
from src.tennis_scene.player_identity_schema import PLAYER_IDENTITY_FIELDS
from src.tennis_scene.schema import SceneResult

EventSignature = tuple[str, int, str, str, str, int, int]


@dataclass(frozen=True)
class IdentityClip:
    clip_id: str
    split: str
    frames: int
    fps: float
    source_start_s: float
    source_end_s: float
    scene_index: FileRef
    scene: FileRef
    metadata: FileRef
    component: FileRef
    annotation_sha256: str

    def validate_ingest(self, row: Mapping[str, Any]) -> None:
        if (
            (row["split"], row["num_frames"], row["fps"], row["annotation_sha256"])
            != (self.split, self.frames, self.fps, self.annotation_sha256)
            or not isclose(
                row["global_start_sec"],
                self.source_start_s,
                rel_tol=0,
                abs_tol=TIME_TOLERANCE_SEC,
            )
            or not isclose(
                row["global_end_sec"],
                self.source_end_s,
                rel_tol=0,
                abs_tol=TIME_TOLERANCE_SEC,
            )
        ):
            raise ValueError(
                f"{self.clip_id}: ingest and identity benchmark timeline or annotation mismatch"
            )
        component = row["metadata_json"]["event_detection"]["sha256"]
        if component != self.component.sha256 or (
            row["scene_schema_version"] == 5
            and row["scene_npz_sha256"] != self.scene.sha256
        ):
            raise ValueError(
                f"{self.clip_id}: component or scene differs from ingest; ingest the rebuilt release by its own pin"
            )

    @contextmanager
    def open_archive(self) -> Iterator[np.lib.npyio.NpzFile]:
        with self.scene.path.open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != self.scene.sha256:
                raise ValueError(f"{self.clip_id}: v5 scene archive SHA-256 mismatch")
            handle.seek(0)
            with np.load(handle, allow_pickle=False) as archive:
                if len(set(archive.files)) != len(archive.files):
                    raise ValueError(f"{self.clip_id}: duplicate v5 array names")
                if (archive["num_frames"].shape, archive["fps"].shape) != ((), ()) or (
                    int(archive["num_frames"]),
                    float(archive["fps"]),
                ) != (self.frames, self.fps):
                    raise ValueError(
                        f"{self.clip_id}: v5 archive timeline disagrees with the manifest"
                    )
                yield archive

    def read_scene(
        self, sidecars: PlayerIdentitySidecars, *, external_auto_link: bool = False
    ) -> tuple[SceneResult, tuple[EventSignature, ...]]:
        metadata = self.metadata.read_json()
        if external_auto_link:
            metadata.pop("player_identities", None)
        events = metadata["ball_events"]
        if (
            events["source"] != "annotation"
            or events["version"] != 2
            or events["provenance"]["annotation_sha256"] != self.annotation_sha256
        ):
            raise ValueError(f"{self.clip_id}: expected matching V4 event annotations")
        # Read the identity, event and root arrays only. A scene can contain
        # hundreds of MB of meshes that neither validation nor S3 needs.
        with self.open_archive() as archive:
            root, valid = archive["player_position"], archive["player_valid"]
            if (
                root.ndim != 3
                or root.shape[1:] != (self.frames, 3)
                or root.dtype != np.float32
                or not np.isfinite(root).all()
                or valid.dtype != np.bool_
                or valid.shape != root.shape[:2]
            ):
                raise ValueError(
                    f"{self.clip_id}: invalid v5 player roots or validity mask"
                )
            arrays = {
                name: archive[name]
                for name in BALL_EVENT_FIELDS
                if name in archive.files
            }
            scene = SceneResult(
                num_frames=self.frames,
                fps=self.fps,
                width=int(archive["width"]),
                height=int(archive["height"]),
                court_kp=archive["court_kp"],
                court_vis=archive["court_vis"],
                player_position=root,
                player_yaw=archive["player_yaw"],
                player_valid=valid,
                player_track_ids=archive["player_track_ids"],
                metadata=metadata,
                **arrays,
                **({} if external_auto_link else {name: archive[name] for name in PLAYER_IDENTITY_FIELDS}),
            )
        if not external_auto_link:
            sidecars.validate_scene(self.clip_id, scene)
        validate_ball_event_columns(metadata, self.frames, arrays, version=5)
        signatures = self.event_signatures(arrays)
        return scene, signatures

    def event_signatures(self, arrays: Mapping[str, Any]) -> tuple[EventSignature, ...]:
        evidence = self.component.read_json()["payload"]["event_evidence"]["events"]
        columns = [
            arrays[f"ball_event_{name}"]
            for name in (
                "frame",
                "kind",
                "subtype",
                "status",
                "frame_uncertainty",
                "side",
            )
        ]
        decoded = {
            (int(frame), EVENT_CLASSES_V4[kind]): (
                EVENT_SUBTYPES_V4[subtype],
                EVENT_STATUS[status],
                int(uncertainty),
                int(side),
            )
            for frame, kind, subtype, status, uncertainty, side in zip(
                *columns, strict=True
            )
        }
        signatures: list[EventSignature] = []
        for row in evidence:
            frame, kind = row["frame"], row["kind"]
            values = decoded.pop((frame, kind), None)
            if (
                values is None
                or tuple(row[k] for k in ("subtype", "status", "frame_uncertainty"))
                != values[:3]
            ):
                raise ValueError(
                    f"{self.clip_id}: event evidence disagrees with the v5 archive"
                )
            signatures.append((row["source_event_id"], frame, kind, *values))
        if decoded:
            raise ValueError(
                f"{self.clip_id}: v5 event lacks an original source event ID"
            )
        return tuple(signatures)


@dataclass(frozen=True)
class IdentityBenchmark:
    dataset_id: str
    manifest_sha256: str
    sidecars: PlayerIdentitySidecars
    clips: dict[str, IdentityClip]

    @classmethod
    def load(
        cls, root: Path, manifest_sha256: str, *,
        sidecars: PlayerIdentitySidecars | None = None,
    ) -> IdentityBenchmark:
        root = root.resolve()
        pin = sha256_value(manifest_sha256, "identity benchmark manifest")
        manifest = FileRef(root / "manifest.json", pin).read_json()
        if (
            manifest["schema"] != "tennis_multiview_benchmark_v1"
            or manifest["scene_schema_version"] != 5
        ):
            raise ValueError("Expected a SceneResult v5 benchmark manifest")

        if sidecars is None:
            identity = manifest["player_identities"]
            registry = FileRef.from_manifest(root, identity["identity_registry"])
            links = FileRef.from_manifest(root, identity["player_identity_links"])
            sidecars = load_player_identity_sidecars(
                registry.path,
                links.path,
                registry_sha256=registry.sha256,
                links_sha256=links.sha256,
            )

        splits: dict[str, str] = {}
        for split in SPLITS:
            section = manifest["splits"][split]
            if len(section["clip_ids"]) != section["clips"]:
                raise ValueError(
                    f"Identity benchmark has an inconsistent {split} clip count"
                )
            for clip_id in section["clip_ids"]:
                if clip_id in splits:
                    raise ValueError(
                        f"Duplicate identity benchmark split entry: {clip_id}"
                    )
                splits[clip_id] = split

        clips = {}
        for row in manifest["clips"]:
            clip = _clip(root, row, splits)
            if clip.clip_id in clips:
                raise ValueError(f"Duplicate identity benchmark clip: {clip.clip_id}")
            clips[clip.clip_id] = clip
        if clips.keys() != splits.keys() or clips.keys() != sidecars.per_clip.keys():
            raise ValueError(
                "Identity benchmark clips differ from the split or sidecar inventory"
            )
        return cls(manifest["benchmark_id"].split("/")[0], pin, sidecars, clips)


def _clip(root: Path, row: dict[str, Any], splits: dict[str, str]) -> IdentityClip:
    clip_id, frames, fps = row["clip_id"], row["frames"], row["fps"]
    split_clip_id(clip_id)
    if type(frames) is not int or frames < 1 or not isfinite(fps) or fps <= 0:
        raise ValueError(f"{clip_id}: invalid identity benchmark clip timeline")
    source = FileRef.from_manifest(root, row["clip_json"]).read_json()
    start, end = source["global_start_sec"], source["global_end_sec"]
    if (
        (source["clip_id"], source["num_frames"], source["fps"])
        != (clip_id, frames, fps)
        or any(
            type(value) not in (int, float) or not isfinite(value)
            for value in (start, end)
        )
        or not 0 <= start < end
    ):
        raise ValueError(f"{clip_id}: invalid clip.json source timeline")
    index = FileRef.from_manifest(root, row["scene"])
    index_doc = index.read_json()
    export = index_doc["exports"]["scene"]
    index_root = index.path.parent
    if (
        index.path.name != "scene.json"
        or index_doc["schema"] != "tennis_scene_index_v1"
        or index_doc["source"]["clip_id"] != clip_id
        or index_doc["artifacts"]["event_detection"] != row["ball_events"]["component"]
        or export["inputs"]["event_detection"] != row["ball_events"]["component"]
    ):
        raise ValueError(f"{clip_id}: invalid v5 scene index lineage")
    exports = []
    for role in ("scene", "metadata"):
        reference = FileRef.from_manifest(
            root, row["exports"][f"scene/{role}"], within=index_root
        )
        if reference != FileRef.from_manifest(index_root, export["files"][role]):
            raise ValueError(f"{clip_id}: scene index and manifest disagree on {role}")
        exports.append(reference)
    scene, metadata = exports
    if scene.path.suffix != ".npz" or metadata.path != scene.path.with_suffix(
        ".metadata.json"
    ):
        raise ValueError(f"{clip_id}: invalid v5 archive and metadata paths")
    return IdentityClip(
        clip_id,
        splits[clip_id],
        frames,
        fps,
        float(start),
        float(end),
        index,
        scene,
        metadata,
        FileRef.from_manifest(index_root, row["ball_events"]["component"], within=root),
        sha256_value(row["ball_events"]["annotation_sha256"], "annotation_sha256"),
    )
