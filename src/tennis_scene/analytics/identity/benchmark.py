"""Identity and event observations from a reconstructed match."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest
from math import isclose
from pathlib import Path
from typing import Any

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.ingest.score_adapter import TIME_TOLERANCE_SEC
from src.tennis_scene.ball_event_labels import (
    EVENT_CLASSES_V4,
    EVENT_STATUS,
    EVENT_SUBTYPES_V4,
)
from src.tennis_scene.ball_event_schema import (
    BALL_EVENT_FIELDS,
    validate_ball_event_columns,
)
from src.tennis_scene.match_manifest import read_match_inventory
from src.tennis_scene.player_identity.sidecars import (
    PlayerIdentitySidecars,
    read_match_identity_sidecars,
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
            raise ValueError(f"{self.clip_id}: expected matching detailed event annotations")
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
        inventory = read_match_inventory(root, manifest_sha256=manifest_sha256)
        release = read_annotated_match(root, manifest_sha256=manifest_sha256)
        if release.scene_schema_version != 5:
            raise ValueError("Identity reads require the adopted scene to include player IDs")
        if sidecars is None:
            sidecars = read_match_identity_sidecars(inventory)
        if sidecars.registry["identity_scope"] != inventory.layout.match_id:
            raise ValueError("Identity links belong to a different match")

        clips = {}
        for clip in release.clips:
            provenance = clip.provenance
            clips[clip.clip_id] = IdentityClip(
                clip.clip_id, clip.split, clip.clip.num_frames, clip.clip.fps,
                clip.global_start_sec, clip.global_end_sec,
                FileRef.from_manifest(inventory.layout.root, provenance["scene_index"]),
                FileRef.from_manifest(inventory.layout.root, provenance["scene_npz"]),
                FileRef.from_manifest(inventory.layout.root, provenance["scene_metadata"]),
                FileRef.from_manifest(inventory.layout.root, provenance["event_detection"]),
                provenance["annotation_provenance"]["annotation_sha256"],
            )
        if clips.keys() != sidecars.per_clip.keys():
            raise ValueError("Identity links and reconstructed clips have different inventories")
        return cls(inventory.layout.match_id, inventory.manifest_sha256, sidecars, clips)
