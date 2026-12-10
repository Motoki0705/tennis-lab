"""Read score-free observations and player links from a reconstructed match."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.hitter import HitterScene
from src.tennis_scene.analytics.identity.pairs import (
    IdentitySpan,
    sidecar_identity_spans,
)
from src.tennis_scene.analytics.ingest.annotation import AnnotatedClip, AnnotatedMatch
from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.point_outcome.inputs import (
    read_observations,
    read_unlabeled_observations,
    reconstruction_row,
)
from src.tennis_scene.ball_events.observations import PLAYER_LANDMARKS, PlayerEvidence
from src.tennis_scene.evaluation.match import read_player_identity_reference
from src.tennis_scene.match_manifest import MatchInventory, read_match_inventory
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.tennis_scene.player_identity.sidecars import (
    IDENTITY_REGISTRY_SCHEMA,
    PLAYER_IDENTITY_LINKS_SCHEMA,
    IdentityRegistryDocument,
    PlayerIdentityLinksDocument,
    PlayerIdentitySidecars,
    VideoPlayerIdentityLink,
    read_match_identity_sidecars,
)
from src.tennis_scene.player_identity_schema import validate_player_identity_rows

IdentityCondition = Literal["gt_id", "match_default"]
IDENTITY_CONDITIONS: tuple[IdentityCondition, ...] = ("gt_id", "match_default")


@dataclass(frozen=True, slots=True)
class IdentityInput:
    condition: IdentityCondition
    sidecars: PlayerIdentitySidecars
    pins: dict[str, str]


@dataclass(frozen=True, slots=True)
class FrozenWindow:
    timeline: AnnotatedClip
    scene: HitterScene
    identities: list[IdentitySpan]
    placed: NDArray[np.bool_] | None
    pins: dict[str, str]


@dataclass(frozen=True, slots=True)
class FrozenInputs:
    inventory: MatchInventory
    release: AnnotatedMatch

    @property
    def root(self) -> Path:
        root: Path = self.inventory.layout.root
        return root

    @classmethod
    def read(cls, root: Path, manifest_sha256: str | None = None) -> FrozenInputs:
        inventory = read_match_inventory(root, manifest_sha256=manifest_sha256)
        return cls(inventory, read_annotated_match(root, manifest_sha256=inventory.manifest_sha256))

    def identity(self, condition: IdentityCondition) -> IdentityInput:
        if condition == "match_default":
            sidecars = read_match_identity_sidecars(self.inventory)
            return IdentityInput(
                condition, sidecars, {
                    "identity_registry": sidecars.links["identity_registry_sha256"],
                    "identity_links": sidecars.links_sha256,
                },
            )
        if condition != "gt_id":
            raise ValueError(f"Unknown identity condition: {condition}")
        return self._reference_identity()

    def _reference_identity(self) -> IdentityInput:
        layout = self.inventory.layout
        digest = self.inventory.verify_file(layout.evaluation_player_identity_json)
        reference = read_player_identity_reference(layout)
        per_clip = {}
        links: list[VideoPlayerIdentityLink] = []
        for clip in self.release.clips:
            name = layout.clip_name(clip.clip_id)
            expected = reference.clips[name]
            root, index = self.inventory.scene_index(clip.clip_id)
            tracking = index["artifacts"]["multiview_tracking"]
            descriptor = read_component_descriptor(
                root, tracking, node="multiview_tracking", source_sha256=index["source_sha256"]
            )
            source = descriptor["provenance"]
            if expected.num_frames != clip.clip.num_frames or (
                expected.tracking_artifact_id, expected.tracking_sha256
            ) not in (
                (tracking["artifact_id"], tracking["sha256"]),
                (source.get("original_artifact_id"), source.get("original_artifact_sha256")),
            ):
                raise ValueError(f"{clip.clip_id}: evaluation identity refers to different tracking")
            rows = validate_player_identity_rows(
                expected.per_player, reference.registry_ids, frames=expected.num_frames,
                location=clip.clip_id,
            )
            per_clip[clip.clip_id] = rows
            links.extend(VideoPlayerIdentityLink(clip_id=clip.clip_id, **row) for row in rows)
        registry = IdentityRegistryDocument(
            schema=IDENTITY_REGISTRY_SCHEMA,
            schema_version=reference.schema_version,
            identity_scope=layout.match_id,
            registry_version=1,
            registry_ids=reference.registry_ids,
        )
        document: PlayerIdentityLinksDocument = {
            **registry,
            "schema": PLAYER_IDENTITY_LINKS_SCHEMA,
            "source": reference.source,
            "method": reference.method,
            "margin_kind": "none",
            "statuses": sorted({row["status"] for row in links}),
            "base_manifest_sha256": self.inventory.manifest_sha256,
            "identity_registry_sha256": digest,
            "annotation_sha256": reference.source_annotation_sha256,
            "links": links,
        }
        sidecars = PlayerIdentitySidecars(registry, document, digest, per_clip)
        return IdentityInput("gt_id", sidecars, {"evaluation_identity": digest})


    def windows(
        self, identity: IdentityInput, *, with_wrists: bool = True
    ) -> Iterator[FrozenWindow]:
        clips = sorted(
            self.release.clips, key=lambda clip: (clip.global_start_sec, clip.clip_id)
        )
        for clip in clips:
            row = reconstruction_row(clip)
            placed = None
            if with_wrists:
                observed = read_unlabeled_observations(
                    self.root,
                    row,
                    extra_columns=("player_smpl_valid",),
                    required_scene_version=2,
                )
                scene = observed.hitter_scene()
                mask = observed.arrays["player_smpl_valid"]
                if (
                    mask.shape != scene.players.valid.shape[:2]
                    or mask.dtype != np.bool_
                ):
                    raise ValueError(f"{clip.clip_id}: invalid body-placement mask")
                placed = mask
            else:
                observed = read_observations(
                    self.root,
                    row,
                    with_players=False,
                    extra_columns=(
                        "player_position",
                        "player_valid",
                        "player_track_ids",
                    ),
                )
                arrays = observed.arrays
                roots = arrays["player_position"]
                root_mask = arrays["player_valid"]
                ids = arrays["player_track_ids"]
                if (
                    roots.shape[1:] != (observed.frames, 3)
                    or roots.dtype != np.float32
                    or root_mask.shape != roots.shape[:2]
                    or root_mask.dtype != np.bool_
                ):
                    raise ValueError(f"{clip.clip_id}: invalid player root arrays")
                shape = (*roots.shape[:2], len(PLAYER_LANDMARKS))
                positions: NDArray[np.float32] = np.zeros((*shape, 3), dtype=np.float32)
                valid: NDArray[np.bool_] = np.zeros(shape, dtype=np.bool_)
                positions[:, :, 0] = roots
                valid[:, :, 0] = root_mask
                scene = HitterScene(
                    arrays["ball_3d"],
                    arrays["ball_3d_valid"],
                    PlayerEvidence(positions, valid, ids),
                    observed.fps,
                )
            ids = scene.players.track_ids
            if ids is None or len(ids) not in (2, 4):
                raise ValueError(f"{clip.clip_id}: expected a singles or doubles P axis")
            yield FrozenWindow(
                clip,
                scene,
                sidecar_identity_spans(
                    clip.clip_id, observed.frames, ids.tolist(), identity.sidecars
                ),
                placed,
                {
                    "clip": row["clip_json"]["sha256"],
                    "scene_index": row["scene"]["sha256"],
                    "scene_assembly": observed.assembly_sha256,
                    "event_detection": row["ball_events"]["component"]["sha256"],
                    "event_annotation": row["ball_events"]["annotation_sha256"],
                },
            )
