"""Write pinned auto-link sidecars and add identity columns to a v4 scene."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from src.tennis_scene.ball_event_schema import validate_scene_ball_events
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.player_identity.linking import LinkingResult, PlayerLink
from src.tennis_scene.player_identity.linking_config import (
    WINDOW_CLUSTERING,
    PlayerIdentityLinkingConfig,
)
from src.tennis_scene.player_identity.sidecars import (
    IDENTITY_REGISTRY_SCHEMA,
    PLAYER_IDENTITY_LINKS_SCHEMA,
    PlayerIdentitySidecars,
    load_player_identity_sidecars,
    pipeline_identity_inputs_digest,
)
from src.tennis_scene.player_identity_schema import (
    PLAYER_IDENTITY_STATUSES,
    PlayerIdentityRow,
    validate_identity_digest,
)
from src.tennis_scene.schema import SceneResult, validate_scene_result_arrays
from src.utils.checksum import dual_sha256
from src.utils.io import json_value, write_json_atomic

REGISTRY_FILE = "identity_registry.json"
LINKS_FILE = "player_identity_links.json"
GALLERY_FILE = "identity_gallery.json"


@dataclass(frozen=True)
class IdentitySidecarDigests:
    registry_sha256: str
    links_sha256: str
    gallery_sha256: str

    def open(self, directory: Path) -> PlayerIdentitySidecars:
        return load_player_identity_sidecars(directory / REGISTRY_FILE, directory / LINKS_FILE,
                                             registry_sha256=self.registry_sha256, links_sha256=self.links_sha256)


def _row(position: int, link: PlayerLink) -> PlayerIdentityRow:
    return {
        "local_player_index": position, "player_track_id": link.track_id, "status": link.status,
        "global_player_id": link.global_player_id, "purity": "pure" if link.status == "accepted" else "unknown",
        "frame_intervals": [], "reason": link.reason,
    }


def write_identity_outputs(directory: Path, result: LinkingResult, config: PlayerIdentityLinkingConfig, *,
                           base_manifest_sha256: str,
                           tracking_sha256: str | None = None,
                           identity_inputs_sha256: str | None = None) -> IdentitySidecarDigests:
    validate_identity_digest(base_manifest_sha256, location="base_manifest_sha256")
    provenance: dict[str, str] = {}
    if tracking_sha256 is not None or identity_inputs_sha256 is not None:
        validate_identity_digest(tracking_sha256, location="tracking_sha256")
        validate_identity_digest(identity_inputs_sha256, location="identity_inputs_sha256")
        assert tracking_sha256 is not None and identity_inputs_sha256 is not None
        provenance = {
            "source": "auto_link", "tracking_sha256": tracking_sha256,
            "identity_inputs_sha256": identity_inputs_sha256,
        }
    common = {
        "schema_version": 1, "identity_scope": result.gallery.identity_scope,
        "registry_version": result.gallery.registry_version, "registry_ids": list(result.gallery.registry_ids),
    }
    registry_path, links_path, gallery_path = (directory / name for name in (REGISTRY_FILE, LINKS_FILE, GALLERY_FILE))
    write_json_atomic(registry_path, {"schema": IDENTITY_REGISTRY_SCHEMA, **common, **provenance})
    write_json_atomic(gallery_path, {**result.gallery.document(), **provenance})
    registry_digest, gallery_digest = dual_sha256(registry_path), dual_sha256(gallery_path)
    window = config.scope_mode == WINDOW_CLUSTERING
    write_json_atomic(links_path, {
        "schema": PLAYER_IDENTITY_LINKS_SCHEMA, **common,
        "source": "auto_link", "method": f"player_identity_linking/{config.encoder}/{config.scope_mode}",
        "margin_kind": "none" if window else config.margin_mode, "statuses": list(PLAYER_IDENTITY_STATUSES),
        "identity_registry_sha256": registry_digest, "base_manifest_sha256": base_manifest_sha256,
        "identity_gallery_sha256": gallery_digest,
        "feature_identity": result.gallery.feature_identity, "anchor_clip_id": result.anchor_clip_id,
        "settings": identity_link_settings(config),
        **provenance,
        "decision_scores_sha256": document_digest(result.links),
        "links": [{"clip_id": clip, **_row(p, item)}
                  for clip, decisions in result.links.items() for p, item in enumerate(decisions)],
    })
    digests = IdentitySidecarDigests(registry_digest, dual_sha256(links_path), gallery_digest)
    digests.open(directory)
    return digests


def identity_link_settings(config: PlayerIdentityLinkingConfig) -> dict[str, Any]:
    """The complete settings recorded in the standard links document."""
    settings: dict[str, Any] = json_value(config)
    settings.pop("external_registry")
    if config.scope_mode != WINDOW_CLUSTERING:
        settings.update(min_score=config.min_score, min_margin=config.min_margin)
    return settings


def write_pipeline_identity_outputs(
    directory: Path,
    result: LinkingResult,
    config: PlayerIdentityLinkingConfig,
    *,
    inputs: Mapping[str, tuple[str, object]],
) -> IdentitySidecarDigests:
    if inputs.keys() != result.links.keys():
        raise ValueError("Identity feature inputs must cover the linked clip inventory")
    digest = pipeline_identity_inputs_digest(
        (clip_id, *inputs[clip_id]) for clip_id in result.links
    )
    return write_identity_outputs(directory, result, config, base_manifest_sha256=digest)


def promote_scene(scene: SceneResult, sidecars: PlayerIdentitySidecars, links: tuple[PlayerLink, ...]) -> SceneResult:
    """Extend a scene without changing its track order or event format."""
    clip_id = scene.metadata.get("dataset_clip_id")
    if scene.schema_version not in (3, 4) or not isinstance(clip_id, str) or clip_id not in sidecars.per_clip:
        raise ValueError("Gallery output must extend a matching SceneResult v3 or v4")
    validate_scene_ball_events(scene, version=scene.schema_version)
    ids = scene.player_track_ids
    per_player = [_row(p, item) for p, item in enumerate(links)]
    if ids is None or ids.tolist() != [item.track_id for item in links] or per_player != sidecars.per_clip[clip_id]:
        raise ValueError(f"{clip_id}: identity decisions disagree with the exported scene's P axis or sidecar")
    registry = sidecars.registry["registry_ids"]
    slots = {gid: i for i, gid in enumerate(registry)}
    indices = np.asarray([slots[item.global_player_id] if item.global_player_id else -1 for item in links], np.int32)
    result = replace(
        scene,
        metadata={**scene.metadata, "scene_schema_version": 5, "player_identities": {
            "version": 1, "identity_scope": sidecars.registry["identity_scope"], "source": "auto_link",
            "registry_version": sidecars.registry["registry_version"], "registry_ids": registry,
            "method": sidecars.links["method"], "margin_kind": sidecars.links["margin_kind"],
            "statuses": list(PLAYER_IDENTITY_STATUSES), "per_player": per_player,
            "links_manifest_sha256": sidecars.links_sha256,
        }},
        player_global_id_index=indices,
        player_identity_status=np.asarray([PLAYER_IDENTITY_STATUSES.index(item.status) for item in links], np.uint8),
        player_identity_score=np.asarray([item.score for item in links], np.float32),
        player_identity_margin=np.asarray([item.margin for item in links], np.float32),
        player_frame_global_id_index=np.repeat(indices[:, None], scene.num_frames, axis=1),
    )
    validate_scene_result_arrays(result)
    sidecars.validate_scene(clip_id, result)
    return result
