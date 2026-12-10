"""Read a video-scoped registry and its versioned SceneResult identity links."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict, cast

from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.tennis_scene.player_identity_schema import (
    PlayerIdentityRow,
    validate_identity_digest,
    validate_identity_link_fields,
    validate_identity_registry_fields,
    validate_player_identity_rows,
    validate_scene_player_identities,
)
from src.utils.inference_benchmark_inputs import read_pinned_json

if TYPE_CHECKING:
    from src.tennis_scene.match_manifest import MatchInventory
    from src.tennis_scene.schema import SceneResult

IDENTITY_REGISTRY_SCHEMA = "tennis_scene.identity_registry"
PLAYER_IDENTITY_LINKS_SCHEMA = "tennis_scene.player_identity_links"
_REGISTRY_FIELDS = ("identity_scope", "registry_version", "registry_ids")
IDENTITY_FEATURES_NODE = "player_identity_features"


def pipeline_identity_inputs_digest(inputs: Iterable[tuple[str, str, object]]) -> str:
    """Pin clip manifests and identity feature references in link order."""
    digest: str = document_digest(list(inputs))
    return digest


def identity_feature_reference(
    directory: Path, index: dict[str, Any], *, require_component_origin: bool = False,
) -> dict[str, Any]:
    """Verify production identity features were built from the active observations."""
    artifacts = index["artifacts"]
    reference = artifacts.get(IDENTITY_FEATURES_NODE)
    if reference is None:
        raise ValueError("Pipeline identity links require a pinned player_identity_features artifact")
    descriptor = read_component_descriptor(
        directory, reference, node=IDENTITY_FEATURES_NODE,
        source_sha256=index["source_sha256"],
    )
    if (
        descriptor.get("status") != "complete"
        or descriptor["output_schema"] != "clip_player_identity_features"
    ):
        raise ValueError("Pipeline identity links require completed identity features")
    if descriptor.get("dependencies", {}).get("scene") != artifacts["scene_assembly"]:
        raise ValueError("Identity features do not bind the active scene_assembly observations")
    if require_component_origin and (
        descriptor.get("provenance", {}).get("origin") != "component"
        or not isinstance(descriptor.get("identity"), dict)
        or descriptor.get("execution_key") != document_digest(descriptor["identity"])
        or descriptor["execution_key"] != reference.get("execution_key")
    ):
        raise ValueError("Detector window identity features require component execution provenance")
    return cast(dict[str, Any], reference)


class IdentityRegistryDocument(TypedDict):
    schema: str
    schema_version: int
    identity_scope: str
    registry_version: int
    registry_ids: list[str]


class VideoPlayerIdentityLink(PlayerIdentityRow):
    clip_id: str


class PlayerIdentityLinksDocument(IdentityRegistryDocument):
    source: str
    method: str
    margin_kind: str
    statuses: list[str]
    identity_registry_sha256: str
    base_manifest_sha256: str
    annotation_sha256: NotRequired[str]
    links: list[VideoPlayerIdentityLink]


@dataclass(frozen=True)
class PlayerIdentitySidecars:
    registry: IdentityRegistryDocument
    links: PlayerIdentityLinksDocument
    links_sha256: str
    per_clip: dict[str, list[PlayerIdentityRow]]

    def validate_scene(self, clip_id: str, scene: SceneResult) -> None:
        """Verify a published scene uses these links for the specified clip."""
        if (
            scene.schema_version != 5
            or scene.metadata.get("dataset_clip_id") != clip_id
            or clip_id not in self.per_clip
        ):
            raise ValueError(f"Player identity sidecars have no matching v5 scene for {clip_id}")
        validate_scene_player_identities(scene, version=5)
        expected = {
            "version": 1,
            "identity_scope": self.registry["identity_scope"],
            "registry_version": self.registry["registry_version"],
            "registry_ids": self.registry["registry_ids"],
            "source": self.links["source"],
            "method": self.links["method"],
            "margin_kind": self.links["margin_kind"],
            "statuses": self.links["statuses"],
            "links_manifest_sha256": self.links_sha256,
            "per_player": self.per_clip[clip_id],
        }
        identities = scene.metadata["player_identities"]
        for key, value in expected.items():
            if identities[key] != value:
                raise ValueError(f"Player identity sidecars disagree with {clip_id}: {key}")


def _read_document(path: Path, digest: str, schema: str) -> dict[str, Any]:
    document = read_pinned_json(path, digest)
    if (
        not isinstance(document, dict)
        or document.get("schema") != schema
        or type(document.get("schema_version")) is not int
        or document["schema_version"] != 1
    ):
        raise ValueError(f"Expected {schema} with schema_version 1 at {path}")
    return document


def load_player_identity_sidecars(
    registry_path: Path,
    links_path: Path,
    *,
    registry_sha256: str,
    links_sha256: str,
) -> PlayerIdentitySidecars:
    """Verify the pinned files, their registry reference and each clip's link rows."""
    registry = _read_document(registry_path, registry_sha256, IDENTITY_REGISTRY_SCHEMA)
    registry_ids = validate_identity_registry_fields(registry, location="identity_registry")
    links = _read_document(links_path, links_sha256, PLAYER_IDENTITY_LINKS_SCHEMA)
    validate_identity_registry_fields(links, location="player_identity_links")
    validate_identity_link_fields(links, location="player_identity_links")
    validate_identity_digest(links.get("base_manifest_sha256"), location="player_identity_links.base_manifest_sha256")
    if links["source"] == "annotation" or "annotation_sha256" in links:
        validate_identity_digest(links.get("annotation_sha256"), location="player_identity_links.annotation_sha256")
    if links.get("identity_registry_sha256") != registry_sha256 or any(
        links[key] != registry[key] for key in _REGISTRY_FIELDS
    ):
        raise ValueError("Player identity links disagree with their pinned registry")

    records = links.get("links")
    if not isinstance(records, list) or not records:
        raise ValueError("player_identity_links.links must be a non-empty list")
    by_clip: dict[str, list[dict[str, Any]]] = {}
    for entry in records:
        clip_id = entry.get("clip_id") if isinstance(entry, dict) else None
        if not isinstance(clip_id, str) or not clip_id.strip():
            raise ValueError("Each player identity link requires a non-empty clip_id")
        by_clip.setdefault(clip_id, []).append({
            name: value for name, value in entry.items() if name != "clip_id"
        })

    return PlayerIdentitySidecars(
        cast(IdentityRegistryDocument, registry),
        cast(PlayerIdentityLinksDocument, links),
        links_sha256,
        {
            clip_id: validate_player_identity_rows(
                entries, registry_ids, location=f"player_identity_links[{clip_id}]",
            )
            for clip_id, entries in by_clip.items()
        },
    )


def read_match_identity_sidecars(inventory: MatchInventory) -> PlayerIdentitySidecars:
    """Read the automatic identity links adopted by every clip in a match."""
    layout = inventory.layout
    digests = {
        inventory.read_json(layout.root / row["completion"]["path"]).get("player_identity_links_sha256")
        for row in inventory.clips.values()
    }
    if len(digests) != 1 or None in digests:
        raise ValueError("Reconstructed clips must adopt the same automatic identity links")
    [digest] = digests
    if not isinstance(digest, str):
        raise ValueError("Invalid automatic identity links SHA-256")
    validate_identity_digest(digest, location="match player identity links")
    directory = layout.player_identity_store / digest
    links = directory / "player_identity_links.json"
    registry = directory / "identity_registry.json"
    if inventory.reference(links)["sha256"] != digest:
        raise ValueError("Player identity links disagree with the match checksums")
    sidecars = load_player_identity_sidecars(
        registry, links, registry_sha256=inventory.reference(registry)["sha256"], links_sha256=digest,
    )
    if (
        sidecars.links["source"] != "auto_link"
        or sidecars.registry["identity_scope"] != layout.match_id
        or sidecars.per_clip.keys() != inventory.clips.keys()
    ):
        raise ValueError("Automatic identity links disagree with the match or clip inventory")
    return sidecars
