"""Prepare and verify Meiji T2 identity sidecars at the release boundary."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from src.tennis_scene.player_identity.meiji_benchmark import (
    GROUND_TRUTH_SHA256,
    IDENTITY_SCOPE,
    LINKS_PATH,
    REGISTRY_IDS,
    REGISTRY_PATH,
)
from src.tennis_scene.player_identity.meiji_tracking_inputs import (
    V5_MANIFEST_SHA256,
    separate_identity_output,
)
from src.tennis_scene.player_identity.sidecars import (
    IDENTITY_REGISTRY_SCHEMA,
    PLAYER_IDENTITY_LINKS_SCHEMA,
    PlayerIdentitySidecars,
    load_player_identity_sidecars,
)
from src.tennis_scene.player_identity_schema import (
    PLAYER_IDENTITY_STATUSES,
    validate_identity_digest,
    validate_identity_link_fields,
    validate_identity_registry_fields,
    validate_player_identity_rows,
)
from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

TrackingPins = dict[str, tuple[str, str]]


def tracking_pins(rows: Iterable[tuple[str, str, str]]) -> TrackingPins:
    """Check and index (clip ID, tracking artifact ID, descriptor SHA-256)."""
    pins = {}
    for clip_id, artifact_id, sha256 in rows:
        if not isinstance(clip_id, str) or not clip_id or clip_id in pins:
            raise ValueError("Tracking provenance requires distinct named clips")
        validate_identity_digest(
            artifact_id, location=f"{clip_id} tracking artifact ID"
        )
        validate_identity_digest(sha256, location=f"{clip_id} tracking SHA-256")
        pins[clip_id] = artifact_id, sha256
    if not pins:
        raise ValueError("Tracking provenance requires at least one clip")
    return pins


def read_reviewed_annotation(
    path: Path,
    sha256: str,
    *,
    visual_review_sha256: str,
) -> dict[str, Any]:
    """Read the GT output against the independent decision pin supplied by the caller."""
    validate_identity_digest(sha256, location="tracking annotation SHA-256")
    validate_identity_digest(visual_review_sha256, location="visual review SHA-256")
    document: dict[str, Any] = read_pinned_json(path, sha256)
    if (
        document.get("schema_version") != 2
        or document.get("benchmark_version") != "multiview-v6"
        or document.get("base_manifest_sha256") != V5_MANIFEST_SHA256
        or document.get("identity_scope") != IDENTITY_SCOPE
        or document.get("source") != "annotation"
        or document.get("annotation_sha256") != GROUND_TRUTH_SHA256
        or document.get("reid_model_independence") is not True
        or document.get("visual_review_sha256") != visual_review_sha256
        or document.get("margin_kind") != "none"
    ):
        raise ValueError(
            "Tracking annotation must contain the fixed visual review SHA-256"
        )
    validate_identity_digest(
        document.get("review_bundle_sha256"), location="annotation review bundle"
    )
    validate_identity_digest(
        document.get("tracking_sha256"), location="annotation tracking inventory"
    )
    validate_identity_link_fields(document, location="tracking annotation")
    registry = validate_identity_registry_fields(
        document, location="tracking annotation"
    )
    if registry != list(REGISTRY_IDS):
        raise ValueError("Tracking annotation must use the Meiji GT registry")
    return document


def annotation_tracking_pins(document: dict[str, Any]) -> TrackingPins:
    return tracking_pins(
        (clip["clip_id"], clip["tracking_artifact_id"], clip["tracking_sha256"])
        for clip in document["clips"].values()
    )


def input_tracking_pins(document: dict[str, Any]) -> TrackingPins:
    return tracking_pins(
        (clip_id, record["tracking_artifact_id"], record["tracking_sha256"])
        for clip_id, record in document["clips"].items()
    )


def read_auto_link_inputs(
    path: Path, sidecars: PlayerIdentitySidecars
) -> dict[str, Any]:
    """Verify the byte digest of the receipt bound into the standard links."""
    links: Mapping[str, Any] = sidecars.links
    expected = links.get("identity_inputs_sha256")
    validate_identity_digest(expected, location="auto-link inputs SHA-256")
    inputs: dict[str, Any] = read_pinned_json(path, expected)
    if (
        links["source"] != "auto_link"
        or inputs.get("schema_version") != 2
        or inputs.get("source") != "auto_link"
        or inputs.get("preset") != "match_default"
        or inputs.get("tracking_sha256") != links.get("tracking_sha256")
        or input_tracking_pins(inputs).keys() != sidecars.per_clip.keys()
    ):
        raise ValueError(
            "Auto-link input receipt disagrees with the linked clip inventory"
        )
    for key in (
        "tracking_sha256",
        "annotation_file_sha256",
        "visual_review_sha256",
        "review_bundle_sha256",
    ):
        validate_identity_digest(inputs.get(key), location=f"auto-link inputs.{key}")
    return inputs


def validate_release_tracking(
    manifest: Path,
    manifest_sha256: str,
    expected: TrackingPins,
    *,
    annotation_sha256: str,
) -> None:
    """Compare all recorded tracking references to those in a pinned V6 manifest."""
    validate_identity_digest(manifest_sha256, location="release manifest SHA-256")
    document = read_pinned_json(manifest, manifest_sha256)
    if (
        document.get("benchmark_id") != "meiji_4cam/multiview-v6"
        or document.get("scene_schema_version") != 5
        or document.get("pilot") is not False
    ):
        raise ValueError("Expected the published Meiji v6 identity manifest")
    actual = tracking_pins(
        (clip["clip_id"], clip["tracking"]["artifact_id"], clip["tracking"]["sha256"])
        for clip in document["clips"]
    )
    if actual != expected:
        changed = sorted(
            key
            for key in actual.keys() | expected.keys()
            if actual.get(key) != expected.get(key)
        )
        raise ValueError(
            f"Release tracking references differ from auto-link inputs: {', '.join(changed)}"
        )
    if document["player_identities"]["annotation_sha256"] != annotation_sha256:
        raise ValueError("Release uses a different reviewed tracking annotation")


def validate_published_auto_links(
    sidecars: PlayerIdentitySidecars,
    inputs_path: Path,
    manifest: Path,
    *,
    manifest_sha256: str,
) -> dict[str, Any]:
    """Check an automatic sidecar immediately before adoption beside a release."""
    if sidecars.links["base_manifest_sha256"] != manifest_sha256:
        raise ValueError("Auto-link sidecar belongs to a different release manifest")
    inputs = read_auto_link_inputs(inputs_path, sidecars)
    validate_release_tracking(
        manifest,
        manifest_sha256,
        input_tracking_pins(inputs),
        annotation_sha256=inputs["annotation_file_sha256"],
    )
    return inputs


def write_tracking_annotation_sidecars(
    release_root: Path,
    annotation: Path,
    *,
    annotation_sha256: str,
    visual_review_sha256: str,
) -> tuple[dict[str, Any], PlayerIdentitySidecars]:
    """Write the standard annotation sidecars and return the identity manifest fields."""
    release_root = separate_identity_output(release_root, annotation)
    manifest = release_root / "manifest.json"
    if manifest.is_file():
        existing = json.loads(manifest.read_bytes())
        if existing.get("benchmark_id") in {
            "meiji_4cam/multiview-v4",
            "meiji_4cam/multiview-v5",
        }:
            raise ValueError("Write T2 annotation sidecars in a V6 staging release")
    document = read_reviewed_annotation(
        annotation, annotation_sha256, visual_review_sha256=visual_review_sha256
    )
    annotation_tracking_pins(document)
    common = {
        key: document[key]
        for key in ("registry_version", "registry_ids", "identity_scope")
    }
    identity = {
        **common,
        "schema_version": 1,
        "source": "annotation",
        **{key: document[key] for key in ("method", "margin_kind", "statuses")},
    }
    rows: list[dict[str, Any]] = []
    for name, clip in sorted(document["clips"].items()):
        clip_id, frames = clip["clip_id"], clip["num_frames"]
        if clip_id != f"video_000/{name}" or type(frames) is not int or frames <= 0:
            raise ValueError("Tracking annotation contains an invalid clip or timeline")
        players = validate_player_identity_rows(
            clip["per_player"],
            document["registry_ids"],
            location=clip_id,
            frames=frames,
        )
        if not players:
            raise ValueError(f"{clip_id}: annotation requires selected tracks")
        rows.extend({"clip_id": clip_id, **row} for row in players)

    registry_path, links_path = release_root / REGISTRY_PATH, release_root / LINKS_PATH
    if (
        registry_path.parent.resolve() != registry_path.parent
        or links_path.parent.resolve() != links_path.parent
    ):
        raise ValueError(
            "Annotation sidecars require a local directory inside the staging release"
        )
    write_json_atomic(
        registry_path,
        {**common, "schema_version": 1, "schema": IDENTITY_REGISTRY_SCHEMA},
    )
    registry_sha256 = dual_sha256(registry_path)
    write_json_atomic(
        links_path,
        {
            **identity,
            "schema": PLAYER_IDENTITY_LINKS_SCHEMA,
            "identity_registry_sha256": registry_sha256,
            "base_manifest_sha256": document["base_manifest_sha256"],
            "annotation_sha256": annotation_sha256,
            "links": rows,
        },
    )
    links_sha256 = dual_sha256(links_path)
    sidecars = load_player_identity_sidecars(
        registry_path,
        links_path,
        registry_sha256=registry_sha256,
        links_sha256=links_sha256,
    )
    counts = Counter(row["status"] for row in rows)
    return {
        **identity,
        "annotation_sha256": annotation_sha256,
        "nodes": len(rows),
        "by_status": {status: counts[status] for status in PLAYER_IDENTITY_STATUSES},
        "identity_registry": {
            "path": REGISTRY_PATH.as_posix(),
            "sha256": registry_sha256,
            "schema": IDENTITY_REGISTRY_SCHEMA,
        },
        "player_identity_links": {
            "path": LINKS_PATH.as_posix(),
            "sha256": links_sha256,
            "schema": PLAYER_IDENTITY_LINKS_SCHEMA,
        },
    }, sidecars
