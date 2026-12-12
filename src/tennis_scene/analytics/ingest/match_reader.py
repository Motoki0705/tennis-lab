"""Read detailed event evidence from the adopted reconstruction of a match."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.tennis_scene.analytics.events import coverage_intervals
from src.tennis_scene.analytics.ingest.annotation import (
    AnnotatedClip,
    AnnotatedMatch,
    decode_annotation_events,
    validate_annotation_coverage,
)
from src.tennis_scene.ball_event_schema import (
    BALL_EVENT_FIELDS,
    validate_ball_event_columns,
)
from src.tennis_scene.ball_events.annotation import read_event_annotation
from src.tennis_scene.evaluation.match import read_match_splits
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_manifest import MatchInventory, read_match_inventory
from src.tennis_scene.pipeline.storage.codec import unpack_value
from src.tennis_scene.pipeline.storage.scene_index import (
    assert_current_component_lineage,
    read_component_descriptor,
    resolve_indexed_scene,
)


def _indexed_file(
    inventory: MatchInventory, root: Path, record: dict[str, Any]
) -> dict[str, str]:
    relative = Path(record["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Scene file path must be relative to its store")
    known: dict[str, str] = inventory.reference(root / relative)
    if known["sha256"] != record["sha256"]:
        raise ValueError(f"Scene file checksum disagrees with SHA256SUMS: {known['path']}")
    return known


def inactive_ball_intervals(
    metadata: dict[str, Any], cameras: int, frames: int,
) -> tuple[tuple[int, int], ...]:
    """Half-open frame ranges explicitly marked inactive in every camera."""
    external = metadata.get("external_ball")
    if external is None or "status_codes" not in external:
        return ()
    labels = external["status_labels"]
    codes = np.asarray(external["status_codes"])
    if (
        codes.shape != (cameras, frames) or not np.issubdtype(codes.dtype, np.integer)
        or ((codes < 0) | (codes >= len(labels))).any()
    ):
        raise ValueError("Invalid per-camera ball status codes")
    if "no_active_ball" not in labels:
        return ()
    intervals: tuple[tuple[int, int], ...] = coverage_intervals((codes == labels.index("no_active_ball")).all(axis=0))
    return intervals


def _read_clip(
    inventory: MatchInventory, clip_id: str, split: str, *, verify_export: bool
) -> tuple[AnnotatedClip, int]:
    layout = inventory.layout
    clip = inventory.clip_manifest(clip_id)
    raw = inventory.read_json(clip.manifest_path)
    root, index = inventory.scene_index(clip_id)
    export = index["exports"]["scene"]
    reference = index["artifacts"]["event_detection"]
    if (
        export["inputs"].get("event_detection") != reference
        or (reference["schema"], reference["version"]) != ("scene_result", 4)
    ):
        raise ValueError(f"{clip_id}: adopted scene requires the detailed event component")
    if verify_export:
        resolve_indexed_scene(index, root, required_components={"event_detection": reference})
    else:
        assert_current_component_lineage(index, root, export["inputs"])
    event_record = _indexed_file(inventory, root, reference)
    descriptor = read_component_descriptor(root, reference, node="event_detection", source_sha256=index["source_sha256"])
    payload = descriptor["payload"]
    metadata = payload["metadata"]
    if (
        metadata.get("dataset_clip_id") != clip_id
        or metadata.get("camera_ids") != list(clip.camera_ids)
        or any(payload[key] != getattr(clip, key) for key in ("fps", "num_frames", "width", "height"))
    ):
        raise ValueError(f"{clip_id}: event component and clip timeline disagree")

    media = _media_records(inventory, clip, index["source"]["videos"])
    annotation_path = layout.ball_events_json(clip.clip_name)
    annotation_sha = inventory.reference(annotation_path)["sha256"]
    annotation = read_event_annotation(annotation_path, expected_sha256=annotation_sha)
    provenance = metadata["ball_events"]["provenance"]
    if (
        (annotation.clip_id, annotation.fps, annotation.num_frames) != (clip_id, clip.fps, clip.num_frames)
        or annotation.media_sha256 != {record["camera_id"]: record["sha256"] for record in media}
        or provenance["annotation_sha256"] != annotation_sha
    ):
        raise ValueError(f"{clip_id}: AI event annotation does not match the scene")

    declarations = descriptor["arrays"]
    directory = (layout.root / event_record["path"]).parent
    columns = {key: payload[key] for key in BALL_EVENT_FIELDS if payload.get(key) is not None}
    for value in columns.values():
        filename = value["array"]
        _indexed_file(inventory, directory, {"path": filename, "sha256": declarations[filename]["sha256"]})
    arrays = unpack_value(columns, directory, declarations)
    validate_ball_event_columns(metadata, clip.num_frames, arrays, version=4)
    evidence = payload["event_evidence"]
    events = decode_annotation_events(arrays, metadata["ball_events"], evidence, clip.num_frames)
    coverage = arrays["ball_event_coverage"]
    validate_annotation_coverage(coverage, evidence["unlabelable"])

    archive = _indexed_file(inventory, root, export["files"]["scene"])
    metadata_record = _indexed_file(inventory, root, export["files"]["metadata"])
    adopted = inventory.read_json(layout.root / metadata_record["path"])
    scene_version = adopted["scene_schema_version"]
    if (
        scene_version not in (4, 5)
        or adopted["ball_events"] != metadata["ball_events"]
        or adopted["dataset_clip_id"] != clip_id
    ):
        raise ValueError(f"{clip_id}: adopted scene metadata differs from the event component")
    sources = {
        "clip_json": inventory.reference(clip.manifest_path),
        "source_media": media,
        "scene_index": {
            **inventory.reference(root / "scene.json"),
            "source_sha256": index["source_sha256"],
            "revision": index["revision"],
        },
        "scene_npz": archive,
        "scene_metadata": metadata_record,
        "event_detection": {**reference, "path": event_record["path"]},
        "annotation_file": inventory.reference(annotation_path)["path"],
        "annotation_provenance": provenance,
        "unlabelable_intervals": evidence["unlabelable"],
        "player_hint_reference": evidence["player_hint_reference"],
    }
    if inactive := inactive_ball_intervals(adopted, len(clip.camera_ids), clip.num_frames):
        sources["inactive_ball_intervals"] = [list(interval) for interval in inactive]
    return AnnotatedClip(
        clip, split, raw["global_start_sec"], raw["global_end_sec"], events, coverage, sources
    ), scene_version


def _media_records(
    inventory: MatchInventory, clip: ClipManifest, videos: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    records = []
    for camera, video in zip(clip.camera_ids, videos, strict=True):
        known = inventory.reference(clip.media_path(camera))
        if (video["camera_id"], video["path"], video["sha256"], video["fps"], video["num_frames"]) != (
            camera, known["path"], known["sha256"], clip.fps, clip.num_frames
        ):
            raise ValueError(f"{clip.clip_id}: {camera} scene media disagrees with clip.json")
        records.append({**known, "camera_id": camera, "num_frames": clip.num_frames, "fps": clip.fps})
    return records


def read_annotated_match(
    directory: Path, *, manifest_sha256: str | None = None, verify_exports: bool = False
) -> AnnotatedMatch:
    inventory = read_match_inventory(directory, manifest_sha256=manifest_sha256)
    availability, split_sha = read_match_splits(inventory.layout)
    if inventory.reference(inventory.layout.evaluation_splits_json)["sha256"] != split_sha:
        raise ValueError("Match evaluation splits differ from SHA256SUMS")
    assignments = availability.assignments()
    clips = []
    versions = set()
    for clip_id in inventory.clips:
        _, name = clip_id.split("/")
        clip, version = _read_clip(inventory, clip_id, assignments[name], verify_export=verify_exports)
        clips.append(clip)
        versions.add(version)
    if len(versions) != 1:
        raise ValueError("Match analytics requires one adopted scene schema")
    match_id = inventory.layout.match_id
    return AnnotatedMatch(
        match_id, match_id, match_id, inventory.manifest_sha256, inventory.checksums_sha256,
        0, len(inventory.checksums), tuple(clips), versions.pop(),
    )
