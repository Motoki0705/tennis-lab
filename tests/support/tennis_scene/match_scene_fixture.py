"""Publish the small event and geometry arrays shared by analytics tests."""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copyfile, copytree
from typing import Any

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.scene_index import (
    COMPONENT_SCHEMA,
    COMPONENT_VERSION,
)
from tests.support.tennis_scene.analytics_ingest import digest, write_json


def place_scene(
    seed: Path,
    layout: MatchLayout,
    row: dict[str, Any],
    *,
    links_sha256: str | None = None,
) -> None:
    """Use the fixture's event arrays in a match-scoped index and publication marker."""
    clip_data = json.loads((seed / row["clip_json"]["path"]).read_bytes())
    name = clip_data["clip_name"]
    clip_id = layout.clip_id(name)
    videos = []
    for camera in clip_data["cameras"]:
        camera_id = camera["camera_id"]
        original = seed / next(item["path"] for item in row["cameras"] if item["camera_id"] == camera_id)
        media = layout.clip_video(name, camera_id)
        media.parent.mkdir(parents=True, exist_ok=True)
        copyfile(original, media)
        videos.append({
            "camera_id": camera_id, "path": layout.relative(media), "sha256": digest(media),
            **{key: clip_data[key] for key in ("fps", "num_frames", "width", "height")},
        })
        camera["video"] = layout.relative(media)
        camera["source_path"] = layout.relative(layout.raw_video(camera_id))
    for field in ("version", "dataset_id", "video_id", "clip_name", "sync_source"):
        clip_data.pop(field)
    clip_data.update(
        schema_version=1, created_by="human", clip_id=clip_id,
        video_paths=[video["path"] for video in videos],
    )
    clip_path = layout.clip_json(name)
    write_json(clip_path, clip_data)
    copied = layout.clip_scene_dir(name)
    copytree((seed / row["scene"]["path"]).parent, copied)
    index_path = copied / "scene.json"
    index = json.loads(index_path.read_bytes())
    source = {"clip_id": clip_id, "videos": videos}
    index.update(source=source, source_sha256=document_digest(source))

    event_path = copied / index["artifacts"]["event_detection"]["path"]
    event = json.loads(event_path.read_bytes())
    evidence = event["payload"]["event_evidence"]
    media_digests = {item["camera_id"]: item["sha256"] for item in videos}
    annotation = layout.ball_events_json(name)
    write_json(annotation, {
        "schema_version": 1, "clip_id": clip_id, "created_by": "fixture",
        "fps": clip_data["fps"], "num_frames": clip_data["num_frames"],
        "media_sha256": media_digests, "player_hint_camera": "cam0",
        "events": [{**item, "cameras": ["cam0"], "evidence": "Fixture contact."} for item in evidence["events"]],
        "excluded_events": evidence["excluded_events"], "unlabelable": evidence["unlabelable"],
        "point_outcome": {"created_by": "fixture", "terminal_cause": "unknown", "serve_attempts": []},
    })
    refs: dict[str, dict[str, Any]] = {}

    def bind(node: str) -> dict[str, Any]:
        if node in refs:
            return refs[node]
        ref = index["artifacts"][node]
        path = copied / ref["path"]
        document = json.loads(path.read_bytes())
        dependencies = document.get("dependencies", {})
        document.update(
            schema=COMPONENT_SCHEMA, schema_version=COMPONENT_VERSION,
            source_sha256=index["source_sha256"],
            dependencies={
                port: bind(next(key for key, value in index["artifacts"].items() if value == old))
                for port, old in dependencies.items()
            },
        )
        metadata = document["payload"]["metadata"]
        metadata["dataset_clip_id"] = clip_id
        if node == "event_detection":
            metadata["ball_events"]["provenance"]["annotation_sha256"] = digest(annotation)
        write_json(path, document)
        refs[node] = {**ref, "sha256": digest(path)}
        return refs[node]

    for node in index["artifacts"]:
        bind(node)
    export = index["exports"]["scene"]
    export["inputs"] = {node: refs[node] for node in export["inputs"]}
    metadata_path = copied / export["files"]["metadata"]["path"]
    metadata = json.loads(metadata_path.read_bytes())
    metadata["dataset_clip_id"] = clip_id
    metadata["ball_events"]["provenance"]["annotation_sha256"] = digest(annotation)
    write_json(metadata_path, metadata)
    export["files"]["metadata"]["sha256"] = digest(metadata_path)
    index["artifacts"] = refs
    write_json(index_path, index)
    config = copied / "configs/effective.yaml"
    write_json(config, {})
    marker = {
        "clip_id": clip_id, "clip_manifest_sha256": digest(clip_path), "media_sha256": media_digests,
        "scene_index": "scene.json", "scene_result": export["files"]["scene"]["path"],
        "pipeline_config": config.relative_to(copied).as_posix(),
    }
    if links_sha256 is not None:
        marker["player_identity_links_sha256"] = links_sha256
    write_json(copied / "annotation.json", marker)
