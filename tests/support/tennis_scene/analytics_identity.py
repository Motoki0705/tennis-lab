"""Publish small match scenes with identity links for analytics tests."""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copytree
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import generate_match_manifest
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.player_identity.sidecars import (
    IDENTITY_REGISTRY_SCHEMA,
    PLAYER_IDENTITY_LINKS_SCHEMA,
)
from src.tennis_scene.player_identity_schema import PLAYER_IDENTITY_STATUSES
from src.utils.io import json_value
from tests.support.tennis_scene.analytics_ingest import (
    IngestFixture,
    digest,
    write_json,
)
from tests.support.tennis_scene.match_scene_fixture import place_scene

REGISTRY_IDS = ["p1", "p2", "p3", "p4"]
TRACK_IDS = [15, 6, 24, 37]


def _ref(root: Path, path: Path) -> dict[str, str]:
    return {"path": path.relative_to(root).as_posix(), "sha256": digest(path)}


def _rows(clip_id: str) -> list[dict[str, Any]]:
    result = [
        {
            "local_player_index": i,
            "player_track_id": track,
            "status": "accepted",
            "global_player_id": player,
            "purity": "pure",
            "frame_intervals": [],
            "reason": "fixture identity",
        }
        for i, (track, player) in enumerate(zip(TRACK_IDS, REGISTRY_IDS, strict=True))
    ]
    if clip_id.endswith("clip_009"):
        result[0].update(
            status="mixed_track",
            global_player_id=None,
            purity="mixed",
            frame_intervals=[
                {"start_frame": 18, "end_frame": 36, "global_player_id": "p4"},
                {"start_frame": 0, "end_frame": 15, "global_player_id": "p1"},
            ],
        )
    if clip_id.endswith("clip_010"):
        result[0].update(status="unresolved", global_player_id=None, purity="unknown")
    return result


def _write_archive_and_index(
    root: Path,
    clip: dict[str, Any],
    identity: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    rebuilt: bool,
    damage: str | None,
    court_gap: bool,
) -> None:
    archive = root / clip["exports"]["scene/scene"]["path"]
    metadata = root / clip["exports"]["scene/metadata"]["path"]
    index = root / clip["scene"]["path"]
    with np.load(archive, allow_pickle=False) as source:
        arrays = dict(source)
    if damage == "coverage" and clip["clip_id"].endswith("clip_002"):
        arrays["ball_event_coverage"][:] = True
    if damage == "timeline" and clip["clip_id"].endswith("clip_002"):
        clip_path = root / clip["clip_json"]["path"]
        clip_doc = json.loads(clip_path.read_bytes())
        for which in ("global_start_sec", "global_end_sec"):
            clip_doc[which] += 0.25
        write_json(clip_path, clip_doc)
        clip["clip_json"] = _ref(root, clip_path)
    frames = int(arrays["num_frames"])
    track_slots = np.asarray(
        [
            REGISTRY_IDS.index(row["global_player_id"])
            if row["status"] == "accepted"
            else -1
            for row in rows
        ],
        dtype=np.int32,
    )
    frame_slots = np.repeat(track_slots[:, None], frames, axis=1)
    for i, row in enumerate(rows):
        for interval in row["frame_intervals"]:
            frame_slots[i, interval["start_frame"] : interval["end_frame"]] = (
                REGISTRY_IDS.index(interval["global_player_id"])
            )
    positions: NDArray[np.float32] = np.zeros((4, frames, 3), dtype=np.float32)
    valid: NDArray[np.bool_] = np.ones((4, frames), dtype=np.bool_)
    side = 1 if clip["clip_id"].endswith("clip_012") else -1
    positions[:, :, 1] = (side * np.asarray([6, -4, 2, -8]))[:, None]
    if court_gap and clip["clip_id"].endswith("clip_012"):
        valid[3, 18:20] = False
    index_doc = json.loads(index.read_bytes())
    if rebuilt:
        positions[:, :, 1] *= 1.1
        ball = positions[0].copy()
        ball[:, 1] += np.linspace(0, 0.7, frames, dtype=np.float32)
        ball[:, 2] = 0.75
        arrays.update(
            player_kp_3d=np.repeat(positions[:, :, None, :], 17, axis=2),
            player_kp_3d_vis=np.ones((4, frames, 17), dtype=np.bool_),
            ball_3d=ball,
            ball_3d_valid=np.ones(frames, dtype=np.bool_),
        )
        _rebuild_event_component(index, index_doc, clip, arrays)
    arrays.update(
        player_position=positions,
        player_valid=valid,
        player_track_ids=np.asarray(
            [row["player_track_id"] for row in rows], dtype=np.int32
        ),
        player_yaw=np.zeros((4, frames), dtype=np.float32),
        court_kp=np.zeros((1, frames, 14, 2), dtype=np.float32),
        court_vis=np.ones((1, frames, 14), dtype=np.float32),
        player_global_id_index=track_slots,
        player_frame_global_id_index=frame_slots,
        player_identity_status=np.asarray(
            [PLAYER_IDENTITY_STATUSES.index(row["status"]) for row in rows],
            dtype=np.uint8,
        ),
        player_identity_score=np.asarray([0.07, 0.8, 0.9, 0.99], dtype=np.float32),
        player_identity_margin=np.asarray([0, 0.2, 0.3, 0.4], dtype=np.float32),
    )
    np.savez(archive, **arrays)
    write_json(
        metadata,
        {
            **json.loads(metadata.read_bytes()),
            "scene_schema_version": 5,
            "players_per_side": 2,
            "player_identities": {**identity, "version": 1, "per_player": rows},
        },
    )
    for name, path in (("scene", archive), ("metadata", metadata)):
        clip["exports"][f"scene/{name}"] = _ref(root, path)
        index_doc["exports"]["scene"]["files"][name] = _ref(index.parent, path)
    write_json(index, index_doc)
    clip["scene"]["sha256"] = digest(index)


def _rebuild_event_component(
    index: Path,
    index_doc: dict[str, Any],
    clip: dict[str, Any],
    arrays: dict[str, Any],
) -> None:
    component = clip["ball_events"]["component"]
    path = index.parent / component["path"]
    document = json.loads(path.read_bytes())
    document["artifact_id"] = component["artifact_id"] = "6" * 64
    coverage = arrays["ball_event_coverage"]
    coverage[-1] = False
    document["payload"]["event_evidence"]["unlabelable"].append(
        {"start": len(coverage) - 1, "end": len(coverage) - 1, "reason": "rebuilt tail"}
    )
    member = document["payload"]["ball_event_coverage"]["array"]
    np.save(path.parent / member, coverage, allow_pickle=False)
    document["arrays"][member]["sha256"] = digest(path.parent / member)
    write_json(path, document)
    component["sha256"] = digest(path)
    index_doc["artifacts"]["event_detection"] = component
    index_doc["exports"]["scene"]["inputs"]["event_detection"] = component
    clip["ball_events"]["unlabelable_frames"] = int((~coverage).sum())


def make_identity_fixture(
    inputs: IngestFixture,
    *,
    bad_order: bool = False,
    base_digest: str | None = None,
    rebuilt: bool = False,
    damage: str | None = None,
    court_gap: bool = False,
    automatic_only: bool = False,
) -> Path:
    root: Path = inputs.root.with_name("identity-release")
    copytree(inputs.root, root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    registry = root / "identity_registry.json"
    links = root / "player_identity_links.json"
    shared = {
        "registry_version": 1,
        "identity_scope": "match_001",
        "registry_ids": REGISTRY_IDS,
    }
    identity = {
        **shared,
        "source": "auto_link",
        "method": "player_identity_linking/fixture",
        "margin_kind": "swap_margin",
        "statuses": list(PLAYER_IDENTITY_STATUSES),
    }
    write_json(
        registry, {**shared, "schema": IDENTITY_REGISTRY_SCHEMA, "schema_version": 1}
    )
    rows_by_clip = {
        clip["clip_id"]: _rows(clip["clip_id"]) for clip in manifest["clips"]
    }
    if rebuilt:
        for rows in rows_by_clip.values():
            for row in rows:
                row["player_track_id"] += 100
    reference_rows = {clip_id: [row.copy() for row in rows] for clip_id, rows in rows_by_clip.items()}
    if automatic_only:
        for rows in rows_by_clip.values():
            for row in rows:
                if row["status"] == "mixed_track":
                    row.update(status="accepted", global_player_id="p1", purity="pure", frame_intervals=[])
    sidecar_rows = [
        {"clip_id": f"match_001/{cid.split('/')[1]}", **row}
        for cid, rows in rows_by_clip.items()
        for row in (list(reversed(rows)) if bad_order else rows)
    ]
    write_json(
        links,
        {
            **identity,
            "schema": PLAYER_IDENTITY_LINKS_SCHEMA,
            "schema_version": 1,
            "identity_registry_sha256": digest(registry),
            "base_manifest_sha256": base_digest or inputs.manifest_sha256,
            "links": sidecar_rows,
        },
    )
    for clip in manifest["clips"]:
        _write_archive_and_index(
            root,
            clip,
            {**identity, "links_manifest_sha256": digest(links)},
            rows_by_clip[clip["clip_id"]],
            rebuilt=rebuilt,
            damage=damage,
            court_gap=court_gap,
        )
    layout = MatchLayout(root / "match_001")
    copytree(inputs.match_directory, layout.root)
    links_sha = digest(links)
    sidecars = layout.player_identity_store / links_sha
    sidecars.mkdir(parents=True)
    for path in (registry, links):
        (sidecars / path.name).write_bytes(path.read_bytes())
    tracked_refs = {}
    for clip in manifest["clips"]:
        place_scene(root, layout, clip, links_sha256=links_sha)
        name = clip["clip_id"].split("/")[1]
        scene = layout.clip_scene_dir(name)
        index = scene / "scene.json"
        document = json.loads(index.read_bytes())
        store = ClipStore(scene, document["source"])
        tracking = store.publish(
            "multiview_tracking", {"fixture": name}, ArtifactCodec(dict),
            schema="multiview_tracking", version=1, dependencies={},
            identity={"fixture": name}, provenance={}, adopt=False,
        )
        document["artifacts"]["multiview_tracking"] = json_value(tracking)
        write_json(index, document)
        tracked_refs[name] = {
            "num_frames": clip["frames"], "tracking_artifact_id": tracking.artifact_id,
            "tracking_sha256": tracking.sha256, "per_player": reference_rows[clip["clip_id"]],
        }
    write_json(layout.evaluation_splits_json, {
        "schema_version": 1, "match_id": layout.match_id,
        "splits": {
            name: [clip_id.split("/")[1] for clip_id in row["clip_ids"]]
            for name, row in manifest["splits"].items()
        },
    })
    write_json(layout.evaluation_player_identity_json, {
        "schema_version": 1, "match_id": layout.match_id, "source": "annotation",
        "method": "fixture", "registry_ids": REGISTRY_IDS, "clips": tracked_refs,
        "source_annotation_sha256": "a" * 64, "visual_review_sha256": "b" * 64,
    })
    generate_match_manifest(layout.root)
    return layout.root
