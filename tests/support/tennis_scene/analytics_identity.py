"""Promote small analytics ingest fixtures to a pinned v5 identity release."""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copytree
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.player_identity.sidecars import (
    IDENTITY_REGISTRY_SCHEMA,
    PLAYER_IDENTITY_LINKS_SCHEMA,
)
from src.tennis_scene.player_identity_schema import PLAYER_IDENTITY_STATUSES
from tests.support.tennis_scene.analytics_ingest import (
    IngestFixture,
    digest,
    write_json,
)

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
) -> None:
    archive = root / clip["exports"]["scene/scene"]["path"]
    metadata = root / clip["exports"]["scene/metadata"]["path"]
    index = root / clip["scene"]["path"]
    with np.load(archive, allow_pickle=False) as source:
        arrays = dict(source)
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
    side = 1 if clip["clip_id"].endswith("clip_012") else -1
    positions[:, :, 1] = (side * np.asarray([6, -4, 2, -8]))[:, None]
    np.savez(
        archive,
        **arrays,
        player_position=positions,
        player_valid=np.ones((4, frames), dtype=np.bool_),
        player_track_ids=np.asarray(TRACK_IDS, dtype=np.int32),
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
    write_json(
        metadata,
        {
            **json.loads(metadata.read_bytes()),
            "scene_schema_version": 5,
            "players_per_side": 2,
            "player_identities": {**identity, "version": 1, "per_player": rows},
        },
    )
    index_doc = json.loads(index.read_bytes())
    for name, path in (("scene", archive), ("metadata", metadata)):
        clip["exports"][f"scene/{name}"] = _ref(root, path)
        index_doc["exports"]["scene"]["files"][name] = _ref(index.parent, path)
    write_json(index, index_doc)
    clip["scene"]["sha256"] = digest(index)


def make_identity_fixture(
    inputs: IngestFixture,
    *,
    bad_order: bool = False,
    base_digest: str | None = None,
) -> Path:
    root: Path = inputs.root.with_name("identity-release")
    copytree(inputs.root, root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    registry = root / "identity_registry.json"
    links = root / "player_identity_links.json"
    shared = {
        "registry_version": 1,
        "identity_scope": "fixture/match",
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
    sidecar_rows = [
        {"clip_id": cid, **row}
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
        )
    manifest.update(
        benchmark_id="meiji_4cam/multiview-v6",
        scene_schema_version=5,
        player_identities={
            "identity_registry": _ref(root, registry),
            "player_identity_links": _ref(root, links),
        },
    )
    write_json(manifest_path, manifest)
    return root
