"""The standard analytics GT reader accepts T2 annotation sidecars and scene evidence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.identity.pairs import identity_spans
from src.tennis_scene.player_identity.meiji_benchmark import (
    GROUND_TRUTH_SHA256,
    IDENTITY_SCOPE,
    REGISTRY_IDS,
)
from src.tennis_scene.player_identity.meiji_tracking_inputs import V5_MANIFEST_SHA256
from src.tennis_scene.player_identity.tracking_sidecars import (
    write_tracking_annotation_sidecars,
)
from src.tennis_scene.player_identity_schema import (
    PLAYER_IDENTITY_STATUSES,
    PlayerIdentityRow,
)
from tests.support.tennis_scene.analytics_ingest import (
    digest,
    make_ingest_fixture,
    write_json,
)


def test_v2_tracking_annotation_sidecars_roundtrip_through_analytics(
    tmp_path: Path,
) -> None:
    fixture = make_ingest_fixture(tmp_path)
    root = fixture.root
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    clip_id = "video_000/clip_009"
    (clip,) = [row for row in manifest["clips"] if row["clip_id"] == clip_id]
    frames = clip["frames"]
    assert frames == 36
    ids = [15, 6, 24, 37]
    rows: list[PlayerIdentityRow] = [
        {
            "local_player_index": p,
            "player_track_id": track_id,
            "status": "accepted",
            "purity": "pure",
            "global_player_id": REGISTRY_IDS[p],
            "reason": "fixture",
            "frame_intervals": [],
        }
        for p, track_id in enumerate(ids)
    ]
    rows[0].update(
        status="mixed_track",
        purity="mixed",
        global_player_id=None,
        frame_intervals=[
            {"start_frame": 0, "end_frame": 15, "global_player_id": "player_01"},
            {"start_frame": 18, "end_frame": 36, "global_player_id": "player_02"},
        ],
    )
    rows[1].update(status="unresolved", purity="unknown", global_player_id=None)
    annotation = tmp_path / "gt_cross_clip.json"
    visual_review_sha256 = "a" * 64
    write_json(
        annotation,
        {
            "schema_version": 2,
            "benchmark_version": "multiview-v6",
            "base_manifest_sha256": V5_MANIFEST_SHA256,
            "identity_scope": IDENTITY_SCOPE,
            "source": "annotation",
            "annotation_sha256": GROUND_TRUTH_SHA256,
            "reid_model_independence": True,
            "visual_review_sha256": visual_review_sha256,
            "review_bundle_sha256": "b" * 64,
            "tracking_sha256": "c" * 64,
            "registry_ids": list(REGISTRY_IDS),
            "registry_version": 1,
            "method": "source_rows_remap_of_independent_4view_gt",
            "margin_kind": "none",
            "statuses": list(PLAYER_IDENTITY_STATUSES),
            "clips": {
                "clip_009": {
                    "clip_id": clip_id,
                    "num_frames": frames,
                    "tracking_artifact_id": "d" * 64,
                    "tracking_sha256": "e" * 64,
                    "per_player": rows,
                }
            },
        },
    )
    # Assemble into a staging root, as the V6 builder does before committing
    # the final benchmark manifest.
    manifest_path.unlink()
    identity, written = write_tracking_annotation_sidecars(
        root,
        annotation,
        annotation_sha256=digest(annotation),
        visual_review_sha256=visual_review_sha256,
    )
    metadata_path = root / clip["exports"]["scene/metadata"]["path"]
    metadata = json.loads(metadata_path.read_bytes())
    identity_metadata = {
        key: identity[key]
        for key in (
            "identity_scope",
            "source",
            "method",
            "margin_kind",
            "statuses",
            "registry_ids",
            "registry_version",
        )
    }
    metadata.update(
        scene_schema_version=5,
        player_identities={
            **identity_metadata,
            "version": 1,
            "per_player": rows,
            "links_manifest_sha256": written.links_sha256,
        },
    )
    write_json(metadata_path, metadata)

    archive_path = root / clip["exports"]["scene/scene"]["path"]
    with np.load(archive_path, allow_pickle=False) as archive:
        arrays = dict(archive)
    frame_ids: NDArray[np.int32] = np.full((4, 36), -1, dtype=np.int32)
    frame_ids[0, :15] = 0
    frame_ids[0, 18:] = 1
    frame_ids[2], frame_ids[3] = 2, 3
    np.savez(
        archive_path,
        **arrays,
        court_kp=np.zeros((1, 36, 14, 2), dtype=np.float32),
        court_vis=np.ones((1, 36, 14), dtype=np.float32),
        player_yaw=np.zeros((4, 36), dtype=np.float32),
        player_valid=np.ones((4, 36), dtype=np.bool_),
        player_track_ids=np.asarray(ids, dtype=np.int32),
        player_global_id_index=np.array([-1, -1, 2, 3], dtype=np.int32),
        player_frame_global_id_index=frame_ids,
        player_identity_status=np.array([3, 1, 0, 0], dtype=np.uint8),
        player_identity_score=np.zeros(4, dtype=np.float32),
        player_identity_margin=np.zeros(4, dtype=np.float32),
    )
    index_path = root / clip["scene"]["path"]
    index = json.loads(index_path.read_bytes())
    for role, path in (("scene", archive_path), ("metadata", metadata_path)):
        sha256 = digest(path)
        clip["exports"][f"scene/{role}"]["sha256"] = sha256
        index["exports"]["scene"]["files"][role]["sha256"] = sha256
    write_json(index_path, index)
    clip["scene"]["sha256"] = digest(index_path)
    manifest.update(
        benchmark_id="meiji_4cam/multiview-v6",
        scene_schema_version=5,
        player_identities=identity,
        clips=[clip],
        splits={
            name: {
                "clip_ids": [clip_id] if clip_id in split["clip_ids"] else [],
                "clips": int(clip_id in split["clip_ids"]),
            }
            for name, split in manifest["splits"].items()
        },
    )
    write_json(manifest_path, manifest)

    release = IdentityBenchmark.load(root, digest(manifest_path))
    scene, events = release.clips[clip_id].read_scene(release.sidecars)
    assert release.sidecars.links["source"] == "annotation"
    assert release.sidecars.links["annotation_sha256"] == digest(annotation)
    assert [
        (span.track_id, span.start, span.end, span.global_id)
        for span in identity_spans(scene)
    ][:4] == [
        (15, 0, 15, "player_01"),
        (15, 15, 18, None),
        (15, 18, 36, "player_02"),
        (6, 0, 36, None),
    ]
    assert {event[0] for event in events} >= {"e001", "e004", "e006"}
