from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.visualization.inference.service import DetectionService
from src.tasks.ball_detection.visualization.review.players import PlayerCatalog
from src.tasks.player_detection.annotation.pose.observations import raw_directory
from src.tasks.player_detection.annotation.pose.storage import (
    digest,
    write_json,
    write_npz,
)
from tests.support.tasks.player_detection.pose_images import web_images
from tests.support.tasks.player_detection.pose_review import write_review_poses


@pytest.fixture
def assets(tmp_path: Path) -> dict[str, Any]:
    data = tmp_path / "data"
    poses = write_review_poses(data)
    snapshot = data / "ball_detection/web"
    keys = ("new", "approved", "held", "waiting", "unbuilt", "skipped", "boxes")
    public = web_images(tmp_path / "appended", keys, count=6)
    catalog = PlayerCatalog(data, tmp_path)
    return dict(
        catalog=catalog,
        public=public,
        snapshot=snapshot,
        poses=poses,
        raw=raw_directory(poses, "chat_annotation/video__approved"),
        identity="players/poses-web",
        root=tmp_path,
    )


def preview(
    a: dict[str, Any], clip: str = "approved", mode: str = "reviewed"
) -> dict[str, Any]:
    catalog: PlayerCatalog = a["catalog"]
    result: dict[str, Any] = catalog.preview(
        a["identity"], a["public"], "chat_annotation/video__" + clip, 0, 6, mode
    )
    return result


def test_appended_store_join_mask_raw_ids_and_gap_breaks(
    assets: dict[str, Any],
) -> None:
    assets["public"] = web_images(assets["snapshot"], ("extra",), count=6, append=True)
    result = preview(assets)
    assert result["available"] and result["status"] == "approved"
    people = result["items"]
    assert people[0]["people"][0]["id"] == "player_1"
    assert people[0]["people"][0]["raw_track_id"] == 7
    assert people[0]["people"][0]["keypoints"][0][2] == pytest.approx(
        1.7
    )  # never clamp scores
    assert people[2]["people"] == []
    assert len(people[3]["people"][0]["trail"]) == 1  # missing frame 2
    assert len(people[5]["people"][0]["trail"]) == 2  # segment break at 4
    raw = preview(assets, mode="raw")
    assert [p["id"] for p in raw["items"][0]["people"]] == ["raw_7", "raw_19"]
    assert [p["id"] for p in raw["items"][2]["people"]] == ["raw_19"]
    assert raw["raw_kind"] == "keypoints"
    assert raw["items"][0]["people"][0]["keypoints"][0][2] == pytest.approx(1.7)


def test_box_only_raw_has_no_joint_payload_but_adopted_pose_does(
    assets: dict[str, Any],
) -> None:
    raw = preview(assets, "boxes", "raw")
    assert raw["raw_kind"] == "boxes" and raw["available"]
    assert raw["items"][0]["people"][0]["box"] == [1, 2, 20, 30]
    assert raw["items"][0]["people"][0]["keypoints"] is None
    assert preview(assets, "boxes")["items"][0]["people"][0]["keypoints"][0][
        2
    ] == pytest.approx(1.7)


@pytest.mark.parametrize(
    "clip,status,raw",
    [
        ("held", "needs_review", True),
        ("waiting", "review_pending", True),
        ("unbuilt", "not_generated", False),
        ("new", "not_generated", False),
        ("skipped", "skipped", False),
    ],
)
def test_absence_is_explicit_not_an_empty_approved_result(
    assets: dict[str, Any], clip: str, status: str, raw: bool
) -> None:
    result = preview(assets, clip)
    assert result["status"] == status
    assert not result["available"]
    assert result["raw_available"] is raw
    assert all(not item["people"] for item in result["items"])


def test_status_filter_and_raw_api_use_stable_clip_id(assets: dict[str, Any]) -> None:
    from fastapi.testclient import TestClient

    from src.tasks.base.visualization.detection.web import create_detection_app

    web_images(assets["snapshot"], ("extra",), count=6, append=True)
    service = DetectionService(assets["root"])
    client = TestClient(
        create_detection_app(
            service, task="ball_detection", mode="review", service_config={}
        )
    )
    catalog = client.get("/api/catalog")
    assert catalog.status_code == 200
    assert [
        (item["id"], item["ball_dataset"])
        for item in catalog.json()["player_datasets"]
        if item["available"]
    ] == [(assets["identity"], "web")]
    result = client.get(
        "/api/scenes",
        params={
            "dataset": "web",
            "player_dataset": assets["identity"],
            "player_status": "needs_review",
        },
    )
    assert result.status_code == 200
    assert [i["id"] for i in result.json()["items"]] == [
        "web::chat_annotation/video__held"
    ]
    for clip, mode, expected_id in (
        ("held", "raw", "raw_7"),
        ("approved", "reviewed", "player_1"),
    ):
        result = client.get(
            "/api/players",
            params={
                "scene": f"web::chat_annotation/video__{clip}",
                "dataset": assets["identity"],
                "mode": mode,
                "count": 6,
            },
        )
        assert result.status_code == 200
        items = result.json()["items"]
        assert len(items) == 6
        assert items[0]["people"][0]["id"] == expected_id
        assert all(person["id"] != expected_id for person in items[2]["people"])
    assert (
        client.get(
            "/api/players",
            params={
                "scene": "web::chat_annotation/video__held",
                "dataset": "../../escape",
            },
        ).status_code
        == 422
    )


def test_replaced_artifact_is_not_served_from_cache(assets: dict[str, Any]) -> None:
    preview(assets)
    (assets["poses"] / "clips/a.npz").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="checksum"):
        preview(assets)


@pytest.mark.parametrize(
    "field,value",
    [("clip_id", "held"), ("raw_tracks_sha256", "0" * 64)],
)
def test_review_identity_is_checked_after_artifact_checksum(
    assets: dict[str, Any], field: str, value: str
) -> None:
    review_path = assets["poses"] / "reviews/a.json"
    decision = json.loads(review_path.read_text())
    decision[field] = value
    write_json(review_path, decision)
    manifest_path = assets["poses"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entry = next(
        c
        for c in manifest["clips"]
        if c["clip_id"] == "chat_annotation/video__approved"
    )
    entry["review_sha256"] = digest(review_path)
    write_json(manifest_path, manifest)
    assets["catalog"] = PlayerCatalog(assets["root"] / "data", assets["root"])
    with pytest.raises(ValueError, match="review identity/status mismatch"):
        preview(assets)


@pytest.mark.parametrize("kind", ["image", "pts"])
def test_matching_clip_name_is_insufficient_for_join(
    assets: dict[str, Any], kind: str
) -> None:
    if kind == "image":
        path = (
            assets["public"].read_clip("chat_annotation/video__approved")[0].image.path
        )
        data = bytearray(path.read_bytes())
        data[30] ^= 1
        path.write_bytes(data)
        assets["public"] = BallDataset(assets["root"] / "appended", "web")
    else:
        assets["public"] = web_images(
            assets["root"] / "different-time", ("approved",), count=6, pts_step=2
        )
    with pytest.raises(ValueError, match="different JPEG|correspondence"):
        preview(assets)


def repin_generation(assets: dict[str, Any]) -> None:
    path = assets["poses"] / "manifest.json"
    m = json.loads(path.read_text())
    m["clips"][0]["generation_sha256"] = digest(assets["raw"] / "generation.json")
    write_json(path, m)


def test_raw_requires_original_input_image_hash(
    assets: dict[str, Any],
) -> None:
    root = assets["raw"]
    write_json(
        root / "input.json",
        {"clip_id": "chat_annotation/video__approved", "shard_sha256": "wrong"},
    )
    record = json.loads((root / "generation.json").read_text())
    record["files"]["input.json"] = digest(root / "input.json")
    write_json(root / "generation.json", record)
    repin_generation(assets)
    with pytest.raises(ValueError, match="different JPEG"):
        preview(assets, mode="raw")


@pytest.mark.parametrize(
    "change, message",
    [
        ("pts", "time axes"),
        ("keypoints", "axis mismatch"),
        ("detection_rows", "observation mask"),
    ],
)
def test_raw_axes_and_mask_are_validated_after_checksum(
    assets: dict[str, Any], change: str, message: str
) -> None:
    root = assets["raw"]
    with np.load(root / "tracks.npz") as archive:
        raw = {name: archive[name] for name in archive.files}
    if change == "pts":
        raw[change][0] += 1
    elif change == "keypoints":
        raw[change] = raw[change].transpose(1, 0, 2, 3)
    else:
        raw[change][0, 0] = -2
    write_npz(root / "tracks.npz", **raw)
    record = json.loads((root / "generation.json").read_text())
    record["files"]["tracks.npz"] = digest(root / "tracks.npz")
    write_json(root / "generation.json", record)
    repin_generation(assets)
    with pytest.raises(ValueError, match=message):
        preview(assets, mode="raw")


def test_raw_kind_cannot_be_changed_to_hide_missing_keypoints(
    assets: dict[str, Any],
) -> None:
    path = assets["poses"] / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["clips"][-1]["raw_kind"] = "keypoints"
    write_json(path, manifest)
    with pytest.raises(ValueError, match="keypoints"):
        preview(assets, "boxes", "raw")


def test_campaign_failure_is_distinct_from_not_started(assets: dict[str, Any]) -> None:
    path = assets["poses"] / "manifest.json"
    m = json.loads(path.read_text())
    m["clips"][3]["pose_status"] = "tracking_failed"
    write_json(path, m)
    assert preview(assets, "unbuilt")["status"] == "failed"


def test_pose_artifact_symlink_cannot_escape_root(
    assets: dict[str, Any], tmp_path: Path
) -> None:
    path = assets["poses"] / "clips/a.npz"
    outside = tmp_path / "outside.npz"
    path.rename(outside)
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="outside"):
        preview(assets)


def test_replaced_review_sheet_invalidates_the_cached_pose(
    assets: dict[str, Any],
) -> None:
    preview(assets)
    (assets["raw"] / "evidence/frames-000000-000006.jpg").write_bytes(b"different")
    with pytest.raises(ValueError, match="Review sheet checksum"):
        preview(assets)


def test_manifest_refresh_is_required_and_corruption_is_visible(
    assets: dict[str, Any],
) -> None:
    preview(assets)
    path = assets["poses"] / "manifest.json"
    path.write_text("invalid")
    with pytest.raises(ValueError, match="refresh"):
        preview(assets)
    catalog = PlayerCatalog(assets["root"] / "data", assets["root"])
    entries = catalog.discover()
    assert len(entries) == 1 and not entries[0]["available"] and entries[0]["error"]
