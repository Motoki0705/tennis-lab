from pathlib import Path

import numpy as np
import pytest

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.player_detection.annotation.pose.dataset import (
    save_approved,
    update_entry,
)
from src.tasks.player_detection.annotation.pose.expansion import (
    plan_expansion,
    reuse_approved,
)
from src.tasks.player_detection.annotation.pose.reader import PlayerPoseStore
from src.tasks.player_detection.annotation.pose.reviews import validate_and_remap
from src.tasks.player_detection.annotation.pose.selection import (
    initialize,
    presence_counts,
)
from src.tasks.player_detection.annotation.pose.storage import (
    clip_root,
    digest,
    read_json,
    write_json,
    write_npz,
)
from tests.support.tasks.player_detection.pose_campaign import raw_tracks
from tests.support.tasks.player_detection.pose_campaign import store as store
from tests.support.tasks.player_detection.pose_images import web_images
from tests.unit.tasks.player_detection.annotation.pose.test_campaign import (
    decision,
    segment,
)


def prior_fixture(
    store: BallDataset, tmp_path: Path, corrected: dict | None = None
) -> Path:
    source = tmp_path / "prior-poses"
    campaign = tmp_path / "prior-campaign"
    initialize(
        campaign,
        {
            "image_root": str(tmp_path / "data/ball_detection/web"),
            "source": "web",
            "dataset": str(source),
            "project_root": str(tmp_path),
            "presence_threshold": 0.4,
            "assets": {},
        },
    )
    root = clip_root(campaign, 0)
    raw = raw_tracks()
    write_npz(root / "tracks.npz", **raw)
    write_json(
        root / "input.json",
        {
            "corrected_input": corrected,
            "clip_id": store.clips[0].clip_id,
            "shard_sha256": store.read_clip(store.clips[0].clip_id).shard_sha256,
        },
    )
    write_json(
        root / "generation.json",
        {
            "status": "complete",
            "corrected_input": corrected,
            "raw_tracks": 2,
            "frame_count": 4,
            "clip_id": store.clips[0].clip_id,
            "files": {
                name: digest(root / name) for name in ("tracks.npz", "input.json")
            },
        },
    )
    review = decision([segment(3, 0, 2, "player_1"), segment(8, 2, 4, "player_1")])
    review.update(
        reviewed_sheets=["frames-000000-000004.jpg"],
        clip_id=store.clips[0].clip_id,
        raw_tracks_sha256=digest(root / "tracks.npz"),
    )
    arrays = validate_and_remap(
        raw,
        review,
        clip_id=store.clips[0].clip_id,
        raw_hash=review["raw_tracks_sha256"],
        required_sheets=review["reviewed_sheets"],
    )
    (root / "evidence").mkdir()
    (root / "evidence/frames-000000-000004.jpg").write_bytes(b"visual evidence")
    write_npz(source / "clips/approved.npz", **arrays)
    write_json(source / "reviews/approved.json", review)
    update_entry(
        source,
        0,
        **save_approved(
            PlayerPoseStore(source, store),
            0,
            store.read_clip(store.clips[0].clip_id),
            root,
            "keypoints",
            source / "clips/approved.npz",
            source / "reviews/approved.json",
            {
                name: digest(root / "evidence" / name)
                for name in review["reviewed_sheets"]
            },
        ),
    )
    return source


def test_expansion_compares_identity_and_republishes_verified_legacy_bytes(
    store: BallDataset, tmp_path: Path
) -> None:
    source = prior_fixture(store, tmp_path)
    original_hash = digest(source / "manifest.json")
    target = tmp_path / "expanded-store"
    expanded = web_images(target, ("b", "new", "a"), changed="b")
    campaign = tmp_path / "expansion"
    dataset = tmp_path / "expanded-poses"
    plan = initialize(
        campaign,
        {
            "image_root": str(target),
            "source": "web",
            "dataset": str(dataset),
            "project_root": str(tmp_path),
            "presence_threshold": 0.4,
            "assets": {},
            "reuse_dataset": str(source),
        },
    )
    assert plan["expansion"] == {
        "existing": 1,
        "changed": 1,
        "added": 1,
        "reuse": 1,
        "generate": 2,
        "skip": 0,
    }
    # The destination may have changed independently of the pinned source.
    manifest_path = dataset / "manifest.json"
    manifest = read_json(manifest_path)
    fingerprint = manifest["clips"][2]["frames_sha256"]
    manifest["clips"][2]["frames_sha256"] = "0" * 64
    write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="frames_sha256"):
        reuse_approved(campaign)
    assert read_json(manifest_path)["clips"][2]["pose_status"] == "reuse_pending"
    manifest["clips"][2]["frames_sha256"] = fingerprint
    write_json(manifest_path, manifest)
    reuse_approved(campaign)
    reuse_approved(campaign)
    result = PlayerPoseStore(dataset, expanded)
    clip_id = store.clips[0].clip_id
    arrays = result.read_clip(clip_id)
    assert arrays is not None
    legacy = PlayerPoseStore(source, store).read_clip(clip_id)
    assert legacy is not None
    assert all(np.array_equal(arrays[k], legacy[k]) for k in arrays)
    assert result.manifest["ball_dataset"] == {"name": "web", "digest": expanded.digest}
    assert result.clips[clip_id]["provenance"]["manifest_sha256"] == original_hash
    assert result.clips[clip_id]["index"] == 2
    assert digest(source / "manifest.json") == original_hash
    source.rename(tmp_path / "retired")
    assert result.observations(clip_id).raw["track_ids"].tolist() == [3, 8]
    with pytest.raises(RuntimeError, match="not approved"):
        result.read_clip("chat_annotation/video__new")


@pytest.mark.parametrize("change", ["pts", "pixels", "review"])
def test_legacy_reuse_rejects_changed_timeline_pixels_or_review(
    store: BallDataset, tmp_path: Path, change: str
) -> None:
    source = prior_fixture(store, tmp_path)
    target = tmp_path / "new-store"
    new_store = web_images(target, pts_step=2 if change == "pts" else 1)
    if change == "pixels":
        shard = target / new_store.clips[0].shard
        payload = bytearray(shard.read_bytes())
        payload[13] ^= 1
        shard.write_bytes(payload)
    elif change == "review":
        (
            source / read_json(source / "manifest.json")["clips"][0]["review_file"]
        ).write_text("{}")
    with pytest.raises(ValueError, match="mismatch|changed|different JPEG"):
        plan_expansion(
            {"reuse_dataset": str(source)}, presence_counts(new_store, 0.4), new_store
        )


@pytest.mark.parametrize("has_origin", [True, False])
def test_expansion_requires_the_requested_bbox_revision(
    store: BallDataset, tmp_path: Path, has_origin: bool
) -> None:
    key = store.clips[0].clip_id
    ref = dict(
        role="annotation", path="annotations/boxes.json", digest="1" * 64, size_bytes=10
    )
    source = prior_fixture(store, tmp_path, ref if has_origin else None)
    for requested, expected in (
        (ref, "reuse" if has_origin else "generate"),
        ({**ref, "digest": "2" * 64}, "generate"),
    ):
        entries = presence_counts(store, 0.4)
        plan_expansion(
            {"reuse_dataset": str(source), "corrected_inputs": {key: requested}},
            entries,
            store,
        )
        assert entries[0]["action"] == expected
        if expected == "generate":
            assert entries[0]["reason"] == "corrected_bbox_input_changed_or_unverified"


def test_presence_skip_is_preserved_even_for_approved_legacy(
    store: BallDataset, tmp_path: Path
) -> None:
    source = prior_fixture(store, tmp_path)
    entries = presence_counts(store, 0.75)
    summary = plan_expansion({"reuse_dataset": str(source)}, entries, store)
    assert summary["reuse"] == 0 and summary["skip"] == 3
