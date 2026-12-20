from pathlib import Path

import numpy as np
import pytest

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.player_detection.annotation.pose.expansion import (
    reuse_approved,
)
from src.tasks.player_detection.annotation.pose.reader import PlayerPoseStore
from src.tasks.player_detection.annotation.pose.selection import (
    initialize,
)
from src.tasks.player_detection.annotation.pose.storage import (
    digest,
    read_json,
    write_json,
)
from tests.support.tasks.player_detection.annotation_cases.pose.expansion_fixtures import (
    prior_fixture,
)
from tests.support.tasks.player_detection.pose_campaign import store as store
from tests.support.tasks.player_detection.pose_images import web_images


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
