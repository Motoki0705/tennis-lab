from pathlib import Path

import pytest

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.player_detection.annotation.pose.expansion import (
    plan_expansion,
)
from src.tasks.player_detection.annotation.pose.selection import (
    presence_counts,
)
from src.tasks.player_detection.annotation.pose.storage import (
    read_json,
)
from tests.support.tasks.player_detection.annotation_cases.pose.expansion_fixtures import (
    prior_fixture,
)
from tests.support.tasks.player_detection.pose_campaign import store as store
from tests.support.tasks.player_detection.pose_images import web_images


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
