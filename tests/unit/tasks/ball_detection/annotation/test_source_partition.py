"""Source replacements retain a reproducible split without label-based choices."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from src.tasks.ball_detection.generate_dataset.frame_store.publishing.contracts import (
    BallPublicationPolicy,
    SourcePartition,
    SourceSplit,
    Split,
)
from src.tasks.ball_detection.generate_dataset.frame_store.publishing.partition import (
    publication_splits,
)
from src.tasks.ball_detection.generate_dataset.frame_store.publishing.publisher import (
    BallPublisher,
    published_web,
)
from src.tasks.ball_detection.generate_dataset.frame_store.publishing.videos import (
    recording_source_id,
)
from src.tasks.base.annotation.artifacts import read_document
from src.tasks.base.annotation.contracts import PublicationReceipt, content_digest
from tests.support.tasks.ball_detection.video_publication import incremental_case


def policy() -> BallPublicationPolicy:
    return BallPublicationPolicy(
        jpeg_quality=90,
        source_splits=(),
        source_partition=SourcePartition(
            seed="fixed-before-collection",
            train_weight=8,
            validation_weight=1,
            test_weight=1,
        ),
    )


def test_complete_source_partition_is_exact_stable_and_preserves_old_holdouts(tmp_path: Path) -> None:
    sources = {recording_source_id("recording-" + str(i)) for i in range(100)}
    existing: dict[str, Split] = {
        content_digest("old-train"): "train",
        content_digest("old-val"): "val",
        content_digest("old-test"): "test",
    }
    first = publication_splits(policy(), existing, sources, expected_new_sources=100)
    assert Counter(first[s] for s in sources) == {"train": 80, "val": 10, "test": 10}
    assert {s: first[s] for s in existing} == existing
    assert (
        publication_splits(
            policy(),
            existing,
            frozenset(reversed(sorted(sources))),
            expected_new_sources=100,
        )
        == first
    )
    # A rejected candidate is replaced before publication; no plan/source-list rewrite.
    replaced = (sources - {min(sources)}) | {content_digest("replacement")}
    second = publication_splits(policy(), existing, replaced, expected_new_sources=100)
    assert Counter(second[s] for s in replaced) == {"train": 80, "val": 10, "test": 10}
    assert min(sources) not in second
    # Exercise the real publisher's group identity, including an existing
    # holdout, another camera, and a related range of the original cam0 video.
    env, request, _ = incremental_case(tmp_path, include_related=True)
    receipt = read_document(env.layout, BallPublisher(env.layout).publish(request), PublicationReceipt)
    store = published_web(env.layout, receipt.snapshot)
    assert len(store.clips) == 3
    assert {c.camera_id for c in store.clips} == {"cam0", "cam2"}
    assert {c.source_id for c in store.clips} == {recording_source_id("recording-a")}
    assert [store.split_of(c.clip_id) for c in store.clips] == ["val", "val", "val"]


def test_partition_rejects_partial_sources_and_ambiguous_or_inexact_policy() -> None:
    with pytest.raises(ValueError, match="complete planned"):
        publication_splits(
            policy(),
            {},
            {content_digest(i) for i in range(99)},
            expected_new_sources=100,
        )
    with pytest.raises(ValueError, match="exact source split"):
        publication_splits(
            policy(),
            {},
            {content_digest(i) for i in range(99)},
            expected_new_sources=99,
        )
    with pytest.raises(ValueError, match="Choose explicit"):
        BallPublicationPolicy(
            jpeg_quality=90,
            source_splits=(SourceSplit(source_id="a" * 64, split="train"),),
            source_partition=policy().source_partition,
        )
