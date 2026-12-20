"""Source replacements retain a reproducible split without label-based choices."""

from __future__ import annotations

import pytest

from src.tasks.ball_detection.generate_dataset.publishing.contracts import (
    BallPublicationPolicy,
    SourceSplit,
)
from src.tasks.ball_detection.generate_dataset.publishing.partition import (
    publication_splits,
)
from src.tasks.base.annotation.contracts import content_digest
from tests.support.tasks.ball_detection.annotation_cases.source_partition_inputs import (
    policy,
)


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
