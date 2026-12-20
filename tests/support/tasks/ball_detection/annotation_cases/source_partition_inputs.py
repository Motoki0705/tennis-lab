from __future__ import annotations

from src.tasks.ball_detection.generate_dataset.publishing.contracts import (
    BallPublicationPolicy,
    SourcePartition,
)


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
