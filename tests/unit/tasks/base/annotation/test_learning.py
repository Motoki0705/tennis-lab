"""The training and holdout sets must be disjoint in both identity spaces."""

from typing import Literal

import pytest

from src.tasks.base.annotation.contracts import ArtifactRef
from src.tasks.base.annotation.learning.contracts import DatasetPartition
from src.tasks.base.annotation.learning.validation import check_partitions


@pytest.mark.parametrize("split", ["validation", "test"])
@pytest.mark.parametrize("identity", ["sources", "clips"])
def test_source_and_clip_leakage_are_independently_rejected(
    split: Literal["validation", "test"], identity: str,
) -> None:
    manifest = ArtifactRef(role="data", path="train.json", digest="a" * 64, size_bytes=1)
    train = DatasetPartition(
        manifest=manifest, split="train", sources=("b" * 64,), clips=("c" * 64,),
    )
    holdout = DatasetPartition(
        manifest=manifest.model_copy(update={"path": "held.json", "digest": "d" * 64}),
        split=split, sources=("e" * 64,), clips=("f" * 64,),
    )
    check_partitions(train, holdout)
    overlapping = holdout.model_copy(update={identity: getattr(train, identity)})
    with pytest.raises(ValueError, match="overlap"):
        check_partitions(train, overlapping)
