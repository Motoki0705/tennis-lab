from __future__ import annotations

import numpy as np
import pytest

from src.tasks.base.annotation.artifacts import (
    data_reference,
)
from src.tasks.base.annotation.learning.contracts import (
    FixedEvaluation,
)
from src.tasks.player_detection.data.migration import migrate_v1_store
from src.tasks.player_detection.data.snapshots.partitions import (
    freeze_partition,
    validate_partition,
)
from src.tasks.player_detection.data.snapshots.store import (
    freeze_existing_store,
    load_snapshot,
)
from src.tasks.player_detection.data.store import (
    INDEX_FILE,
    METADATA_FILE,
    SCHEMA_VERSION,
)
from tests.support.tasks.player_detection.snapshots_fixtures import (
    POLICY,
    Example,
)
from tests.support.tasks.player_detection.snapshots_fixtures import example as example
from tests.support.tasks.player_detection.snapshots_fixtures import (
    store_template as store_template,
)
from tests.support.tasks.player_detection.store import legacy_store


def test_freeze_preserves_files_native_rows_splits_and_negative_teachers(
    example: Example,
) -> None:
    before = {
        path: path.read_bytes()
        for path in example.directory.rglob("*")
        if path.is_file()
    }
    reference = example.freeze()
    snapshot, store = load_snapshot(example.layout, reference)
    assert example.freeze() == reference
    assert all(path.read_bytes() == value for path, value in before.items())
    assert [c.split for c in snapshot.clips] == [c.split for c in store.clips]
    assert len(store) == 24 and store.frames["confirmed_empty"].sum() == 19
    assert {c.source_id for c in snapshot.clips} == {
        b.source_id for b in example.bindings
    }
    assert not list(example.directory.glob("**/*.mp4"))
    from tests.support.annotation_storage import assert_expired_but_protected

    assert_expired_but_protected(
        example.layout,
        (reference, snapshot.index, snapshot.metadata, *(clip.shard for clip in snapshot.clips)),
        "publication",
    )


def test_migrated_sparse_store_never_fills_missing_frames_or_negative_flags(
    example: Example,
) -> None:
    sparse = legacy_store(
        example.directory, example.directory.with_name("legacy-fixture")
    )
    original_files = {path: path.read_bytes() for path in sparse.rglob("*") if path.is_file()}
    migrated = migrate_v1_store(sparse, sparse.with_name("migrated-fixture"))
    migrated_files = {path: path.read_bytes() for path in migrated.rglob("*") if path.is_file()}
    bindings = tuple(
        binding for binding in example.bindings if binding.store_source_id != "src_b"
    )
    reference = freeze_existing_store(example.layout, migrated, bindings)
    snapshot, store = load_snapshot(example.layout, reference)
    assert store.schema_version == SCHEMA_VERSION
    assert snapshot.index == data_reference(example.layout, migrated / INDEX_FILE)
    assert snapshot.metadata == data_reference(example.layout, migrated / METADATA_FILE)
    with np.load(sparse / INDEX_FILE) as old, np.load(migrated / INDEX_FILE) as new:
        for name in old.files:
            np.testing.assert_array_equal(new[name], old[name])
    assert all(path.read_bytes() == value for path, value in original_files.items())
    assert all(path.read_bytes() == value for path, value in migrated_files.items())
    assert len(store) == 5 and not store.frames["confirmed_empty"].any()
    partition = freeze_partition(example.layout, reference, "train", POLICY)
    verified = validate_partition(example.layout, partition)
    assert verified.selected_frames == 2 and verified.negative_frames == 0


def test_fixed_partitions_pin_policy_frame_order_gt_and_source_membership(
    example: Example,
) -> None:
    reference = example.freeze()
    train = freeze_partition(example.layout, reference, "train", POLICY)
    validation = freeze_partition(example.layout, reference, "val", POLICY)
    test = freeze_partition(example.layout, reference, "test", POLICY)
    fixed = FixedEvaluation(task="player", validation=validation, test=test)
    assert not set(train.sources) & (set(fixed.validation.sources) | set(test.sources))
    value = validate_partition(example.layout, train)
    assert (value.selected_frames, value.selected_instances, value.negative_frames) == (
        11,
        3,
        9,
    )
    assert validate_partition(example.layout, validation).selected_instances == 1
    stride = freeze_partition(
        example.layout,
        reference,
        "train",
        POLICY.model_copy(update={"frame_stride": 2}),
    )
    assert (
        validate_partition(example.layout, stride).support_digest
        != value.support_digest
    )
    assert stride.clips == train.clips
    with pytest.raises(ValueError, match="membership"):
        validate_partition(
            example.layout, train.model_copy(update={"sources": ("e" * 64,)})
        )
