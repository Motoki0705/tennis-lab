from __future__ import annotations

import json

import numpy as np
import pytest

from src.tasks.base.annotation.artifacts import (
    data_reference,
    read_document,
    write_document,
)
from src.tasks.player_detection.data.migration import migrate_v1_store
from src.tasks.player_detection.data.snapshots.contracts import (
    PlayerPartition,
    SourceBinding,
)
from src.tasks.player_detection.data.snapshots.partitions import (
    freeze_partition,
    validate_partition,
)
from src.tasks.player_detection.data.snapshots.store import (
    freeze_existing_store,
    load_snapshot,
    validate_snapshot,
)
from src.tasks.player_detection.data.store import (
    INDEX_FILE,
    METADATA_FILE,
    SHARDS_DIR,
    shard_name,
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


@pytest.mark.parametrize("kind", ["missing", "extra", "duplicate"])
def test_source_bindings_must_be_exact_without_inferred_identity(
    example: Example, kind: str
) -> None:
    bindings = (
        example.bindings[:-1]
        if kind == "missing"
        else example.bindings
        + (
            (SourceBinding(store_source_id="extra", source_id="a" * 64),)
            if kind == "extra"
            else example.bindings[:1]
        )
    )
    with pytest.raises(ValueError, match="exactly once"):
        freeze_existing_store(example.layout, example.directory, bindings)


def test_aliases_cannot_leak_one_canonical_source_across_fixed_splits(
    example: Example,
) -> None:
    shared = "c" * 64
    bindings = tuple(
        binding.model_copy(update={"source_id": shared})
        if binding.store_source_id in {"src_a", "src_c"}
        else binding
        for binding in example.bindings
    )
    with pytest.raises(ValueError, match="crosses dataset partitions"):
        freeze_existing_store(example.layout, example.directory, bindings)


@pytest.mark.parametrize("file", [INDEX_FILE, METADATA_FILE, "shards/clip-00000.bin"])
def test_any_pinned_store_file_change_is_rejected(example: Example, file: str) -> None:
    reference = example.freeze()
    path = example.directory / file
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="hash changed"):
        load_snapshot(example.layout, reference)


@pytest.mark.parametrize(
    "change", ["semantic_digest", "source_id", "split", "clip_id", "shard"]
)
def test_snapshot_cannot_reassign_clip_or_teacher_identity(
    example: Example, change: str
) -> None:
    snapshot, _ = load_snapshot(example.layout, example.freeze())
    value = (
        "test"
        if change == "split"
        else snapshot.clips[1].shard
        if change == "shard"
        else "d" * 64
    )
    clips = (snapshot.clips[0].model_copy(update={change: value}), *snapshot.clips[1:])
    with pytest.raises(ValueError, match="changed|another RGB"):
        validate_snapshot(example.layout, snapshot.model_copy(update={"clips": clips}))


def test_unmigrated_v1_is_rejected_by_freeze_and_load(example: Example) -> None:
    sparse = legacy_store(example.directory, example.directory.with_name("legacy-fixture"))
    bindings = tuple(b for b in example.bindings if b.store_source_id != "src_b")
    with pytest.raises(ValueError, match="Migrate older stores explicitly"):
        freeze_existing_store(example.layout, sparse, bindings)
    assert not example.layout.path("campaigns", "imported-player-snapshots").exists()

    migrated = migrate_v1_store(sparse, sparse.with_name("migrated-fixture"))
    snapshot, _ = load_snapshot(
        example.layout, freeze_existing_store(example.layout, migrated, bindings),
    )
    # Even correctly hashed references must not reopen a raw v1 store through
    # the snapshot loader. Only the explicitly migrated v2 is supported.
    legacy_snapshot = snapshot.model_copy(update={
        "index": data_reference(example.layout, sparse / INDEX_FILE),
        "metadata": data_reference(example.layout, sparse / METADATA_FILE),
        "clips": tuple(clip.model_copy(update={
            "shard": data_reference(example.layout, sparse / SHARDS_DIR / shard_name(index)),
        }) for index, clip in enumerate(snapshot.clips)),
    })
    legacy_reference = write_document(
        example.layout, example.layout.path("campaigns", "legacy-snapshot.json"), legacy_snapshot,
    )
    with pytest.raises(ValueError, match="Migrate older stores explicitly"):
        load_snapshot(example.layout, legacy_reference)


def test_forged_partition_support_or_policy_requires_recomputed_proof(
    example: Example,
) -> None:
    partition = freeze_partition(example.layout, example.freeze(), "train", POLICY)
    value = read_document(example.layout, partition.manifest, PlayerPartition)
    for change in (
        {"support_digest": "f" * 64},
        {"policy": POLICY.model_copy(update={"frame_stride": 2})},
    ):
        changed = value.model_copy(update=change)
        ref = write_document(
            example.layout,
            example.layout.path("campaigns", "forged", changed.sha256 + ".json"),
            changed,
        )
        with pytest.raises(ValueError, match="support changed"):
            validate_partition(
                example.layout, partition.model_copy(update={"manifest": ref})
            )


def test_all_negative_validation_is_not_a_defined_ap_holdout(example: Example) -> None:
    metadata = json.loads((example.directory / METADATA_FILE).read_bytes())
    for clip in metadata["clips"]:
        if clip["source_id"] == "src_b":
            clip["split"] = "val"
        elif clip["source_id"] == "src_c":
            clip["split"] = "train"
    (example.directory / METADATA_FILE).write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="positive ground-truth"):
        freeze_partition(example.layout, example.freeze(), "val", POLICY)


@pytest.mark.parametrize("field", ["clip_pts", "source_frame_index", "offset"])
def test_freezing_rejects_invalid_native_timeline_or_rgb_ranges(
    example: Example, field: str
) -> None:
    path = example.directory / INDEX_FILE
    with np.load(path) as source:
        data = {key: source[key].copy() for key in source.files}
    data[field][1] = data[field][0]
    np.savez(path, **data)
    with pytest.raises(ValueError, match="sequence must increase|byte ranges"):
        example.freeze()


def test_snapshot_rejects_data_symlink_and_outside_root(example: Example) -> None:
    alias = example.directory.parent / "alias"
    alias.symlink_to(example.directory, target_is_directory=True)
    with pytest.raises(ValueError):
        freeze_existing_store(example.layout, alias, example.bindings)
    with pytest.raises(ValueError):
        data_reference(example.layout, example.layout.repository / "outside.npz")
