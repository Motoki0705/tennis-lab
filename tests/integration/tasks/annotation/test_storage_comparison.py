from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.tasks.annotation.storage_comparison import open_store
from src.tasks.base.annotation.artifacts import read_document
from src.tasks.base.annotation.contracts import content_digest
from src.tasks.base.annotation.storage.comparison.contracts import (
    StoreSpec,
)
from src.tasks.base.annotation.storage.comparison.engine import (
    ConvertedRecords,
)
from src.tasks.base.annotation.storage.contracts import Inventory
from tests.support.tasks.storage_comparison import fixture as fixture
from tests.support.tasks.storage_comparison import hashes, make_fixture


@pytest.mark.parametrize("adapter", ["image_records", "ball_frames", "player_frames"])
def test_formats_copies_and_caches_preserve_same_inputs(tmp_path: Path, adapter: str) -> None:
    fixture = make_fixture(tmp_path, adapter)
    before = hashes(fixture.root)
    report = fixture.run()
    assert len(report.policies) == 12 and report.adopted_policy is None
    assert [row.row for row in report.rows] == [2, 0, 1]
    assert hashes(fixture.root) == before
    spec = read_document(fixture.layout, fixture.specification, StoreSpec)
    native = open_store(spec, fixture.root)
    converted = ConvertedRecords(fixture.output() / "converted")
    assert len(converted) == len(native)
    assert content_digest(native.metadata) == content_digest(converted.metadata)
    for row in range(len(native)):
        assert native.jpeg(row) == converted.jpeg(row)
        assert content_digest(native.labels(row)) == content_digest(converted.labels(row))
    labels: dict[str, Any] = dict(native.labels(0))
    if adapter == "ball_frames":
        assert labels["frame"]["balls"] == [] and native.labels(2)["frame"]["balls"][0]["kind"] == "unresolved"
    if adapter == "player_frames":
        assert labels["frame"]["confirmed_empty"]["hex"] == "01"
        assert labels["instances"]["bbox_xyxy"]["shape"] == [0, 4]
    for policy in report.policies:
        passes = [p for attempt in policy.attempts for p in attempt.passes]
        expected_decodes = {"decode": 12, "private_rgb": 6, "shared_rgb": 3}[policy.cache]
        assert sum(p.decoded_frames for p in passes) == expected_decodes
        assert sum(p.cache_hits for p in passes) == 12 - expected_decodes
        measured = read_document(fixture.layout, policy.inventory, Inventory)
        unique = {(e.device, e.inode): e for e in measured.entries}
        assert measured.allocated_bytes == sum(e.allocated_bytes for e in unique.values())
        if policy.shards == "share":
            shard_entries = [e for e in measured.entries if e.path.endswith(".bin")]
            assert len(shard_entries) == 3 * len({(e.device, e.inode) for e in shard_entries})
            assert measured.hardlinked_files >= len(shard_entries)
        else:
            copied = [e for e in measured.entries if "/policies/" in e.path and e.path.endswith(".bin")]
            assert len({(e.device, e.inode) for e in copied}) == len(copied)
    assert report.reserved_written_bytes <= fixture.request.maximum_written_bytes
