from __future__ import annotations

import pytest

from src.tasks.annotation.storage_comparison import open_store
from src.tasks.base.annotation.artifacts import read_document, write_document
from src.tasks.base.annotation.storage.comparison.contracts import (
    CapturedStore,
)
from src.tasks.base.annotation.storage.comparison.engine import (
    compare,
)
from tests.support.tasks.storage_comparison import Fixture
from tests.support.tasks.storage_comparison import fixture as fixture


@pytest.mark.parametrize("limit,value,pattern", [
    ("maximum_entries", 1, "entry budget"),
    ("maximum_source_bytes", 1, "byte limit"),
    ("maximum_frames", 1, "frame count"),
    ("maximum_pixels_per_frame", 1, "pixel limit"),
])
def test_inspection_and_comparison_are_bounded(fixture: Fixture, limit: str, value: int, pattern: str) -> None:
    limits = fixture.request.limits.model_copy(update={limit: value})
    with pytest.raises(ValueError, match=pattern):
        fixture.run(limits=limits)
    assert not (fixture.output() / "policies").exists()


@pytest.mark.parametrize("rows", [(0, 0), (3,)])
def test_read_sample_cannot_duplicate_or_escape_input(fixture: Fixture, rows: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="rows must be unique"):
        fixture.run(rows=rows)
    assert not fixture.output().exists()


def test_captured_reference_cannot_mark_metadata_as_shared_shard(fixture: Fixture) -> None:
    captured = read_document(fixture.layout, fixture.captured, CapturedStore)
    forged = captured.model_copy(update={"files": tuple(f.model_copy(update={"shared_shard": True}) for f in captured.files)})
    forged_ref = write_document(fixture.layout, fixture.layout.path("campaigns", "inputs", "forged.json"), forged)
    with pytest.raises(ValueError, match="shard sharing"):
        fixture.run(source=forged_ref)


def test_output_owner_cannot_redirect_into_another_directory(fixture: Fixture) -> None:
    outside = fixture.layout.repository / "unowned"
    outside.mkdir()
    output = fixture.output()
    output.parent.parent.mkdir(parents=True)
    output.parent.symlink_to(outside, target_is_directory=True)
    request = write_document(fixture.layout, fixture.layout.path("campaigns", "inputs", "redirect.json"), fixture.request)
    with pytest.raises(ValueError, match="symlinks"):
        compare(fixture.layout, request, output, open_store)
    assert not list(outside.iterdir())
