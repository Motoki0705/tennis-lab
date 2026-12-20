from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.tasks.base.annotation.contracts import content_digest
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.storage.migration import (
    Bundle,
    MigrationPlan,
    MigrationStore,
    describe_file,
    dry_run,
)


class Reader:
    def inspect(self, root: Path) -> Bundle:
        files = tuple(
            describe_file(root, path, kind="source")
            for path in ("payload/a.bin", "payload/b.bin")
        )
        return Bundle(
            reader="synthetic",
            selection_digest="a" * 64,
            semantic_digest=content_digest(
                [(item.path, item.digest) for item in files]
            ),
            files=files,
        )


@pytest.fixture
def environment(tmp_path: Path) -> tuple[AnnotationLayout, Path, Reader, MigrationPlan]:
    source = tmp_path / "old"
    (source / "payload").mkdir(parents=True)
    (source / "payload/a.bin").write_bytes(b"first source" * 1024)
    (source / "payload/b.bin").write_bytes(b"second source" * 1024)
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    reader = Reader()
    plan = dry_run(
        layout,
        reader,
        root_id="old-campaign",
        source_root=source,
        mode="copy",
        max_files=2,
    )
    return layout, source, reader, plan


def apply(store: MigrationStore, plan: MigrationPlan, reader: Reader) -> Any:
    return store.apply(
        plan, reader, max_copy_bytes=plan.copy_payload_bytes, max_files=2
    )
