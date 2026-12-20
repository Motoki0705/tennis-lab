from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

from src.tasks.base.annotation.contracts import ArtifactRef, content_digest
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.player_detection.data.snapshots.contracts import (
    SelectionPolicy,
    SourceBinding,
)
from src.tasks.player_detection.data.snapshots.store import (
    freeze_existing_store,
)
from src.tasks.player_detection.data.store import (
    METADATA_FILE,
)
from tests.support.tasks.player_detection.chat_root import (
    make_synthetic_root,
    player,
    publish_player_annotation,
    write_clip,
)
from tests.support.tasks.player_detection.store import build_fixture_store

SPLITS = {"src_a": "train", "src_b": "train", "src_c": "val", "src_d": "test"}


POLICY = SelectionPolicy(
    require_reviewed=True,
    require_located_players=True,
    min_visible_box_px=4.0,
    frame_stride=1,
)


@dataclass
class Example:
    layout: AnnotationLayout
    directory: Path
    bindings: tuple[SourceBinding, ...]

    def freeze(self) -> ArtifactRef:
        result: ArtifactRef = freeze_existing_store(
            self.layout, self.directory, self.bindings
        )
        return result


@pytest.fixture(scope="module")
def store_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Encode the four source clips and build their store once per worker."""
    synthetic_root = make_synthetic_root(tmp_path_factory.mktemp("snapshot_inputs"))
    for source, clip in (("src_c", "f020-026"), ("src_d", "f030-036")):
        manifest = write_clip(synthetic_root.root, source, clip)
        publish_player_annotation(
            synthetic_root.root, manifest, {1: [player("p1", [10.0, 10.0, 30.0, 40.0])]}
        )
    directory: Path = build_fixture_store(synthetic_root.config)
    metadata = json.loads((directory / METADATA_FILE).read_bytes())
    for clip in metadata["clips"]:
        clip["split"] = SPLITS[clip["source_id"]]
    for key, field in (("clips_by_split", None), ("frames_by_split", "stored_frames")):
        metadata["counts"][key] = {
            split: sum(
                c[field] if field else 1
                for c in metadata["clips"]
                if c["split"] == split
            )
            for split in ("train", "val", "test")
        }
    (directory / METADATA_FILE).write_text(json.dumps(metadata))
    return directory


@pytest.fixture
def example(tmp_path: Path, store_template: Path) -> Example:
    # Tests corrupt individual store files and create siblings, so never link
    # to the template or share an annotation registry between them.
    directory = tmp_path / "data" / "player_detection" / store_template.name
    shutil.copytree(store_template, directory)
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    return Example(
        layout,
        directory,
        tuple(
            SourceBinding(
                store_source_id=key, source_id=content_digest(["source", key])
            )
            for key in SPLITS
        ),
    )
