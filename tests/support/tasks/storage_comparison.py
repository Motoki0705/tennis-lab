from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tasks.annotation.storage_comparison import open_store
from src.tasks.base.annotation.artifacts import write_document
from src.tasks.base.annotation.contracts import ArtifactRef
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.storage.comparison.contracts import (
    ComparisonRequest,
    ReadLimits,
    StoreSpec,
)
from src.tasks.base.annotation.storage.comparison.engine import (
    compare,
)
from src.tasks.base.annotation.storage.comparison.sources import capture
from src.utils.data.image_record_store import ImageRecordWriter, encode_rgb_jpeg


@dataclass
class Fixture:
    layout: AnnotationLayout
    root: Path
    specification: ArtifactRef
    captured: ArtifactRef
    request: ComparisonRequest

    def run(self, name: str = "first", **changes: Any):
        request = self.request.model_copy(update=changes)
        request_ref = write_document(
            self.layout, self.layout.path("campaigns", "inputs", name + ".json"), request
        )
        return compare(self.layout, request_ref, self.output(name), open_store)

    def output(self, name: str = "first") -> Path:
        result: Path = self.layout.path("campaigns", "fixture", "jobs", name, "comparison")
        return result


def make_fixture(tmp_path: Path, adapter: str = "image_records") -> Fixture:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    root = tmp_path / "data" / "fixture"
    descriptor = None
    if adapter == "image_records":
        with ImageRecordWriter(root, shard_bytes=900) as writer:
            for index in range(3):
                rgb: NDArray[np.uint8] = np.zeros((32, 48, 3), np.uint8)
                rgb[:] = (200 - index * 15, 10, 40)
                writer.append(encode_rgb_jpeg(rgb), {"id": str(index), "absent": index == 0, "mask": [index, 1]})
            descriptor = writer.finish({"schema": "fixture.v1", "sources": ["one"]})
    elif adapter == "ball_frames":
        from tests.support.tasks.ball_detection.web import ball, frame, write_web_clip
        write_web_clip(root,"chat_annotation/train__fixture",[frame(0),frame(1,ball()),frame(2,ball("unresolved",None))])
    elif adapter == "player_frames":
        from src.tasks.player_detection.generate_dataset.builder import build_dataset
        from tests.support.tasks.player_detection.chat_root import make_synthetic_root

        root = build_dataset(make_synthetic_root(tmp_path).config)
    else:
        raise AssertionError(adapter)
    spec = StoreSpec.model_validate_json(json.dumps({
        "adapter": adapter, "root": {"role": "data", "path": root.relative_to(tmp_path / "data").as_posix()}, "descriptor": descriptor,
    }))
    specification = write_document(layout, layout.path("campaigns", "inputs", "source.json"), spec)
    limits = ReadLimits(maximum_entries=10000, maximum_source_bytes=1024**2, maximum_frames=100, maximum_pixels_per_frame=65536)
    captured = write_document(layout, layout.path("campaigns", "inputs", "capture.json"), capture(layout, specification, limits, open_store))
    request = ComparisonRequest(source=captured, rows=(2, 0, 1), attempts=2, passes=2, limits=limits, maximum_written_bytes=8 * 1024**2, converted_shard_bytes=900)
    return Fixture(layout, root, specification, captured, request)


@pytest.fixture
def fixture(tmp_path: Path) -> Fixture:
    return make_fixture(tmp_path)


def hashes(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
