from __future__ import annotations

from io import BufferedReader
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tennis_scene.pipeline.storage import codec, scene_index
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from tests.support.tennis_scene.pipeline.component_store_fixtures import (
    Values,
)


def test_component_descriptor_and_array_consume_verified_open_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ClipStore(tmp_path / "store", {"clip": "clip"}, memory_entries=0)
    artifact_codec = ArtifactCodec(Values)
    expected = np.asfortranarray(np.arange(6, dtype=np.float32).reshape(2, 3))
    reference = store.publish(
        "first",
        Values(expected, ("cam0",)),
        artifact_codec,
        schema="values",
        version=1,
        identity={"fixture": "first"},
        dependencies={},
        provenance={"origin": "test"},
    )
    descriptor = store.root / reference.path
    replacement_descriptor = tmp_path / "changed.json"
    replacement_descriptor.write_text('{"changed": true}', encoding="utf-8")
    replacement_array = tmp_path / "changed.npy"
    np.save(replacement_array, np.full_like(expected, -1), allow_pickle=False)
    descriptor_hash = scene_index.sha256
    array_hash = codec.file_digest

    def replace_descriptor(content: bytes) -> Any:
        digest = descriptor_hash(content)
        replacement_descriptor.replace(descriptor)
        return digest

    def replace_array(stream: BufferedReader, algorithm: str) -> Any:
        digest = array_hash(stream, algorithm)
        replacement_array.replace(Path(stream.name))
        return digest

    monkeypatch.setattr(scene_index, "sha256", replace_descriptor)
    monkeypatch.setattr(codec, "file_digest", replace_array)
    actual = store.load(reference, artifact_codec).numbers

    assert not replacement_descriptor.exists()
    assert not replacement_array.exists()
    assert isinstance(actual, np.memmap)
    assert actual.flags.f_contiguous
    np.testing.assert_array_equal(actual, expected)
