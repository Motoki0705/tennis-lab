from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tests.support.tasks.base.data.dataset_writer_fixtures import _Writer


class _Meta:
    def __init__(self, d: dict) -> None:
        self._d = d

    def to_dict(self) -> dict:
        return self._d


def test_write_scene_files_roundtrip(tmp_path: Path) -> None:
    w = _Writer(tmp_path / "out")
    scene_path = w.scenes_dir / "scene_0000"
    scene_path.mkdir()
    arrays: dict[str, np.ndarray] = {
        "position": np.arange(6).reshape(3, 2).astype(np.float32)
    }
    w._write_scene_files(
        scene_path,
        scene_meta=_Meta({"num_frames": 3}),
        scalars={"num_cameras": 2},
        arrays=arrays,
    )
    assert json.loads((scene_path / "meta.json").read_text()) == {"num_frames": 3}
    assert json.loads((scene_path / "scalars.json").read_text()) == {"num_cameras": 2}
    loaded = np.load(scene_path / "position.npy")
    assert np.array_equal(loaded, arrays["position"])
