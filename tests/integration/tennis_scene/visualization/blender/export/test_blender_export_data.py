from __future__ import annotations

from pathlib import Path

import numpy as np

from src.tennis_scene.visualization.blender.export.pointcache import read_pc2, write_pc2


def test_pc2_round_trip_preserves_frames_and_header(tmp_path: Path) -> None:
    frames = np.random.default_rng(0).normal(size=(5, 7, 3)).astype(np.float32)
    path = tmp_path / "mesh.pc2"

    write_pc2(path, frames, start_frame=3.0)
    loaded, start, rate = read_pc2(path)

    np.testing.assert_array_equal(loaded, frames)
    assert (start, rate) == (3.0, 1.0)
    assert path.stat().st_size == 32 + frames.nbytes
