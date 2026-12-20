from __future__ import annotations

from pathlib import Path

import numpy as np

from src.tasks.plcs.motion import (
    load_motion_clip,
    save_motion_clip,
)
from tests.support.tasks.plcs.motion.contract_fixtures import _clip


def test_motion_artifact_round_trip_is_pickle_free_and_exact(tmp_path: Path) -> None:
    original = _clip()
    path = save_motion_clip(original, tmp_path / "fixture.motion.npz")

    with np.load(path, allow_pickle=False) as archive:
        assert all(archive[key].dtype != np.dtype(object) for key in archive.files)
    loaded = load_motion_clip(path)

    assert loaded.metadata() == original.metadata()
    np.testing.assert_array_equal(loaded.timestamps_s, original.timestamps_s)
    np.testing.assert_array_equal(loaded.joints_3d_m, original.joints_3d_m)
    np.testing.assert_array_equal(
        loaded.root_translation_m, original.root_translation_m
    )
    np.testing.assert_array_equal(loaded.root_rotation, original.root_rotation)
    np.testing.assert_array_equal(loaded.joint_confidence, original.joint_confidence)
    np.testing.assert_array_equal(loaded.frame_valid, original.frame_valid)
    assert not loaded.joints_3d_m.flags.writeable
