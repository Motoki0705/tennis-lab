from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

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


def test_motion_artifact_with_the_old_root_is_rejected(tmp_path: Path) -> None:
    path = save_motion_clip(_clip(), tmp_path / "fixture.motion.npz")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    metadata = json.loads(str(arrays["metadata_json"]))
    metadata["schema_version"] = "coco17_motion_v1"
    arrays["metadata_json"] = np.asarray(json.dumps(metadata))
    np.savez_compressed(path, **arrays)

    with pytest.raises(ValueError, match="coco17_motion_v1.*pelvis joint"):
        load_motion_clip(path)
