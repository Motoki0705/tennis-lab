from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.tasks.person_tracking.archive import load_features, save_features
from src.tasks.person_tracking.contracts import ScoreOrigin
from tests.support.tasks.person_tracking.unscored_observations_fixtures import mixed


def test_archive_preserves_mixed_score_origins_and_rejects_v2_until_migrated(
    tmp_path: Path,
) -> None:
    original = mixed()
    path = tmp_path / "mixed.npz"
    save_features(path, [original], {"annotation_revision": "a" * 64})
    loaded, provenance = load_features(path)
    assert loaded[0].score_at(1) is None
    assert loaded[0].score_origins().tolist() == [
        ScoreOrigin.MODEL,
        ScoreOrigin.MISSING,
    ]
    np.testing.assert_array_equal(loaded[0].scores, original.scores)
    assert provenance == {"annotation_revision": "a" * 64}
    with np.load(path, allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    metadata = json.loads(arrays["metadata"].item())
    assert metadata["schema"] == "person_detection_features_v3"
    metadata["schema"] = "person_detection_features_v2"
    arrays["metadata"] = np.asarray(json.dumps(metadata))
    del arrays["score_origin"]
    legacy = tmp_path / "legacy.npz"
    np.savez_compressed(legacy, **arrays)
    with pytest.raises(ValueError, match="requires explicit migration") as error:
        load_features(legacy)
    assert str(legacy) in str(error.value)
    assert "src.tasks.person_tracking.scripts.migrate_features" in str(error.value)
    metadata["schema"] = "person_detection_features_v3"
    arrays["metadata"] = np.asarray(json.dumps(metadata))
    broken = tmp_path / "missing-origin.npz"
    np.savez_compressed(broken, **arrays)
    with pytest.raises(ValueError, match="fields differ"):
        load_features(broken)
