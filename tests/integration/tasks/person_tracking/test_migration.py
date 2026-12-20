import json
from pathlib import Path

import numpy as np
import pytest

from src.tasks.person_tracking.archive import load_features
from src.tasks.person_tracking.contracts import ScoreOrigin
from src.tasks.person_tracking.migration import migrate_v2_features
from tests.support.tasks.person_tracking.archive import write_v2_features


def test_v2_migration_preserves_arrays_provenance_and_source_bytes(tmp_path: Path) -> None:
    source = tmp_path / "v2.npz"
    write_v2_features(source)
    before = source.read_bytes()
    destination = tmp_path / "new" / "v3.npz"

    assert migrate_v2_features(source, destination) == destination

    assert source.read_bytes() == before
    with np.load(source, allow_pickle=False) as old, np.load(destination, allow_pickle=False) as new:
        assert set(new.files) == {*old.files, "score_origin"}
        for name in set(old.files) - {"metadata"}:
            np.testing.assert_array_equal(new[name], old[name])
            assert new[name].dtype == old[name].dtype
        metadata = json.loads(new["metadata"].item())
        assert metadata == {
            **json.loads(old["metadata"].item()), "schema": "person_detection_features_v3",
        }
        np.testing.assert_array_equal(new["score_origin"], np.full(2, ScoreOrigin.LEGACY, np.uint8))
    frames, provenance = load_features(destination)
    assert [frame.frame for frame in frames] == [0, 1, 2]
    assert [frame.rows.tolist() for frame in frames] == [[7], [], [11]]
    assert frames[0].score_at(0) == 0.0
    assert frames[2].score_at(0) == 0.75
    assert provenance == metadata["provenance"]
    with pytest.raises(ValueError, match="requires explicit migration"):
        load_features(source)
