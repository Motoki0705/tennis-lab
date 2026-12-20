from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.tennis_scene.motion_alignment.temporal import (
    PlacementRejection,
)
from src.tennis_scene.pipeline.components.body.body_placement import BodyPlacementOutput
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from tests.support.tennis_scene.pipeline.trace_player_placement_fixtures import (
    IDENTITY,
    _build_case,
    _reconstruct,
)


def test_placement_artifact_keeps_rejected_interval_diagnostics(tmp_path: Path) -> None:
    case = _build_case()
    case.skeleton.positions[0, 1, :, 0] += 0.3
    case = replace(case, config=replace(case.config, max_nfev=1))
    codec = ArtifactCodec(BodyPlacementOutput)
    payload, arrays = codec.dump(BodyPlacementOutput(_reconstruct(case)), tmp_path)
    loaded = codec.load(
        json.loads(json.dumps(payload, allow_nan=False)), tmp_path, arrays
    ).players
    assert loaded is not None
    first, second = loaded.diagnostics["players"][str(IDENTITY)]["intervals"]
    assert first["status"] == "rejected"
    assert first["solver"]["attempts"][0]["final_solve"]["status"] == 0
    assert first["solver"]["initial_rotation"]["step_count"] == 2
    assert first["validity"]["solver_valid_frames"] == 0
    np.testing.assert_array_equal(
        loaded.root_reasons[0, :3], PlacementRejection.SOLVER_FAILED
    )
    assert second["validity"]["mesh_valid_frames"] == 2
