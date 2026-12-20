from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.tennis_scene.pipeline.components.body.body_placement import BodyPlacementOutput
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from tests.support.tennis_scene.pipeline.trace_player_placement_fixtures import (
    IDENTITY,
    _build_case,
    _reconstruct,
)


def test_windowed_final_rotation_preserves_geometry_after_reload(
    tmp_path: Path,
) -> None:
    # The baseline court transform has independent expectations in
    # test_reconstruction_preserves_known_body_and_renderer_transform.
    baseline = _reconstruct(_build_case())
    case = _build_case(camera_quarter_turn=True)
    case = replace(
        case,
        config=replace(
            case.config,
            orientation_mode="final_rotation",
            solver_method="window_then_whole",
            window_seconds=2 / 30,
            window_overlap_seconds=1 / 30,
        ),
    )
    codec = ArtifactCodec(BodyPlacementOutput)
    payload, arrays = codec.dump(BodyPlacementOutput(_reconstruct(case)), tmp_path)
    loaded = codec.load(
        json.loads(json.dumps(payload, allow_nan=False)), tmp_path, arrays
    ).players
    assert loaded is not None
    for name in ("root_valid", "heading_valid", "smpl_valid", "root_reasons"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(baseline, name))
    for name in (
        "position",
        "yaw",
        "global_orient",
        "vertices_local",
        "body_pose",
        "betas",
    ):
        np.testing.assert_allclose(
            getattr(loaded, name), getattr(baseline, name), atol=2e-6
        )
    np.testing.assert_allclose(loaded.mesh_reprojection_px, 0, atol=1e-3)
    first = loaded.diagnostics["players"][str(IDENTITY)]["intervals"][0]["solver"]
    assert first["orientation_mode"] == "final_rotation"
    assert first["attempts"][0]["windows"]
