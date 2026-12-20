"""Inspection contracts use tiny array fixtures, never screenshot evidence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.tasks.blcs.visualization.review.inspection import (
    normalization_diagnostic,
    shot_events,
)
from src.utils.schema.court_normalization import (
    normalize_court_position,
)
from tests.support.tasks.blcs.visualization.review.inspection_fixtures import _evidence
from tests.support.tasks.blcs_inspection import _scene
from tests.support.tasks.blcs_inspection import review_root as review_root


def test_reprojection_detects_saved_outlier_and_visibility_disagreement(
    review_root: Path,
) -> None:
    scene = _scene(review_root)
    uv = np.load(scene / "cam_0_ball_uv.npy")
    uv[0, 0] += 0.1
    np.save(scene / "cam_0_ball_uv.npy", uv)
    vis = np.load(scene / "cam_0_ball_vis.npy")
    vis[1] = False
    np.save(scene / "cam_0_ball_vis.npy", vis)
    camera = _evidence(review_root)["cameras"][0]
    assert camera["ball"]["error_px"][0] == pytest.approx(128, abs=0.001)
    assert camera["ball"]["summary"]["visibility_mismatches"] == 1
    assert camera["ball"]["saved_visibility"][1] is False
    assert camera["ball"]["expected_visibility"][1] is True


def test_missing_observations_remain_missing_while_3d_is_available(
    review_root: Path,
) -> None:
    scene = _scene(review_root)
    for name in (
        "cam_0_ball_uv",
        "cam_0_court_kp_vis",
        "ball_vel_world",
        "ball_vel_norm",
    ):
        (scene / f"{name}.npy").unlink()
    evidence = _evidence(review_root)
    camera = evidence["cameras"][0]
    assert camera["ball"]["saved_uv"] is None
    assert camera["ball"]["error_px"] is None
    assert camera["court"]["saved_visibility"] is None
    assert camera["court"]["summary"]["visibility_mismatches"] is None
    assert camera["ball"]["projected_uv"][0] is not None
    assert evidence["ball"]["velocity_mps"] is None
    assert evidence["ball"]["normalization"]["velocity"]["status"] == "missing"


def test_nonfinite_observations_are_json_null_with_a_count(review_root: Path) -> None:
    scene = _scene(review_root)
    uv = np.load(scene / "cam_0_ball_uv.npy")
    uv[1, 0] = np.nan
    np.save(scene / "cam_0_ball_uv.npy", uv)
    camera = _evidence(review_root)["cameras"][0]
    assert camera["ball"]["saved_uv"][1][0] is None
    assert camera["ball"]["error_px"][1] is None
    assert camera["ball"]["summary"]["invalid_saved_uv"] == 1


def test_discarded_continuations_are_not_active_events(review_root: Path) -> None:
    events = _evidence(review_root)["events"]
    first = {e["field"]: e for e in events if e["shot_index"] == 0}
    assert first["t_start"]["kind"] == "hit"
    assert first["t_bounce1"]["status"] == "on_trajectory"
    assert first["t_bounce1"]["time_seconds"] == pytest.approx(1 / 30)
    assert first["t_bounce2"]["status"] == "after_shot"
    assert first["t_bounce2"]["frame"] == 3
    assert first["t_bounce3"]["status"] == "outside_scene"
    assert first["t_return"]["status"] == "on_trajectory"  # retained boundary
    assert first["t_net"]["status"] == "not_recorded"


def test_missing_and_malformed_shots_do_not_become_invented_events() -> None:
    assert shot_events({}, frames=4, fps=30) is None
    events = shot_events({"shots": [{"t_start": 0}]}, frames=4, fps=30)
    assert events is not None and events[1]["status"] == "missing"
    assert events[0]["shot_index"] is None  # do not invent a missing saved ID
    with pytest.raises(ValueError, match="integer"):
        shot_events({"shots": [{"t_start": 0.0}]}, frames=4, fps=30)
    with pytest.raises(ValueError, match="output frame"):
        shot_events({"shots": [{"t_start": 0, "t_net": -2}]}, frames=4, fps=30)


def test_normalized_pairs_are_compared_without_replacing_saved_world_values() -> None:
    value = np.array([[5.485, 11.885, 1.07]], dtype=np.float32)
    normalized = normalize_court_position(value)
    assert normalization_diagnostic(value, normalized, velocity=False)["status"] == "ok"
    assert (
        normalization_diagnostic(value, value / [5.485, 11.885, 1.07], velocity=False)[
            "status"
        ]
        == "mismatch"
    )
    assert normalization_diagnostic(value, None, velocity=False)["status"] == "missing"
