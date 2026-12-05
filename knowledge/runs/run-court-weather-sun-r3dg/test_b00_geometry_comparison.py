from __future__ import annotations

import json
import math

import pytest
import torch
from compare_b00_geometries import capture_psnr_db, geometry_statistics
from compare_sun_receivers import floor_receivers, overview_half_extents
from production_jobs import sha
from run_b00_density_diagnostic import completed_checkpoint, stage_directory


def test_floor_receivers_and_widened_post_profiles() -> None:
    tolerance = 0.188
    xyz = torch.tensor([[0, 0, z] for z in (-0.189, -0.188, 0, 0.188, 0.189)], dtype=torch.float64)
    assert floor_receivers(xyz, tolerance).tolist() == [1, 2, 3]

    plan = {"playable_half_extent_m": [5.485, 11.885], "net": {"profile": [[-6.587, 1.07], [6.587, 1.07]]}}
    # The 45° light along X projects its shadow past the outside post.
    q = math.sqrt(0.5)
    extent = overview_half_extents(plan, [(q, 0, q), (-q, 0, q)])
    assert extent.tolist() == pytest.approx([6.587 + 1.07 + 0.6 + 0.05, 11.885 + 0.75])


def test_airborne_statistics_uses_court_metres_and_planar_distance() -> None:
    plan = {
        "nht_from_reference_court": [[2, 0, 0, 10], [0, 2, 0, 6], [0, 0, 2, -2], [0, 0, 0, 1]],
        "playable_half_extent_m": [5, 10],
        "weather_box": {"minimum_m": [-10, -15, 0], "maximum_m": [10, 15, 9.5]},
    }
    court = torch.tensor([[0, 0, 0.5], [5.5, 0, 5], [5.4, 10.4, 2], [0, 0, 0.49], [0, 0, 5.01]])
    xyz = 2 * court + court.new_tensor([10, 6, -2])
    opacity = torch.tensor([[0.25], [0.5], [0.5], [0.5], [0.5]])
    included, stats = geometry_statistics(xyz, opacity, plan)
    assert included.tolist() == [True, True, False, False, False]
    assert stats == {"gaussians": 5, "in_weather_box": 5, "in_airborne_region": 2, "airborne_opacity_sum": 0.75}


def test_capture_psnr_uses_clipped_rgb_without_reorienting_the_target() -> None:
    rendered = torch.tensor([[[-0.3, 1.1], [0.7, 0.2]]]).expand(3, -1, -1)
    target = torch.tensor([[[0.0, 0.8], [0.4, 0.2]]]).expand_as(rendered)
    assert capture_psnr_db(rendered, target) == pytest.approx(-10 * math.log10((0.2**2 + 0.3**2) / 4))
    with pytest.raises(ValueError, match="dimensions differ"):
        capture_psnr_db(rendered, target[:, :1])


def test_diagnostic_resume_requires_matching_arm_and_checkpoint(tmp_path) -> None:
    stage = stage_directory(tmp_path, "screen-only", 3000)
    stage.mkdir(parents=True)
    path = stage / "geometry-003000.pt"
    path.write_bytes(b"checkpoint fixture")
    metrics = {"stage": "geometry", "first_step": 1, "last_step": 3000,
               "checkpoint": str(path), "checkpoint_sha256": sha(path)}
    (stage / "geometry-metrics.json").write_text(json.dumps(metrics))
    opt = {"iterations": 30_000, "densify_grad_normal_threshold": None, "percent_dense": 0.001}
    settings = stage / "geometry-settings.json"
    settings.write_text(json.dumps({"identity": {"seed": 42, "optimization": opt}}))
    assert completed_checkpoint(tmp_path, "screen-only", 3000) == (path, metrics)
    opt["percent_dense"] = 0.01
    settings.write_text(json.dumps({"identity": {"seed": 42, "optimization": opt}}))
    with pytest.raises(ValueError, match="differs"):
        completed_checkpoint(tmp_path, "screen-only", 3000)
