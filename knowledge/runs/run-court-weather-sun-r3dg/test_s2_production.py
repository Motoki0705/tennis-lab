"""Check the caster contract, fixed S1 probes and production dependency chain on CPU."""

from __future__ import annotations

import importlib.util
import subprocess
from functools import cache
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch
from analyze_first_hits import first_hit_geometry, inverse_axes
from compare_sun_receivers import classify_pixels, offsets_allowed
from prepare_run import b00_request, shadow_comparison_ids
from production_jobs import command, plan
from qualify_direct_sun import caster_groups, light_result

FORK_SOURCE = (
    Path(__file__).resolve().parents[3]
    / "outputs/court_detection/campaign/weather-sun-ablation-v1/vendor/r3dg/source"
)


@cache
def fork_court_module() -> ModuleType:
    source = FORK_SOURCE / "tennis_s2/court.py"
    if not source.is_file():
        pytest.skip("The pinned R3DG checkout is required for the fork's CPU math")
    spec = importlib.util.spec_from_file_location("r3dg_court_cpu", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_real_scene_geometry_settings_preserve_the_b00_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not (FORK_SOURCE / "tennis_s2").is_dir():
        pytest.skip("The pinned R3DG checkout supplies the training settings")
    monkeypatch.syspath_prepend(str(FORK_SOURCE))
    settings = importlib.import_module("tennis_s2.settings")
    opt = settings.options("geometry")
    assert opt.densify_grad_normal_threshold == 1e-8
    assert opt.lambda_depth_var == 2e-2
    assert opt.lambda_mask_entropy == 0
    assert opt.iterations == opt.position_lr_max_steps == 30_000
    assert opt.percent_dense == 0.001 and opt.densify_grad_threshold == 2e-4
    assert (
        opt.densify_from_iter,
        opt.densification_interval,
        opt.densify_until_iter,
    ) == (500, 100, 10_000)
    assert settings.options("material").iterations == 10_000


def test_casters_use_inclusive_court_space_centres() -> None:
    court = fork_court_module()
    # scene coordinates = (10 - y/2, -4 + x/2, 3 + z/2)
    transform = [[0, -0.5, 0, 10], [0.5, 0, 0, -4], [0, 0, 0.5, 3], [0, 0, 0, 1]]
    plan = {
        "nht_from_reference_court": transform,
        "weather_box": {
            "reference_court": "court-000",
            "minimum_m": [-4, -1, 0],
            "maximum_m": [2, 3, 5],
        },
    }
    centers = torch.tensor(
        [
            [10.5, -6, 3],
            [8.5, -3, 5.5],
            [9.5, -4, 4],  # corners and interior
            [10, -6.125, 4],
            [10, -2.875, 4],
            [8.375, -4, 4],  # beyond three vertical sides
            [10, -4, 2.875],
            [10, -4, 5.625],
            [10.625, -4, 4],  # below, above and outside fourth side
        ]
    )
    assert court.weather_box_mask(centers, plan).tolist() == [
        True,
        True,
        True,
        *([False] * 6),
    ]


def test_shadow_must_extend_away_from_sun_and_end_near_the_prediction() -> None:
    court = fork_court_module()
    sun = torch.tensor([0, -1, 1], dtype=torch.float32)
    distances, direction, expected = court.profile_distances(1.07, sun, sun.device)
    np.testing.assert_allclose(direction.numpy(), [0, 1])
    assert expected == pytest.approx(1.07)
    forward = (distances < 0) | (distances > 1.07)
    backward = distances > 0
    assert court.shadow_interval(distances, forward, expected, 0.188)["passed"]
    assert not court.shadow_interval(distances, backward, expected, 0.188)["passed"]
    assert not court.shadow_interval(distances, np.zeros(161), expected, 0.188)[
        "passed"
    ]


def test_direct_probe_keeps_the_eight_frozen_angle_pairs_in_input_order(
    tmp_path: Path,
) -> None:
    rows = [
        {
            "camera": {"base_sample_id": str(i)},
            "light": {"azimuth_deg": a, "elevation_deg": e},
        }
        for i, (a, e) in enumerate(
            [
                (0, 45),
                (0, 75),
                (90, 45),
                (90, 75),
                (180, 45),
                (180, 75),
                (270, 45),
                (270, 75),
            ]
            + [(90, 15), (0, 75)]
        )
    ]
    assert shadow_comparison_ids(rows) == ["0", "2", "3", "4", "5", "6", "7", "9"]
    with pytest.raises(ValueError, match="all eight"):
        shadow_comparison_ids(rows[:-4])
    with pytest.raises(ValueError, match="pinned S1 receiver plan"):
        b00_request(tmp_path, tmp_path, tmp_path, "production")


def test_production_chain_blocks_before_gpu_if_a_predecessor_is_incomplete(
    tmp_path: Path,
) -> None:
    work = tmp_path / "production"
    bootstrap = tmp_path / "probe/geometry-003000.pt"
    jobs = plan(work, bootstrap)
    assert len(jobs) == 11
    assert jobs[0]["args"] == [
        "fit", "geometry", "--stop-after", "6000", "--save-every", "500",
        "--resume", str(bootstrap), "--expected-start-step", "3000",
    ]
    assert jobs[0]["depends_on"] == [str(bootstrap.with_name("geometry-metrics.json"))]
    assert jobs[-1]["args"] == [
        "probe",
        "--checkpoint",
        str(work / "geometry-030000/geometry-030000.pt"),
    ]
    assert all(
        curr["depends_on"] == [prev["receipt"]]
        for prev, curr in zip(jobs, jobs[1:], strict=False)
    )
    visibility = next(j for j in jobs if j["name"] == "visibility")
    assert visibility["args"] == [
        "bake",
        "--checkpoint",
        str(work / "geometry-030000/geometry-030000.pt"),
    ]
    trace = jobs[-1]
    assert trace["name"] == "direct-sun-v2"
    assert trace["depends_on"] == [visibility["receipt"]]
    # A missing successful bake receipt must short-circuit before systemd can launch.
    shell = command(trace, tmp_path, work, tmp_path / "request.json", "a" * 64)
    assert "gpu_stage.sh" in shell and " direct-sun-v2 --request " in shell
    result = subprocess.run(
        ["bash", "-xc", shell], capture_output=True, text=True, check=False, timeout=2
    )
    assert result.returncode == 1
    assert (
        "visibility-metrics.json" in result.stderr
        and "systemd-run" not in result.stderr
    )


def test_v2_caster_boundary_and_shadow_fraction() -> None:
    plan = {
        "playable_half_extent_m": [5.0, 10.0],
        "ground_alignment_q95_m": 0.188,
        "net": {"post_x_m": 6.0},
    }
    centers = np.array([
        [2.0, 2.0, 5.0], [5.51, 2.0, 0.1], [1.0, 0.3, 0.2],
        [5.5, 2.0, 0.188], [2.0, 2.0, 0.19], [5.4, 10.4, 0.04],
    ])
    groups = caster_groups(centers, plan)
    np.testing.assert_array_equal(groups, [0, 1, 2, 3, 4, 1])

    light = {"azimuth_deg": 90, "shadow_checks": {"net_midpoint": False,
             "negative_x_post": True, "positive_x_post": True}}
    ids = np.array([10, 20, 30, 40, 50, 60])
    weights = np.array([0.6, 0, 0.2, 0.1, 0.03, 0.3], dtype=np.float32)
    visibility = np.array([0.4] * 12 + [0.5] + [1.0] * 7, dtype=np.float32)
    hits = np.array([10] * 11 + [40] + [-1] * 8)
    measured = light_result(light, visibility, hits, ids, groups, weights)
    assert measured["passed"] and measured["real_blocked_fraction"] == 0.55
    assert measured["fake_blocked_fraction"] == 0.05
    assert measured["groups"]["height_at_least_5m"]["max_pixel_weight"] == pytest.approx(0.6)

    hits[10] = 50
    assert not light_result(light, visibility, hits, ids, groups, weights)["passed"]
    hits[10] = -1
    incomplete = light_result(light, visibility, hits, ids, groups, weights)
    assert not incomplete["passed"] and incomplete["unattributed_blocked_floor_points"] == 1
    hits[10] = 10
    light["shadow_checks"]["positive_x_post"] = False
    assert not light_result(light, visibility, hits, ids, groups, weights)["passed"]


def test_first_hit_opacity_uses_rotated_anisotropic_axes() -> None:
    quaternion = np.array([[np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)]] * 2)
    axes = inverse_axes(quaternion, np.array([[1.0, 0.2, 0.3]] * 2))
    xy = 0.5 / np.sqrt(2)
    centers = np.array([[xy, xy, 2.0], [-xy, xy, 2.0]])
    distance, opacity = first_hit_geometry(
        np.zeros((2, 3)), np.array([0.0, 0.0, 1.0]), centers, axes,
        np.array([0.8, 0.8], dtype=np.float32),
    )
    np.testing.assert_allclose(distance, [2.0, 2.0])
    np.testing.assert_allclose(opacity, 0.8 * np.exp([-0.125, -3.125]), rtol=1e-6)


def test_alpha_compositing_classifies_fake_loss_and_keeps_missing_floor() -> None:
    samples = torch.tensor([
        [0.10, 0.80, 0.22, 0.18, 0.29, 0.01],
        [0.02, 0.07, 0.01, 0.00, 0.00, 0.04],
        [0.30, 0.50, 0.00, 0.00, 0.20, 0.00],
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    ])
    stats, visibility, labels = classify_pixels(samples, torch.ones(4, dtype=torch.bool))
    torch.testing.assert_close(visibility, torch.tensor([0.125, 2 / 7, 0.6, torch.nan]), equal_nan=True)
    assert labels.tolist() == [2, 4, 0, -1]
    assert stats["near_floor_false_points"] == 1 and stats["fake_blocked_fraction_of_roi"] == 0.25
    assert stats["measured_points"] == 3 and not stats["floor_passed"]
    assert offsets_allowed({"lights": [{"top_down_floor": stats}]})
    stats["elevated_false_points"] = 2
    assert not offsets_allowed({"lights": [{"top_down_floor": stats}]})
