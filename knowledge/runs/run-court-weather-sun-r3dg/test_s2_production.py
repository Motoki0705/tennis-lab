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
from prepare_run import b00_request, shadow_comparison_ids
from production_jobs import command, plan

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
    jobs = plan(work, tmp_path / "geometry-000620.pt")
    assert jobs[0]["name"] == "fixture"
    assert jobs[-1]["args"] == [
        "probe",
        "--checkpoint",
        str(work / "material-010000/material-010000.pt"),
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
    material = next(j for j in jobs if j["name"] == "material-000500")
    assert material["depends_on"] == [visibility["receipt"]]
    # A missing successful bake receipt must short-circuit before systemd can launch.
    shell = command(material, tmp_path, work, tmp_path / "request.json", "a" * 64)
    result = subprocess.run(
        ["bash", "-xc", shell], capture_output=True, text=True, check=False, timeout=2
    )
    assert result.returncode == 1
    assert (
        "visibility-metrics.json" in result.stderr
        and "systemd-run" not in result.stderr
    )
