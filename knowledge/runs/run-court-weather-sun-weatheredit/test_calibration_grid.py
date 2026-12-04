import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
from calibration_metrics import measure_weather
from frozen_views import IMAGE_SIZE, sha256
from geometry_qa import GEOMETRY_RULE
from grid_cache import RECIPES, assemble, checked_gates
from ladder_report import summarize
from PIL import Image
from smoke import GRID, GRID_PROXY_SHA, MANIFEST_SHA, QA_ANCHORS_SHA, grid_geometry_gate


def test_weather_metrics_use_paired_court_rois_and_open_ray_support() -> None:
    a0 = np.repeat(np.array([[0.8, 0.2, 0.4, 1.0, 0.0]])[..., None], 3, axis=2)
    edited = a0 * 0.5 + 0.25
    t = np.array([[0.5, 1.0, 0.75, 0.5, 0.0]])
    distance = np.array([[8.0, 5.0, 12.0, np.inf, 3.0]])
    masks = {
        "court-000": np.array([[True, True, False, False, False]]),
        "court-001": np.array([[False, False, True, True, False]]),
        "line_core": np.array([[True, False, False, False, True]]),
        "line_band": np.array([[True, False, False, False, True]]),
        "court_near_line": np.array([[False, True, False, False, True]]),
    }
    result = measure_weather(a0, edited, t, distance, masks)
    assert result["court"]["pixels"] == 4
    assert result["court"]["coverage_10"] == 0.75
    assert result["court"]["attenuation_p50"] == 0.375
    assert result["distance"]["court_without_proxy_pixels"] == 1
    assert result["distance"]["distance_bins"][2]["attenuation_p50"] == 0.25
    assert result["distance"]["distance_bins"][3]["attenuation_p50"] is None
    assert result["line_contrast"]["retention"] == pytest.approx(0.5)
    assert result["surface_contrast"]["pixels"] == 3
    assert result["surface_contrast"]["retention"] == pytest.approx(28 / 53)
    t[0, 0] = np.nan
    with pytest.raises(ValueError, match="valid T/depth"):
        measure_weather(a0, edited, t, distance, masks)


def test_candidate_gate_requires_calibration_inventory_and_both_thresholds() -> None:
    keys = {f"id{index}" for index in range(32)}
    rows = []
    gates = {}
    for count, name in enumerate(RECIPES):
        points = [
            {
                "candidate": name,
                "base_sample_id": key,
                "geometry_points": [
                    {
                        "a0_xy": [1.0, 1.0],
                        "displacement_px512": None
                        if count == 2 and i < 2
                        else 2.01
                        if count == 1
                        else 2.0,
                        "reason": "fixture_miss" if count == 2 and i < 2 else None,
                    }
                ],
                "color": {
                    "raster_quality": {
                        "whole_frame": {"vendor": {"nonfinite_pixels": 0}}
                    }
                },
            }
            for i, key in enumerate(sorted(keys))
        ]
        rows.extend(points)
        gates[name] = grid_geometry_gate(points)
    calibration = {
        "schema": "court_weather_sun_w1_grid_qa_v1",
        "view_manifest_sha256": MANIFEST_SHA,
        "qa_anchors_sha256": QA_ANCHORS_SHA,
        "proxy_manifest_sha256": GRID_PROXY_SHA,
        "build_sha256": "build",
        "geometry_rule": GEOMETRY_RULE,
        "candidate_settings": GRID,
        "views": rows,
        "gates": gates,
    }
    checked = checked_gates(calibration, keys, "build")
    first, second, third = list(RECIPES)[:3]
    assert checked[first]["passed"]
    assert not checked[second]["checks"]["displacement_p95"]
    assert not checked[third]["checks"]["vendor_missing"]
    checked[second]["passed"] = True
    with pytest.raises(ValueError, match="QA result changed"):
        checked_gates(calibration, keys, "build")


def test_grid_report_uses_the_shared_contrast_on_the_matching_views() -> None:
    name = "rain-g1"
    bins = [
        {
            "pixels": 1,
            "attenuation_p50": 0.1,
            "attenuation_p95": 0.1,
            "coverage_10": 1.0,
        }
    ] * 4
    rows = [
        {
            "base_sample_id": str(i),
            "candidate": name,
            "effect_matches_assignment": i < 16,
            "assigned_strength": "weak" if i < 8 else "medium",
            "color": {
                "contrast": {"a0": {"contrast": 0.8}, "vendor": {"contrast": 0.2}}
            },
            "weather_metrics": {
                "court": {"coverage_10": 0.1},
                "line": {"coverage_10": 0.2},
                "surface_contrast": {"retention": 0.7},
                "line_contrast": {
                    "retention": 0.5 if i < 8 else 0.7 if i < 16 else 0.0
                },
            },
            "attenuation": {"distance_bins": bins},
            "geometry": {"a0_anchors": 1, "paired": 1},
            "tile_overlaps": 4,
            "gpu_used_mib": 20,
            "peak_allocated_bytes": 512,
            "peak_reserved_bytes": 1024,
            "host_peak_rss_bytes": 2048,
            "raster_cuda_ms": 1.0,
            "elapsed_seconds": 0.01,
            "compose_seconds": 0.01,
            "jpeg_bytes": 100,
            "jpeg_sha256": f"{i:064x}",
        }
        for i in range(32)
    ]
    calibration = {
        "schema": "court_weather_sun_w1_grid_qa_v1",
        "candidate_settings": {"rain": {name: RECIPES[name]}},
        "views": rows,
        "gates": {name: {"passed": True}},
        "view_manifest_sha256": MANIFEST_SHA,
        "qa_anchors_sha256": QA_ANCHORS_SHA,
        "geometry_rule": GEOMETRY_RULE,
        "proxy": "shared_weather_proxy_v1",
        "strength_status": "pending",
        "forecast": {},
    }
    stage = summarize(calibration)["steps"][name]
    assert stage["anchors"] == 32 and stage["views"] == 16
    assert stage["contrast_retention_p50"] == pytest.approx(0.6)
    assert stage["calibration_matched"]["all"]["line_contrast_retention"] == {
        "n": 16,
        "p50": 0.6,
    }
    assert (
        stage["calibration_matched"]["medium"]["line_contrast_retention"]["p50"] == 0.7
    )


def test_cpu_assembly_selects_original_effect_and_strength_and_checks_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    cache = tmp_path / "cache"
    levels = {"weak": 1, "medium": 2}
    selection = {
        effect: {level: f"{effect}-g{index}" for level, index in levels.items()}
        for effect in GRID
    }
    selected = tmp_path / "selection.json"
    selected.write_text(json.dumps(selection))
    rows = [
        {
            "base_sample_id": f"{effect}-{level}",
            "a0_jpeg": {"sha256": "0" * 64},
            "edit": {"weather": {"kind": effect, "strength": level}},
        }
        for effect in GRID
        for level in levels
    ]
    monkeypatch.setattr(
        "grid_cache.FrozenViews.read",
        lambda *_: Namespace(sha=MANIFEST_SHA, root=inputs),
    )
    monkeypatch.setattr("grid_cache.edit_rows", lambda _: rows)
    expected = {}
    for effect, choices in selection.items():
        for level, name in choices.items():
            root = cache / name
            root.mkdir(parents=True)
            images = {}
            for i, row in enumerate(rows):
                key = row["base_sample_id"]
                if not key.startswith(effect + "-"):
                    continue
                path = root / (key + ".jpg")
                Image.new("RGB", IMAGE_SIZE, (30 * i, 40 * levels[level], 70)).save(
                    path
                )
                data = path.read_bytes()
                images[key] = {"path": path.name, "sha256": sha256(data)}
                if key == f"{effect}-{level}":
                    expected[key] = data
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "schema": "court_weather_sun_w1_candidate_cache_v1",
                        "plan": {
                            "name": name,
                            "recipe": RECIPES[name],
                            "view_manifest_sha256": MANIFEST_SHA,
                            "generator_commit": "1" * 40,
                            "build_sha256": "2" * 64,
                            "calibration_sha256": "3" * 64,
                            "train_depth_sha256": "4" * 64,
                        },
                        "images": images,
                    }
                )
            )
    output = tmp_path / "output"
    args = Namespace(inputs=inputs, cache=cache, selection=selected, output=output)
    assemble(args)
    assert {
        p.stem: p.read_bytes() for p in (output / "edited-jpegs").iterdir()
    } == expected
    (cache / "fog-g2" / "fog-medium.jpg").write_bytes(b"tampered")
    args.output = tmp_path / "bad"
    with pytest.raises(ValueError, match="Selected cached JPEG changed"):
        assemble(args)
    assert not args.output.exists()
