from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from check_relighting import match_intersection, run_qa, validate_arrays
from numpy.typing import NDArray
from production_geometry import geometry_receipt
from run_gsir import (
    check_native_sources,
    check_request,
    publish_images,
    sha256,
    vendor_environment,
)


def _json(path: Path, data: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return sha256(path)


def test_production_geometry_predecessor_needs_completed_step_and_receipt(tmp_path: Path) -> None:
    request_sha = _json(tmp_path / "request.json", {})
    metrics = {
        "status": "completed", "last_step": 10000, "checkpoint_sha256": "a" * 64,
        "captures_available": 429,
    }
    metrics_path = tmp_path / "metrics.jsonl"
    pin_sha, view_sha = "b" * 64, "c" * 64
    receipt = {
        "schema": "tennis_s1_stage_receipt_v1", "stage": "geometry",
        "request_sha256": request_sha, "metrics_sha256": _json(metrics_path, metrics),
        "runtime_lock_sha256": pin_sha, "view_manifest_sha256": view_sha,
        "output_files": {"geometry.pt": "a" * 64},
    }
    receipt_path = tmp_path / "receipt.json"
    with pytest.raises(FileNotFoundError, match="receipt.json"):
        geometry_receipt(tmp_path, 10000, pin_sha, view_sha)
    _json(receipt_path, receipt)
    assert geometry_receipt(tmp_path, 10000, pin_sha, view_sha) == receipt
    with pytest.raises(ValueError, match="completed geometry at step 12500"):
        geometry_receipt(tmp_path, 12500, pin_sha, view_sha)
    with pytest.raises(ValueError, match="pinned inputs"):
        geometry_receipt(tmp_path, 10000, pin_sha, "d" * 64)
    _json(metrics_path, {**metrics, "checkpoint_sha256": "e" * 64})
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        geometry_receipt(tmp_path, 10000, pin_sha, view_sha)


def test_queue_environment_resolves_wsl_driver_tools(tmp_path: Path) -> None:
    queue_env = {
        "PATH": "/usr/bin:/bin",
        "LD_LIBRARY_PATH": "/queue/lib",
        "PYTHONPATH": "/queue/python",
        "CUDA_VISIBLE_DEVICES": "0",
    }

    actual = vendor_environment(tmp_path, queue_env)

    assert actual["PATH"] == "/usr/lib/wsl/lib:/usr/bin:/bin"
    assert actual["LD_LIBRARY_PATH"] == "/usr/lib/wsl/lib:/queue/lib"
    assert actual["CUDA_VISIBLE_DEVICES"] == queue_env["CUDA_VISIBLE_DEVICES"]
    assert actual["TORCH_EXTENSIONS_DIR"] == str(tmp_path / "torch_extensions")
    assert actual["GSIR_REQUIRE_COMPILED_PBR"] == "1"
    assert "PYTHONPATH" not in actual
    assert queue_env["PATH"] == "/usr/bin:/bin"


def test_wheel_reuse_requires_unchanged_extension_sources(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", *args],
            cwd=tmp_path,
            text=True,
        ).strip()

    def commit(path: str, value: str) -> str:
        file = tmp_path / path
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text(value)
        git("add", "--", path)
        git("commit", "-qm", "Fixture edit")
        return git("rev-parse", "HEAD")

    git("init", "-q")
    baked = commit("gs-ir/src/kernel.cu", "built")
    python_only = commit("tennis_s1/fixture.py", "Python fixture adjustment")
    check_native_sources(tmp_path, baked, python_only)
    different_wheel = commit("gs-ir/src/kernel.cu", "extension changed")
    with pytest.raises(ValueError, match="Native extension sources differ"):
        check_native_sources(tmp_path, baked, different_wheel)


def test_checks_frozen_view_assignments_and_camera_hash(tmp_path: Path) -> None:
    scene, lights = tmp_path / "scene", tmp_path / "lighting"
    camera = scene / "cameras/calibration.json"
    camera_hash = _json(camera, {"tests_use_artifact_hash": True})
    light_hash = _json(lights / "lights/a000-e15-i100.json", {"lights": "pinned"})
    view = {"base_sample_id": "view-1", "light_id": "a000-e15-i100"}
    view_manifest = {"sha256": "view-manifest-content"}
    scene_sha = _json(
        scene / "scene-manifest.json",
        {
            "schema": "court_weather_sun_scene_v1",
            "nht_scene_units_per_metre": 0.07,
            "inputs": {"view_manifest": view_manifest},
            "files": {"cameras/calibration.json": camera_hash},
        },
    )
    lighting_sha = _json(
        lights / "lighting-manifest.json",
        {
            "schema": "court_weather_sun_lighting_v1",
            "view_manifest": view_manifest,
            "assignments": {"calibration": [view]},
            "files": {"lights/a000-e15-i100.json": light_hash},
        },
    )
    request = {
        "stage": "relight",
        "material": {"stage": "material"},
        "config": {
            "mode": "smoke",
            "scene": str(scene),
            "scene_sha256": scene_sha,
            "scene_units_per_metre": 0.07,
            "light_root": str(lights),
            "lighting_sha256": lighting_sha,
        },
        "split": "calibration",
        "lights": str(lights / "lights"),
        "views": [view],
    }

    check_request(request)
    with pytest.raises(ValueError, match="stage=material"):
        check_request({**request, "material": {}})
    with pytest.raises(ValueError, match="frozen assignments"):
        check_request({**request, "views": [dict(view, light_id="a180-e15-i100")]})
    with pytest.raises(ValueError, match="frozen assignments"):
        check_request({**request, "views": [view, view]})
    camera.write_text("different camera", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        check_request(request)


def test_shared_display_applies_reinhard_and_oetf_once(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    pair = {"base_sample_id": "camera", "light_id": "sun"}
    source = images / "camera--sun.npz"
    np.savez(
        source,
        linear=np.full((12, 16, 3), 1, dtype=np.float32),
        no_edit_sh_srgb=np.full((12, 16, 3), 0.5, dtype=np.float32),
        no_edit_pbr=np.full((12, 16, 3), 1, dtype=np.float32),
    )
    jpg = tmp_path / "jpeg"
    hashes = publish_images(images, [pair], {"exposure": 1}, jpg)
    assert hashes["render/camera--sun.npz"] == sha256(source)
    assert np.all(cv2.imread(str(jpg / "camera--sun.jpg")) == 188)  # sRGB(1 / (1 + 1))
    assert np.all(cv2.imread(str(jpg / "camera--sun--no-edit-pbr.jpg")) == 188)
    assert np.all(cv2.imread(str(jpg / "camera--sun--no-edit-sh.jpg")) == 128)
    with pytest.raises(ValueError, match="sample IDs"):
        publish_images(images, [{**pair, "base_sample_id": "other"}], {"exposure": 1}, tmp_path / "other")


def _intersection() -> NDArray[np.uint8]:
    rgb: NDArray[np.uint8] = np.zeros((128, 160, 3), dtype=np.uint8)
    rgb[40:96, 76:79] = 205
    rgb[61:64, 48:107] = 234
    return rgb


def test_measures_native_shift_and_reports_a_missing_intersection() -> None:
    ref = _intersection()
    shifted = np.roll(ref, (4, -3), axis=(0, 1))
    match = match_intersection(ref, shifted, [77, 62], 9, 8, 0.9)
    assert match["status"] == "matched"
    assert match["xy_native_px"] == [74, 66]
    assert match["shift_512_px"] == pytest.approx(512 * 5 / 160)
    assert match_intersection(ref, np.zeros_like(ref), [77, 62], 9, 8, 0.9)["status"] == "missing"


def test_qa_preserves_failed_view_and_light_support(tmp_path: Path) -> None:
    rgb = _intersection()
    test_image = tmp_path / "image.png"
    assert cv2.imwrite(str(test_image), rgb[..., ::-1])
    roi = [3, 3, 6, 7]
    h, w = rgb.shape[:2]
    shape = (h, w, 3)
    support = np.ones((h, w), dtype=bool)
    coverage = support.copy()
    coverage[6, 5] = False
    sky = np.full(shape, 0.2, dtype=np.float32)
    direct = np.full(shape, 0.1, dtype=np.float32)
    arrays = {
        "linear": sky + direct,
        "sky_only": sky,
        "direct": direct,
        "albedo": sky.copy(),
        "support": support,
        "shadow_coverage": coverage,
        "shadow_visibility": np.ones((h, w), dtype=np.float32),
    }
    file = tmp_path / "render.npz"
    np.savez(file, **arrays)
    reference = {"path": test_image.name, "sha256": sha256(test_image)}
    files = {
        **dict.fromkeys(("reference", "no_edit_sh", "no_edit_pbr", "sun"), reference),
        "arrays": {"path": file.name, "sha256": sha256(file)},
    }
    row: dict[str, Any] = {
        "base_sample_id": "camera-0",
        "light_id": "sun-angle",
        "files": files,
        "intersections": [{"id": "service-t", "xy_reference_native_px": [77, 62]}],
        "shadow_probes": [{"id": "post-shadow", "box": roi, "visibility_range": [0.9, 1]}],
        "old_shadow_pairs": [],
        "color_rois": [{"id": "court-finish", "box": [40, 38, 120, 103]}],
    }
    invalid = {
        **row,
        "base_sample_id": "camera-1",
        "files": {**files, "arrays": {"path": file.name, "sha256": "corrupted"}},
    }
    report = run_qa(
        {
            "mode": "fixture",
            "views": [row, invalid],
            "registration": {"template_radius": 9, "search_radius": 8, "min_correlation": 0.9},
        },
        tmp_path,
    )
    assert report["projection"]["no_edit_sh"]["pass"]
    assert report["projection"]["no_edit_pbr"]["p95_px"] == 0
    assert report["failed"][0]["base_sample_id"] == "camera-1"
    assert report["checked"][0]["shadow_probes"][0]["status"] == "missing"
    assert report["shadow_pass"] is False
    with pytest.raises(ValueError, match="does not close"):
        validate_arrays(dict(arrays, linear=sky), (h, w))
