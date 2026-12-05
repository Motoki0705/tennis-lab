"""CPU checks for frozen input pins, solar fixture geometry and QA publication."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lighting import encode_linear_jpeg
from prepare_run import fixture_request, pinned_path
from publish_qa import publish

from src.utils.data.image_record_store import file_sha256

COMMIT = "a" * 40


def test_pinned_path_rejects_changed_colmap_input(tmp_path: Path) -> None:
    source = tmp_path / "cameras.txt"
    source.write_text("1 PINHOLE 96 74 101 94 46.25 35.75\n")
    files = {source.name: file_sha256(source)}
    assert pinned_path(tmp_path, files, source.name) == source
    source.write_text("1 PINHOLE 96 74 101 94 48 37\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pinned_path(tmp_path, files, source.name)


def test_fixture_disk_straddles_opposite_analytic_post_shadows() -> None:
    request = fixture_request()
    for sign, light in zip((1, -1), request["fixtures"], strict=True):
        rays = np.asarray(light["disk_samples"]["directions_in_nht_scene"])
        weights = np.asarray(light["disk_samples"]["weights_sr"])
        endpoints = np.array([0, 0, 1]) - rays / rays[:, 2:3]
        assert rays.shape == (2, 3)
        np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(endpoints[:, :2], [[-sign, 0]] * 2, atol=0.01)
        assert weights.sum() == pytest.approx(6.72040709355e-5, rel=1e-9)
        assert (weights * light["sun_radiance"]).sum() == pytest.approx(3.0, rel=1e-5)


def write_qa_fixture(
    root: Path,
    *,
    second_width: int = 9,
) -> tuple[Path, Path, dict[str, Any], np.ndarray]:
    inputs = root / "inputs"
    inputs.mkdir()
    request = inputs / "request.json"
    rendered = root / "rendered"
    rendered.mkdir()
    spec: dict[str, Any] = {"schema": "r3dg_tennis_b00_v1", "render": []}
    result: dict[str, Any] = {
        "schema": "r3dg_linear_render_v1",
        "views": [],
        "qa": True,
        "checkpoint_sha256": "b" * 64,
        "frozen_sha256": "c" * 64,
        "fork_commit": COMMIT,
    }
    for i in (0, 1):
        uid, light_id = str(i) * 64, f"light-{i}"
        spec["render"].append(
            {
                "camera": {"base_sample_id": uid, "width": 9, "height": 7},
                "light_id": light_id,
                "light": {"display": {"exposure": 1.25}},
            }
        )
        image = np.broadcast_to(
            np.array([2.5, 0.25, 0.02], np.float32),
            (7, second_width if i else 9, 3),
        )
        path = rendered / f"{uid}.npz"
        planes = {
            name: image
            for name in (
                "linear_rgb",
                "sh_linear",
                "learned_pbr_linear",
                "sky_linear",
                "base_color_linear",
            )
        }
        np.savez(path, alpha=np.ones((7, 9, 1), np.float32), **planes)
        result["views"].append(
            {
                "base_sample_id": uid,
                "light_id": light_id,
                "file": path.name,
                "sha256": file_sha256(path),
                "sun_cache": "1" * 64,
            }
        )
    request.write_text(json.dumps(spec))
    result["request_sha256"] = file_sha256(request)
    (rendered / "renders.json").write_text(json.dumps(result))
    return request, rendered, result, image


def test_qa_publication_uses_shared_encoder_and_retains_ids(tmp_path: Path) -> None:
    request, source, result, image = write_qa_fixture(tmp_path)
    output = tmp_path / "published"
    receipt = publish(request, source, output, COMMIT)
    assert receipt["checkpoint_sha256"] == result["checkpoint_sha256"]
    assert [row["base_sample_id"] for row in receipt["views"]] == ["0" * 64, "1" * 64]
    record = receipt["views"][0]["qa_jpegs"]["linear_rgb"]
    path = output / record["file"]
    assert path.read_bytes() == encode_linear_jpeg(image, exposure=1.25)
    assert file_sha256(path) == record["sha256"]


def test_qa_rejects_changed_light_and_incomplete_second_view(tmp_path: Path) -> None:
    request, source, result, _ = write_qa_fixture(tmp_path, second_width=8)
    output = tmp_path / "published"
    result["views"][1]["light_id"] = "wrong-light"
    (source / "renders.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="ordered calibration"):
        publish(request, source, output, COMMIT)
    result["views"][1]["light_id"] = "light-1"
    (source / "renders.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="Invalid linear_rgb raster"):
        publish(request, source, output, COMMIT)
    assert not output.exists()
