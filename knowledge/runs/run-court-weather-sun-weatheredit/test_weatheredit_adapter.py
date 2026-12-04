from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from adapter import (
    HIT,
    SKY,
    UNKNOWN,
    camera_rays,
    checked_recipe,
    compose_jpeg,
    court_plane_depth,
    read_proxy_depth,
)
from composite import linear_to_srgb, srgb_to_linear
from frozen_views import IMAGE_SIZE, decode_jpeg
from PIL import Image
from smoke import _measure_attenuation, select_calibration

from src.utils.data.image_record_store import file_sha256


def test_plane_uses_full_k_and_returns_camera_z() -> None:
    k = np.array([[5, 0.4, 1.3], [-0.2, 4, 0.4], [0, 0, 1]])
    rays = camera_rays(4, 3, k)
    np.testing.assert_allclose(rays[1, 2], np.linalg.solve(k, [2, 1, 1]))
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 1.5
    similarity = np.diag([0.5, 0.5, 0.5, 1.0])
    depth = court_plane_depth(rays, pose, similarity, 0.1, 9.0)
    np.testing.assert_allclose(depth, 1.5)
    assert np.isinf(court_plane_depth(rays, pose, similarity, 0.1, 1.4)).all()
    pose[0, 3] = 10
    assert np.isinf(court_plane_depth(rays, pose, similarity, 0.1, 9.0)).all()


def test_composes_one_linear_layer_into_native_size_jpeg(tmp_path: Path) -> None:
    src = BytesIO()
    Image.new("RGB", IMAGE_SIZE, (117, 168, 241)).save(src, format="JPEG")
    background = decode_jpeg(src.getvalue(), IMAGE_SIZE)[0, 0] / 255
    path = tmp_path / "frame.jpg"
    layer = tmp_path / "weather.npz"
    t = np.full(IMAGE_SIZE[::-1], 0.75, dtype=np.float32)
    p = np.tile([0.13, 0.04, 0.03], (*IMAGE_SIZE[::-1], 1)).astype(np.float32)
    np.savez(layer, transmittance=t, premultiplied_linear_rgb=p)
    measured_t, rgb = compose_jpeg(src.getvalue(), layer, path)
    expected = linear_to_srgb(p[0, 0] + srgb_to_linear(background) * 0.75)
    np.testing.assert_allclose(rgb[0, 0], expected, atol=1e-6)
    np.testing.assert_array_equal(t, measured_t)
    np.testing.assert_allclose(
        decode_jpeg(path.read_bytes(), IMAGE_SIZE)[0, 0] / 255, expected, atol=2 / 255
    )
    np.savez(
        layer, transmittance=np.ones_like(t), premultiplied_linear_rgb=np.zeros_like(p)
    )
    with pytest.raises(ValueError, match="no visible contribution"):
        compose_jpeg(src.getvalue(), layer, path)


def test_candidates_keep_balanced_frozen_view_order() -> None:
    rows = [
        {"ordinal": index, "edit": {"weather": {"kind": effect, "strength": level}}}
        for index in range(8)
        for effect in ("rain", "fog")
        for level in ("weak", "medium")
    ]
    assert select_calibration(rows) == rows[:16]
    with pytest.raises(ValueError, match="four frozen views"):
        select_calibration(rows[:15])


def test_distance_bins_include_far_court_pixels_and_count_open_rays() -> None:
    report = _measure_attenuation(
        np.array([[0.5, 0.99, 0.97, 1.0, 0.8, 1.0]]),
        np.array([[2, 5, 10, 20, 2000, np.inf]]),
        np.ones((1, 6), dtype=bool),
    )
    assert report["court_without_proxy_pixels"] == 1
    assert [row["pixels"] for row in report["distance_bins"]] == [1, 1, 1, 2]
    assert [row["coverage_02"] for row in report["distance_bins"]] == [
        1.0,
        0.0,
        1.0,
        0.5,
    ]


def test_shared_proxy_misses_keep_open_cutoffs_and_reject_guessed_depth(
    tmp_path: Path,
) -> None:
    path = tmp_path / "proxy-manifest.json"
    depth_path = tmp_path / "z.npy"
    classes = tmp_path / "classes.npy"
    np.save(classes, np.array([[HIT, UNKNOWN, SKY]], dtype=np.uint8))
    row = {
        "path": depth_path.name,
        "classes": {"path": classes.name, "sha256": file_sha256(classes)},
    }
    bundle = {"near_z": 0.01, "far_z": 10.0, "views": {"key": row}}
    np.save(depth_path, np.array([[2, np.inf, np.inf]], dtype=np.float32))
    row["sha256"] = file_sha256(depth_path)
    _, depth = read_proxy_depth(path, bundle, "key", (3, 1))
    # Reference CPU occlusion at a finite surface, an open unknown ray and sky.
    np.testing.assert_array_equal(
        np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3]]) < depth,
        [[True, True, True], [False, True, True], [False, True, True]],
    )
    for invalid in (np.nan, -np.inf, 10.0):
        np.save(depth_path, np.array([[2, invalid, np.inf]], dtype=np.float32))
        row["sha256"] = file_sha256(depth_path)
        with pytest.raises(ValueError, match="hit and miss depths"):
            read_proxy_depth(path, bundle, "key", (3, 1))
    with pytest.raises(ValueError, match="no depth for frozen view"):
        read_proxy_depth(path, bundle, "absent", (3, 1))


@pytest.mark.parametrize(
    "key, invalid",
    [("count", True), ("scale_factor", 0), ("opacity_factor", float("nan"))],
)
def test_recipe_checks_count_and_finite_multipliers(key: str, invalid: object) -> None:
    recipe = {"count": 42, "scale_factor": 1.0, "opacity_factor": 1.0}
    assert checked_recipe(recipe) == recipe
    with pytest.raises(ValueError, match="positive count"):
        checked_recipe({**recipe, key: invalid})
