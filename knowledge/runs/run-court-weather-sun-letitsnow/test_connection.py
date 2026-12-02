"""Small contracts for the B00 camera, input selection and shared compositing."""

from io import BytesIO
from pathlib import Path
from typing import Any

import gpu_guard
import numpy as np
import pytest
from PIL import Image
from prepare_inputs import filter_colmap_images, ground_transform, letterbox_K
from proxy_z import rays_in_world
from shard_adapter import compose_jpeg, layer_view


def test_ground_undoes_nht_translation_and_preserves_one_scale() -> None:
    court_world = np.array(
        [
            [0.0, -1.0, 0.0, 5.0],
            [1.0, 0.0, 0.0, -8.0],
            [0.0, 0.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    adapter = np.array(
        [
            [0.0, 0.0, 0.2, -3.0],
            [0.0, 0.2, 0.0, 6.0],
            [-0.2, 0.0, 0.0, 10.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    alignment: dict[str, Any] = {
        "layout": {
            "courts": [
                {
                    "court_instance_id": "court-000",
                    "fit_status": "accepted",
                    "holdout_status": "accepted",
                    "scene_from_court": court_world.ravel().tolist(),
                }
            ]
        },
        "metric_scene_adapter": {
            "nht_scene_from_metric_scene": adapter.ravel().tolist(),
            "nht_scene_units_per_metre": 0.2,
        },
    }
    R, T, units = ground_transform(alignment)
    np.testing.assert_allclose(R @ [-2.6, 4.4, 9.0] + T, [0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(R @ [-1.8, 4.8, 9.6] + T, [0.4, 0.8, -0.6], atol=1e-12)
    assert units == 0.2


def test_letterbox_and_proxy_ray_preserve_off_center_pixel_samples() -> None:
    K = np.array([[5.0, 0, 2.25], [0, 7.0, 1.75], [0, 0, 1.0]])
    padded, rectangle = letterbox_K(K, (9, 5), (18, 18))
    assert rectangle == (0, 4, 18, 14)
    np.testing.assert_allclose(padded, [[10, 0, 5], [0, 14, 8], [0, 0, 1]])
    pose = np.array(
        [
            [0.0, 0.0, 1.0, 3.0],
            [0.0, 1.0, 0.0, -2.0],
            [-1.0, 0.0, 0.0, 0.5],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    ray = rays_in_world(padded, pose, 18, 18, 0.25)[15, 2]
    # Native ray after resize crop uses x/z=-.3, y/z=.5. Centers move
    # forward by .25 along this unnormalised ray in world coordinates.
    np.testing.assert_allclose(ray, [3.25, -1.875, 0.575, 1.0, 0.5, 0.3], atol=1e-6)


def test_train_filter_keeps_colmap_positions_and_rejects_changed_id() -> None:
    a = "2 1 0 0 0 -2 3 .4 4 capture_a.png"
    b = "6 1 0 0 0 9 .25 3 4 capture_b.png"
    source = f"# Cameras\n{a}\n\n{b}\n1.2 2.0 17\n"
    assert filter_colmap_images(source, {"capture_b.png": 6}).splitlines()[1:] == [
        b,
        "1.2 2.0 17",
    ]
    with pytest.raises(ValueError, match="image ID"):
        filter_colmap_images(source, {"capture_b.png": 2})


def test_native_background_is_byte_identical_without_weather() -> None:
    jpeg = BytesIO()
    Image.new("RGB", (9, 7), (100, 120, 150)).save(jpeg, "JPEG")
    rgb = np.zeros((7, 9, 3), np.float32)
    trans = np.ones((7, 9), np.float32)
    assert compose_jpeg(jpeg.getvalue(), (9, 7), rgb, trans) == jpeg.getvalue()
    output = compose_jpeg(jpeg.getvalue(), (9, 7), rgb, trans * 0.5)
    with Image.open(BytesIO(output)) as image:
        assert abs(image.getpixel((3, 1))[0] - 71) <= 2
    with pytest.raises(ValueError, match="dimensions"):
        compose_jpeg(jpeg.getvalue(), (9, 7), rgb[:2], trans[:2])


def test_layer_view_preserves_frozen_episode_tick_and_intrinsics() -> None:
    sample = {
        "base_sample_id": "a",
        "width": 63,
        "height": 47,
        "K": [30, 0, 17, 0, 29, 22, 0, 0, 1],
        "camera_to_nht_scene": np.eye(4).ravel().tolist(),
        "weather": {
            "clip_id": "calibration-rain-weak",
            "kind": "rain",
            "strength": "weak",
            "time_tick": 37,
        },
    }
    settings = {"near": 0.01, "far": 10.0, "opacity_strength": {"rain": {"weak": 0.25}}}
    view = layer_view(sample, settings)
    assert (view["tick"], view["episode"], view["opacity_strength"]) == (
        37,
        "calibration-rain-weak",
        0.25,
    )
    assert view["K"][2:6] == [17, 0, 29, 22]


def test_nvidia_smi_works_in_queue_without_wsl_on_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wsl_lib = tmp_path / "wsl"
    wsl_lib.mkdir()
    executable = wsl_lib / "nvidia-smi"
    executable.write_text("#!/bin/sh\nprintf '3072, 16384\\n'\n")
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path / "system-bin"))
    monkeypatch.setattr(gpu_guard, "WSL_GPU_BIN", wsl_lib)
    assert gpu_guard.smi_memory() == (3 * 2**30, 16 * 2**30)
