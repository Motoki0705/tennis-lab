"""Independent photometric and geometry checks for the shared lighting."""

from __future__ import annotations

import io
import math
import subprocess
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from lighting import (
    court_to_nht_rotation,
    direct_radiance,
    encode_linear_jpeg,
    frozen_lights,
    latlong_radiance,
    linear_to_rgb8,
    sky_radiance,
    sun_disk_samples,
    write_latlong_exr,
)
from PIL import Image

from src.synthetic_data_generation.alignment.contracts import MetricSceneAdapter
from src.synthetic_data_generation.scene_contract import RigidTransform


@pytest.mark.parametrize("count", [8, 16, 32])
def test_disk_solid_angle_and_vector_irradiance(count: int) -> None:
    center = np.array([0.0, 0.6, 0.8])
    directions, weights = sun_disk_samples(center, count)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1, atol=1e-14)
    angles_deg = np.rad2deg(np.arccos(directions @ center))
    assert (angles_deg > 0).all()
    assert (angles_deg < 0.265).all()
    assert weights.sum() == pytest.approx(6.72040709355e-5, rel=1e-9)
    for kappa in (0.75, 1.0, 1.25):
        irradiance_vector = weights @ directions * direct_radiance(kappa)
        np.testing.assert_allclose(irradiance_vector, (3 * kappa) * center, atol=5e-12)


def test_sky_up_facing_irradiance_equals_one() -> None:
    samples, weights = np.polynomial.legendre.leggauss(8)
    z = (1 + samples) / 2
    upper = np.column_stack((np.sqrt(1 - z**2), np.zeros_like(z), z))
    assert math.pi * (weights @ (z * sky_radiance(upper))) == pytest.approx(1)
    np.testing.assert_array_equal(sky_radiance(-upper), 0)


def test_court_axes_use_both_rotations_and_discard_scale_and_translation() -> None:
    similarity = np.array(
        [[0, 0, 0.125, 1.5], [0, 0.125, 0, -0.5], [-0.125, 0, 0, 2], [0, 0, 0, 1]]
    )
    court_pose = np.array(
        [[0, -1, 0, 5], [1, 0, 0, -7], [0, 0, 1, 3], [0, 0, 0, 1]], dtype=float
    )
    rotation = court_to_nht_rotation(
        MetricSceneAdapter.from_nht_scene_from_metric_scene(similarity),
        RigidTransform.from_matrix(court_pose),
    )
    np.testing.assert_array_equal(rotation @ [1, 0, 0], [0, 1, 0])
    np.testing.assert_array_equal(rotation @ [0, 1, 0], [0, 0, 1])
    np.testing.assert_array_equal(rotation @ [0, 0, 1], [1, 0, 0])


@pytest.mark.parametrize(
    ("elevation", "shadow_length"),
    [(15, 3.732050807569), (45, 1.0), (75, 0.267949192431)],
)
def test_metre_post_shadow_length_and_reversal(
    elevation: int, shadow_length: float
) -> None:
    post = np.array([2, -3, 1])
    angle = math.radians(elevation)
    for az_sign in (1, -1):
        center = [az_sign * math.cos(angle), 0, math.sin(angle)]
        samples, weights = sun_disk_samples(center, 16)
        toward_sun = weights @ samples
        hit = post - toward_sun / toward_sun[2]
        np.testing.assert_allclose(
            hit, [2 - az_sign * shadow_length, -3, 0], rtol=0, atol=1e-12
        )


def test_latlong_exr_preserves_axis_and_linear_hdr_values(tmp_path: Path) -> None:
    angle = math.pi / 4
    # Azimuth +90, elevation 45 projects to (u, v) = (0.75, 0.25).
    direction = [0, math.cos(angle), math.sin(angle)]
    plane = latlong_radiance(direction, direct_radiance(1), width=1024)
    path = tmp_path / "map.exr"
    write_latlong_exr(path, plane)
    decoded = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-pix_fmt",
            "gbrpf32le",
            "-c:v",
            "rawvideo",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
    )
    for channel in np.frombuffer(decoded, dtype="<f4").reshape(3, *plane.shape):
        np.testing.assert_array_equal(channel, plane)
    row, col = np.unravel_index(plane.argmax(), plane.shape)
    assert abs(row - 128) <= 1
    assert abs(col - 768) <= 1
    assert plane.max() > 1000
    assert plane[-1].max() == 0
    assert float(plane[0, 0]) == pytest.approx(6 / (5 * math.pi), rel=1e-5)

    # Irradiance at normal incidence using the decoded texel solid angles.
    height, width = plane.shape
    theta = np.linspace(0, math.pi, height + 1)
    centers_theta = (theta[:-1] + theta[1:]) / 2
    phi = ((np.arange(width) + 0.5) / width - 0.5) * (2 * math.pi)
    z = np.cos(centers_theta)
    to_sun = (
        direction[1] * np.sin(centers_theta[:, None]) * np.sin(phi)
        + direction[2] * z[:, None]
    )
    background = plane[:, :1]  # Disk and seam are far from column 0.
    texel_areas = (np.cos(theta[:-1]) - np.cos(theta[1:])) * (2 * math.pi / width)
    irradiance = np.sum((plane - background) * to_sun * texel_areas[:, None])
    assert irradiance == pytest.approx(3, rel=0.03)


def test_display_uses_one_oetf_after_exposure_and_luminance_reinhard() -> None:
    gray = np.repeat([[0.0], [0.001], [0.18], [1.0], [3.0]], 3, axis=1)
    np.testing.assert_array_equal(
        linear_to_rgb8(gray), np.repeat([[0], [3], [109], [188], [225]], 3, axis=1)
    )
    np.testing.assert_array_equal(linear_to_rgb8([1, 1, 1], 2), [213, 213, 213])
    np.testing.assert_array_equal(linear_to_rgb8([0.25, 0.5, 2]), [112, 154, 255])
    with pytest.raises(ValueError, match="finite and nonnegative"):
        linear_to_rgb8([[0.1, -0.1, 1.0]])

    jpeg = encode_linear_jpeg(np.ones((8, 16, 3)))
    with Image.open(io.BytesIO(jpeg)) as decoded:
        assert (decoded.mode, decoded.size, decoded.format) == ("RGB", (16, 8), "JPEG")
        # The standard JPEG quality-95 luma DC coefficient is 2.
        assert decoded.quantization[0][0] == 2
        np.testing.assert_array_equal(np.asarray(decoded), 188)


def test_frozen_assignments_preserve_ids_and_order_and_check_directions() -> None:
    cells = [
        {
            "azimuth_deg": az,
            "elevation_deg": elev,
            "relative_direct_irradiance": power,
            "direction_to_sun_in_court": [
                math.cos(math.radians(elev)) * math.cos(math.radians(az)),
                math.cos(math.radians(elev)) * math.sin(math.radians(az)),
                math.sin(math.radians(elev)),
            ],
        }
        for az, elev, power in product(
            (0, 90, 180, 270), (15, 45, 75), (0.75, 1.0, 1.25)
        )
    ]
    pinned = [cells[-1], *cells[:-1]]
    train = []
    for i in range(1024):
        train.append({"base_sample_id": f"base-{i}", "edit": None})
        train.append({"base_sample_id": f"edit-{i}", "edit": {"sun": pinned[i % 36]}})
    holdouts = {
        name: [
            {"base_sample_id": f"{name}-{i}", "edit": {"sun": cells[i]}}
            for i in range(32)
        ]
        for name in ("calibration", "stress")
    }
    document = {"samples": {"train": train, **holdouts}}
    definitions, assignments = frozen_lights(document)
    assert len(definitions) == 36
    assert definitions["a270-e75-i125"] == cells[-1]
    assert assignments["train"][:2] == [
        {"base_sample_id": "edit-0", "light_id": "a270-e75-i125"},
        {"base_sample_id": "edit-1", "light_id": "a000-e15-i075"},
    ]
    assert assignments["calibration"][0]["base_sample_id"] == "calibration-0"
    cells[-1]["direction_to_sun_in_court"] = [1, 0, 0]
    with pytest.raises(ValueError, match="Frozen sun direction"):
        frozen_lights(document)
