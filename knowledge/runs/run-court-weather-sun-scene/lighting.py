"""Define B00's shared scene-linear sun, sky, and display transform."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from prepare_scene import (
    SUN_REFERENCE_COURT,
    VIEW_COUNTS,
    Float64,
    Json,
    load_alignment,
    load_views,
    new_output,
    output_hashes,
)

from src.synthetic_data_generation.alignment.contracts import MetricSceneAdapter
from src.synthetic_data_generation.scene_contract import RigidTransform
from src.utils.data.image_record_store import encode_rgb_jpeg, file_sha256
from src.utils.io import save_json_atomic

SUN_DIAMETER_DEG = 0.53
SUN_RADIUS = math.radians(SUN_DIAMETER_DEG / 2)
SUN_SOLID_ANGLE = 2 * math.pi * (1 - math.cos(SUN_RADIUS))
SKY_SCALE = 3 / (5 * math.pi)
SAMPLE_COUNTS = (8, 16, 32)
LUMA = (0.2126, 0.7152, 0.0722)
AZIMUTHS = (0, 90, 180, 270)
ELEVATIONS = (15, 45, 75)
IRRADIANCES = (0.75, 1.0, 1.25)


def court_to_nht_rotation(
    adapter: MetricSceneAdapter, metric_from_court: RigidTransform
) -> Float64:
    nht_from_metric = adapter.nht_matrix()
    return (
        nht_from_metric[:3, :3] / adapter.nht_scene_units_per_metre
    ) @ metric_from_court.matrix()[:3, :3]


def sun_disk_samples(direction: ArrayLike, count: int) -> tuple[Float64, Float64]:
    """Two opposed samples in each equal-solid-angle annulus."""
    if count not in SAMPLE_COUNTS:
        raise ValueError(f"Expected a disk sample count in {SAMPLE_COUNTS}.")
    center = np.asarray(direction, dtype=np.float64)
    if center.shape != (3,) or not np.isclose(
        np.linalg.norm(center), 1, atol=1e-12, rtol=0
    ):
        raise ValueError("Expected a unit direction toward the Sun.")
    axis = np.eye(3)[np.argmin(np.abs(center))]
    tangent = np.cross(center, axis)
    tangent /= np.linalg.norm(tangent)
    bitangent = np.cross(center, tangent)

    rings: Float64 = np.arange(count // 2, dtype=np.float64)
    cos_theta = 1 - (rings + 0.5) / len(rings) * (SUN_SOLID_ANGLE / (2 * math.pi))
    azimuth = (math.pi * (3 - math.sqrt(5))) * rings
    offsets = (
        np.cos(azimuth[:, None]) * tangent + np.sin(azimuth[:, None]) * bitangent
    ) * np.sqrt(1 - cos_theta[:, None] ** 2)
    axial = cos_theta[:, None] * center
    samples = np.stack((axial + offsets, axial - offsets), axis=1).reshape(count, 3)
    return samples, np.full(count, SUN_SOLID_ANGLE / count)


def sky_radiance(directions_in_court: ArrayLike) -> Float64:
    """Scalar radiance of the neutral D65 sky in the court frame."""
    z = np.asarray(directions_in_court, dtype=np.float64)[..., 2]
    return np.where(z >= 0, SKY_SCALE * (1 + z), 0)


def direct_radiance(relative_irradiance: float) -> float:
    """Uniform radiance whose disk gives 3 kappa irradiance at normal incidence."""
    return (3 * relative_irradiance) / (math.pi * math.sin(SUN_RADIUS) ** 2)


def _validate_exposure(exposure: float) -> None:
    if not math.isfinite(exposure) or exposure <= 0:
        raise ValueError("Exposure must be finite and positive.")


def linear_to_rgb8(rgb: ArrayLike, exposure: float = 1.0) -> NDArray[np.uint8]:
    """Apply exposure, luminance Reinhard, and one sRGB OETF."""
    _validate_exposure(exposure)
    linear = np.asarray(rgb, dtype=np.float64)
    if linear.ndim == 0 or linear.shape[-1] != 3:
        raise ValueError("Expected scene-linear (..., 3) RGB.")
    if not np.isfinite(linear).all() or (linear < 0).any():
        raise ValueError("Scene-linear radiance must be finite and nonnegative.")
    with np.errstate(over="raise"):
        exposed = linear * exposure
        toned = exposed / (1 + (exposed @ np.asarray(LUMA))[..., None])
    encoded = np.where(
        toned <= 0.0031308,
        12.92 * toned,
        1.055 * toned ** (1 / 2.4) - 0.055,
    )
    return np.rint(np.clip(encoded, 0, 1) * 255).astype(np.uint8)


def encode_linear_jpeg(rgb: ArrayLike, exposure: float = 1.0) -> bytes:
    jpeg: bytes = encode_rgb_jpeg(linear_to_rgb8(rgb, exposure), quality=95)
    return jpeg


def latlong_radiance(
    direction_in_court: ArrayLike, radiance: float, width: int
) -> NDArray[np.float32]:
    """Generate one radiance channel of the D65 HDR map, with solid-angle texels."""
    if width < 4 or width % 2:
        raise ValueError("Lat-long width must be even and at least 4.")
    height = width // 2
    dx, dy, dz = np.asarray(direction_in_court, dtype=np.float64)
    theta = np.linspace(0, math.pi, height + 1)
    z_top, z_bottom = np.cos(theta[:-1]), np.cos(theta[1:])
    # Integrate the piecewise-linear sky over each row's exact solid angle.
    sky_lo, sky_hi = np.maximum(z_bottom, 0), np.maximum(z_top, 0)
    sky = SKY_SCALE * (sky_hi - sky_lo) * (1 + (sky_lo + sky_hi) / 2)
    sky /= z_top - z_bottom
    image = np.broadcast_to(sky[:, None], (height, width)).astype("<f4")

    # Integrate the disk on a finer grid only in rows it intersects.
    subpixel = (np.arange(8, dtype=np.float64) + 0.5) / 8
    phi = 2 * math.pi * ((np.arange(width)[:, None] + subpixel) / width - 0.5)
    planar_dot = dx * np.cos(phi) + dy * np.sin(phi)
    sun_theta = math.acos(dz)
    hit_rows = np.flatnonzero(
        (theta[:-1] < sun_theta + SUN_RADIUS) & (theta[1:] > sun_theta - SUN_RADIUS)
    )
    disk_found = False
    for row in hit_rows:
        z = (z_bottom[row] + subpixel * (z_top[row] - z_bottom[row]))[:, None, None]
        dot = np.sqrt(1 - z * z) * planar_dot + dz * z
        coverage = (dot >= math.cos(SUN_RADIUS)).mean(axis=(0, 2))
        image[row] += (radiance * coverage).astype(np.float32)
        disk_found |= bool(coverage.any())
    if not disk_found:
        raise ValueError(
            "Lat-long resolution misses the solar disk. Increase the width."
        )
    return image


def write_latlong_exr(path: Path, plane: NDArray[np.float32]) -> None:
    """Encode float32 RGB OpenEXR using the repository's FFmpeg executable."""
    height, width = plane.shape
    little_endian = np.ascontiguousarray(plane, dtype="<f4")
    # The achromatic D65 map has identical R, G and B planes.
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pixel_format",
            "gbrpf32le",
            "-video_size",
            f"{width}x{height}",
            "-i",
            "pipe:0",
            "-frames:v",
            "1",
            "-c:v",
            "exr",
            "-format",
            "float",
            "-gamma",
            "1",
            "-compression",
            "zip16",
            "-threads",
            "1",
            str(path),
        ],
        input=little_endian.tobytes() * 3,
        check=True,
    )


def _light_id(sun: Json) -> str:
    az, elev, power = (
        sun["azimuth_deg"],
        sun["elevation_deg"],
        sun["relative_direct_irradiance"],
    )
    if az not in AZIMUTHS or elev not in ELEVATIONS or power not in IRRADIANCES:
        raise ValueError("Sun setting is outside the frozen 36-cell grid.")
    expected = [
        math.cos(math.radians(elev)) * math.cos(math.radians(az)),
        math.cos(math.radians(elev)) * math.sin(math.radians(az)),
        math.sin(math.radians(elev)),
    ]
    # Check the frozen direction without replacing it or regenerating the assignments.
    direction = np.asarray(sun["direction_to_sun_in_court"])
    if direction.shape != (3,) or not np.allclose(
        direction, expected, rtol=0, atol=1e-12
    ):
        raise ValueError(
            "Frozen sun direction disagrees with its azimuth and elevation."
        )
    return f"a{az:03d}-e{elev:02d}-i{round(power * 100):03d}"


def _definition(sun: Json, rotation: Float64, count: int, exposure: float) -> Json:
    center = np.asarray(sun["direction_to_sun_in_court"], dtype=np.float64)
    directions, weights = sun_disk_samples(center, count)
    power = sun["relative_direct_irradiance"]
    return {
        "schema": "court_weather_sun_light_v1",
        "reference_court": SUN_REFERENCE_COURT,
        **sun,
        "direction_to_sun_in_nht_scene": (rotation @ center).tolist(),
        "sun_disk_diameter_deg": SUN_DIAMETER_DEG,
        "sun_disk_solid_angle_sr": SUN_SOLID_ANGLE,
        "direct_irradiance_at_normal_incidence": 3 * power,
        "sun_radiance": direct_radiance(power),
        "disk_samples": {
            "directions_in_court": directions.tolist(),
            "directions_in_nht_scene": (directions @ rotation.T).tolist(),
            "weights_sr": weights.tolist(),
        },
        "sky": {
            "axis_in_nht_scene": rotation[:, 2].tolist(),
            "radiance_upper_hemisphere": "scale * (1 + omega_z_in_court)",
            "scale": SKY_SCALE,
            "radiance_lower_hemisphere": 0,
            "up_facing_irradiance": 1,
        },
        "linear_color": {
            "primaries": "sRGB",
            "white": "D65",
            "sun_and_sky_rgb": [1, 1, 1],
        },
        "display": {
            "exposure": exposure,
            "white_balance": "D65",
            "tone_mapping": "luminance Reinhard",
            "luminance_weights": LUMA,
            "encoding": "sRGB OETF, rounded uint8, RGB JPEG quality 95",
        },
    }


def frozen_lights(document: Json) -> tuple[dict[str, Json], dict[str, list[Json]]]:
    definitions: dict[str, Json] = {}
    assignments: dict[str, list[Json]] = {}
    seen: set[str] = set()
    for split, count in VIEW_COUNTS.items():
        rows = document["samples"][split]
        if len(rows) != count:
            raise ValueError(f"Unexpected frozen size in {split}.")
        split_assignments = []
        for row in rows:
            sample = row["base_sample_id"]
            if sample in seen:
                raise ValueError(f"Duplicate frozen ID: {sample}")
            seen.add(sample)
            if row["edit"] is not None:
                sun = row["edit"]["sun"]
                key = _light_id(sun)
                if definitions.setdefault(key, sun) != sun:
                    raise ValueError(f"Inconsistent parameters for solar cell {key}.")
                split_assignments.append({"base_sample_id": sample, "light_id": key})
        expected_edited = count // 2 if split == "train" else count
        if len(split_assignments) != expected_edited:
            raise ValueError(f"Unexpected number of sun assignments in {split}.")
        assignments[split] = split_assignments
    train_cells = Counter(row["light_id"] for row in assignments["train"])
    if (
        set(train_cells) != set(definitions)
        or sorted(train_cells.values()) != [28] * 20 + [29] * 16
    ):
        raise ValueError(
            "The frozen training light assignments do not cover the 36-cell grid."
        )
    return definitions, assignments


def write_lighting(
    view_manifest: Path,
    view_sha: str,
    scene_root: Path,
    output: Path,
    *,
    sample_count: int = 16,
    exposure: float = 1.0,
    exr_cells: Sequence[str] = (),
    exr_width: int = 8192,
) -> None:
    view_manifest = view_manifest.resolve(strict=True)
    document = load_views(view_manifest, view_sha)
    scene = document["scene"]
    alignment = load_alignment(scene_root, scene)
    court = alignment.layout.court(SUN_REFERENCE_COURT)
    frozen_binding = document["target_court"]["binding"]
    if not np.array_equal(
        court.scene_from_court.values, frozen_binding["scene_from_court"]
    ):
        raise ValueError(
            "The frozen reference-court transform differs from the alignment."
        )
    rotation = court_to_nht_rotation(alignment.metric_adapter, court.scene_from_court)
    frozen, assignments = frozen_lights(document)
    _validate_exposure(exposure)
    if len(set(exr_cells)) != len(exr_cells) or set(exr_cells) - frozen.keys():
        raise ValueError(
            "EXR cell IDs must be distinct members of the frozen solar grid."
        )

    with new_output(output, scene_root, view_manifest.parent) as stage:
        for key, sun in sorted(frozen.items()):
            light = _definition(sun, rotation, sample_count, exposure)
            save_json_atomic(light, stage / f"lights/{key}.json")
            if key in exr_cells:
                exr_path = stage / f"exr/{key}.exr"
                exr_path.parent.mkdir(exist_ok=True)
                plane = latlong_radiance(
                    light["direction_to_sun_in_court"], light["sun_radiance"], exr_width
                )
                write_latlong_exr(exr_path, plane)
        save_json_atomic(
            {
                "schema": "court_weather_sun_lighting_v1",
                "view_manifest": {"path": str(view_manifest), "sha256": view_sha},
                "alignment": {"root": str(scene_root.resolve()), **scene["alignment"]},
                "reference_court": SUN_REFERENCE_COURT,
                "rotation_court_to_nht_scene": rotation.tolist(),
                "disk_sample_count": sample_count,
                "exposure": exposure,
                "latlong_exr": {
                    "frame": "court-000",
                    "pixel_type": "float32 RGB scene-linear",
                    "axis": "u=wrap(0.5+atan2(y,x)/(2*pi)); v=acos(z)/pi",
                    "width": exr_width,
                    "height": exr_width // 2,
                    "cells": list(exr_cells),
                },
                "assignments": assignments,
                "files": output_hashes(stage),
            },
            stage / "lighting-manifest.json",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view-manifest", type=Path, required=True)
    parser.add_argument("--view-manifest-sha256", required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sun-samples", type=int, choices=SAMPLE_COUNTS, default=16)
    parser.add_argument("--exposure", type=float, default=1.0)
    parser.add_argument(
        "--exr-cell", action="append", default=[], help="e.g. a000-e45-i100"
    )
    parser.add_argument("--exr-width", type=int, default=8192)
    args = parser.parse_args()
    write_lighting(
        args.view_manifest,
        args.view_manifest_sha256,
        args.scene_root,
        args.output,
        sample_count=args.sun_samples,
        exposure=args.exposure,
        exr_cells=args.exr_cell,
        exr_width=args.exr_width,
    )
    path = args.output.resolve() / "lighting-manifest.json"
    print(json.dumps({"path": str(path), "sha256": file_sha256(path)}, indent=2))


if __name__ == "__main__":
    main()
