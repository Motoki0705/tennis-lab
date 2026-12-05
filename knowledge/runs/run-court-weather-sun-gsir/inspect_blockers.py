"""Estimate which shadow-casting splat centres the fixed B00 cameras can see."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import torch
from make_request import write_json
from numpy.typing import NDArray
from run_gsir import check_file, read_json, sha256
from scipy.spatial.transform import Rotation

Array: TypeAlias = NDArray[np.float64]
Ids: TypeAlias = NDArray[np.int64]
LIGHT = "a000-e45-i125"
EPS = 1.0 / 255


@dataclass(frozen=True)
class Screen:
    xy: Array
    z: Array
    sigma_inverse: Array
    radius: Array
    opacity: Array
    ids: Ids

    def within_pixels(self, pixels: Array) -> Screen:
        intersects = (
            (self.xy + self.radius >= pixels.min(0))
            & (self.xy - self.radius <= pixels.max(0))
        ).all(axis=1)
        return Screen(*(values[intersects] for values in (
            self.xy, self.z, self.sigma_inverse, self.radius, self.opacity, self.ids,
        )))

    def forward_hits(self, pixel: Array, stop_z: float) -> tuple[Ids, Array]:
        delta = self.xy - pixel
        local = (self.z < stop_z) & (np.abs(delta) <= self.radius).all(axis=1)
        local_ids = np.flatnonzero(local)
        delta = delta[local]
        d_squared = np.einsum("ni,nij,nj->n", delta, self.sigma_inverse[local], delta)
        alpha = np.minimum(0.99, self.opacity[local] * np.exp(-0.5 * d_squared))
        accepted = alpha >= EPS
        return local_ids[accepted], alpha[accepted]

    def first_half(self, pixel: Array, stop_z: float) -> int | None:
        indices, alpha = self.forward_hits(pixel, stop_z)
        order = np.argsort(self.z[indices], kind="stable")
        crossing = np.searchsorted(1.0 - np.cumprod(1.0 - alpha[order]), 0.5)
        return int(self.ids[indices[order[crossing]]]) if crossing < len(indices) else None


def screen(
    xy: Array, z: Array, axes: Array, opacity: Array, ids: Ids,
) -> Screen:
    covariance = axes @ axes.transpose(0, 2, 1) + 0.3 * np.eye(2)
    radius = np.sqrt(2 * np.log(255) * np.diagonal(covariance, axis1=1, axis2=2))
    return Screen(xy, z, np.linalg.inv(covariance), radius, opacity, ids)


def court_points(xyz: Array, transform: Array) -> Array:
    return xyz @ transform[:3, :3].T + transform[:3, 3]


def sun_screen(
    xyz: Array, axes: Array, opacity: Array, plan: dict[str, Any], light: dict[str, Any],
    shadow: dict[str, Any], *, weather_box: bool,
) -> tuple[Screen, Array, Array, Array]:
    transform = np.asarray(plan["nht_from_reference_court"])
    north = -np.asarray(light["direction_to_sun_in_nht_scene"])
    reference = np.eye(3)[np.argmin(np.abs(north))]
    right = np.cross(reference, north)
    right /= np.linalg.norm(right)
    rotation = np.stack((right, np.cross(north, right), north))
    footprint = np.asarray(plan["receivers_nht"]) @ rotation.T
    pad = shadow["padding_scene_units"]
    low = footprint[:, :2].min(0) - pad
    pitch = (footprint[:, :2].max(0) + pad - low) / shadow["resolution"]
    candidates = np.arange(len(xyz))
    if weather_box:
        metric = court_points(xyz, np.linalg.inv(transform))
        box = plan["weather_box"]
        candidates = np.flatnonzero(
            ((metric >= box["minimum_m"]) & (metric <= box["maximum_m"])).all(axis=1)
        )
    caster_xyz = xyz[candidates] @ rotation.T
    view = screen(
        (caster_xyz[:, :2] - low) / pitch - 0.5,
        caster_xyz[:, 2],
        (rotation[:2] @ axes[candidates]) / pitch[:, None],
        opacity[candidates],
        candidates,
    )
    return view, rotation, low, pitch


def solar_hits(
    xyz: Array, axes: Array, opacity: Array, plan: dict[str, Any], light: dict[str, Any],
    shadow: dict[str, Any],
) -> tuple[Ids, int]:
    transform = np.asarray(plan["nht_from_reference_court"])
    scale = float(np.linalg.norm(transform[:3, 0]))
    view, rotation, low, pitch = sun_screen(xyz, axes, opacity, plan, light, shadow, weather_box=True)
    # Deterministic ground samples inside the same area as the GPU probe.
    x, y = np.asarray(plan["playable_half_extent_m"]) - 1.0
    net_band = plan["ground_alignment_q95_m"]  # The a000 sun runs along the net.
    u, v = np.meshgrid(np.linspace(-x, x, 14), np.linspace(-y, y, 24))
    selected = np.abs(v) > net_band
    probes = np.stack((u[selected], v[selected], np.zeros(selected.sum())), axis=1)
    projected = court_points(probes, transform) @ rotation.T
    pixels = np.floor((projected[:, :2] - low) / pitch)
    view = view.within_pixels(pixels)
    bias = shadow["bias_metres"] * scale
    crossed = [view.first_half(p, z - bias) for p, z in zip(pixels, projected[:, 2], strict=True)]
    return np.asarray([i for i in crossed if i is not None], dtype=np.int64), len(probes)


def camera_coverage(
    xyz: Array, axes: Array, opacity: Array, blockers: Ids, camera: dict[str, Any],
) -> dict[str, Any]:
    rot = np.asarray(camera["R_w2c"])
    location = xyz @ rot.T + np.asarray(camera["t_w2c"])
    behind = location[:, 2] <= 0.01
    z, coordinates = location[~behind, 2], location[~behind, :2]
    fx, fy = np.diag(np.asarray(camera["K"]))[:2]
    focal = np.array([fx, fy])
    center = np.asarray(camera["K"])[:2, 2]
    raster = np.array([camera["width"], camera["height"]])
    tests = location[blockers]
    positive = tests[:, 2] > 0.01
    tests = tests[positive]
    pixels = tests[:, :2] / tests[:, 2:3] * focal + center
    on_screen = ((pixels >= -0.5) & (pixels < raster - 0.5)).all(axis=1)
    if not on_screen.any():
        return {"centres_in_frustum": 0, "distinct_centres": len(blockers), "centres_with_half_transmittance": 0}

    normalized = coordinates / z[:, None]
    extent = 1.3 * raster / (2 * focal)
    jac = np.empty((len(z), 2, 3))
    jac[:, :, :2] = np.diag(focal)
    jac[:, :, 2] = -focal * np.clip(normalized, -extent, extent)
    jac /= z[:, None, None]
    view = screen(
        normalized * focal + center, z, jac @ (rot @ axes[~behind]),
        opacity[~behind], np.flatnonzero(~behind),
    )
    sample_pixels = np.floor(pixels[on_screen] + 0.5)
    view = view.within_pixels(sample_pixels)
    before = []
    for pixel, depth in zip(sample_pixels, tests[on_screen, 2], strict=True):
        _, alpha = view.forward_hits(pixel, depth)
        before.append(float(np.prod(1.0 - alpha)))
    return {
        "centres_in_frustum": len(before),
        "distinct_centres": len(blockers),
        "centres_with_half_transmittance": sum(value >= 0.5 for value in before),
        "transmittance_p10_p50_p90": np.quantile(before, [0.1, 0.5, 0.9]).tolist(),
    }


def frozen_model(reference: dict[str, Any], steps: int) -> tuple[Array, Array, Array]:
    path = Path(reference["path"])
    check_file(path, reference["sha256"])
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["iteration"] != steps:
        raise ValueError(f"Expected the frozen {steps:,}-update geometry")
    fields = saved["gaussians"]
    xyz = fields[1].detach().numpy()
    sigma = fields[4].detach().exp().numpy()
    angle = fields[5].detach().numpy()
    opacity = fields[6].detach().sigmoid().numpy().ravel()
    axes = Rotation.from_quat(angle, scalar_first=True).as_matrix() * sigma[:, None, :]
    return xyz, axes, opacity


def native_ao_cells(xyz: Array) -> int:
    ground_support = xyz[(np.abs(xyz) <= 3.0).all(axis=1)]
    floor = np.floor((ground_support + 3.0) * 10.5).astype(np.int64)
    neighbours = np.array(list(product((0, 1), repeat=3)))
    lattice = np.clip(floor[:, None] + neighbours, 0, 63)
    return len(np.unique(lattice @ [64**2, 64, 1]))


def post_profiles(
    xyz: Array, axes: Array, opacity: Array, plan: dict[str, Any], light: dict[str, Any],
    shadow: dict[str, Any], *, weather_box: bool,
) -> list[dict[str, Any]]:
    view, rotation, low, pitch = sun_screen(xyz, axes, opacity, plan, light, shadow, weather_box=weather_box)
    transform = np.asarray(plan["nht_from_reference_court"])
    sun = np.asarray(light["direction_to_sun_in_court"])
    horizontal = float(np.linalg.norm(sun[:2]))
    direction = -sun[:2] / horizontal
    bias = shadow["bias_metres"] * float(np.linalg.norm(transform[:3, 0]))
    result = []
    for x, height in plan["net"]["profile"][3:]:
        length = float(height * horizontal / sun[2])
        distances = np.linspace(-0.6, length + 0.6, 161)
        xy = np.array([x, 0.0]) + distances[:, None] * direction
        probes = court_points(np.column_stack((xy, np.zeros(len(xy)))), transform) @ rotation.T
        pixels = np.floor((probes[:, :2] - low) / pitch)
        local = view.within_pixels(pixels)
        result.append({
            "x_m": x, "expected_length_m": length, "shadow_unit_xy": direction.tolist(),
            "offset_range_m": [float(distances[0]), float(distances[-1])],
            "blocked": [local.first_half(p, z - bias) is not None
                        for p, z in zip(pixels, probes[:, 2], strict=True)],
        })
    return result


def supplement(campaign: Path) -> dict[str, Any]:
    root = campaign / "gsir/benchmark-box-v1"
    early = root / "shadow-box-2000"
    late = root / "shadow-box-7000"
    old = read_json(early / "request.json", "tennis_s1_request_v1")
    new = read_json(late / "request.json", "tennis_s1_request_v1")
    for directory, request in ((early, old), (late, new)):
        receipt = read_json(directory / "receipt.json", "tennis_s1_stage_receipt_v1")
        check_file(directory / "request.json", receipt["request_sha256"])
        check_file(Path(request["shadow"]["receiver_plan"]["path"]), request["shadow"]["receiver_plan"]["sha256"])
    late_receipt = read_json(root / "shadow-post-7000/receipt.json", "tennis_s1_stage_receipt_v1")
    late_post_request = root / "shadow-post-7000/request.json"
    check_file(late_post_request, late_receipt["request_sha256"])
    plan_ref = read_json(late_post_request, "tennis_s1_request_v1")["shadow"]["receiver_plan"]
    plan_path = Path(plan_ref["path"])
    check_file(plan_path, plan_ref["sha256"])
    plan = read_json(plan_path, "tennis_s1_shadow_receivers_v1")
    xyz, axes, opacity = frozen_model(old["geometry"], 2000)
    profiles = {}
    lighting_path = campaign / "lighting/lighting-manifest.json"
    check_file(lighting_path, old["config"]["lighting_sha256"])
    lighting = read_json(lighting_path, "court_weather_sun_lighting_v1")
    for row in old["views"]:
        light_id = row["light_id"]
        if light_id.split("-")[0] not in ("a090", "a270"):
            continue
        light_key = f"lights/{light_id}.json"
        check_file(campaign / "lighting" / light_key, lighting["files"][light_key])
        light = read_json(campaign / "lighting" / light_key, "court_weather_sun_light_v1")
        profiles[light_id] = {
            "unbounded": post_profiles(xyz, axes, opacity, plan, light, old["shadow"], weather_box=False),
            "weather_box": post_profiles(xyz, axes, opacity, plan, light, old["shadow"], weather_box=True),
        }
    early_cells = native_ao_cells(xyz)
    if early_cells != 38816:
        raise ValueError(f"CPU grid disagrees with the measured GPU count: {early_cells}")
    geometry_path = Path(new["geometry"]["path"])
    check_file(geometry_path, new["geometry"]["sha256"])
    high_density_xyz = torch.load(geometry_path, map_location="cpu", weights_only=True)["gaussians"][1].detach().numpy()
    return {
        "schema": "tennis_s1_early_post_and_ao_grid_evidence_v1",
        "post_method": "CPU estimate at the solar disc centre, without CUDA tile clipping",
        "post_geometry_sha256": old["geometry"]["sha256"],
        "ao_geometry_sha256": new["geometry"]["sha256"],
        "receiver_plan_sha256": plan_ref["sha256"],
        "ao_cells_cpu_2000": early_cells,
        "ao_cells_cpu_7000": native_ao_cells(high_density_xyz),
        "post_profiles": profiles,
    }


def run(campaign: Path, shadow_directory: Path | None = None) -> dict[str, Any]:
    directory = shadow_directory or campaign / "gsir/benchmark-box-v1/shadow-box-7000"
    receipt = read_json(directory / "receipt.json", "tennis_s1_stage_receipt_v1")
    request_path = directory / "request.json"
    check_file(request_path, receipt["request_sha256"])
    request = read_json(request_path, "tennis_s1_request_v1")
    probe_path = Path(request["output"])
    check_file(probe_path, receipt["output_files"][probe_path.name])
    probe = read_json(probe_path, "tennis_s1_shadow_box_probe_v1")
    geometry, receiver = request["geometry"], request["shadow"]["receiver_plan"]
    receiver_path = Path(receiver["path"])
    check_file(receiver_path, receiver["sha256"])
    plan = read_json(receiver_path, "tennis_s1_shadow_receivers_v1")
    xyz, axes, opacity = frozen_model(geometry, probe["geometry_step"])

    light_file = f"lights/{LIGHT}.json"
    lighting_path = campaign / "lighting/lighting-manifest.json"
    check_file(lighting_path, request["config"]["lighting_sha256"])
    lighting = read_json(lighting_path, "court_weather_sun_lighting_v1")
    light_path = campaign / "lighting" / light_file
    check_file(light_path, lighting["files"][light_file])
    light = read_json(light_path, "court_weather_sun_light_v1")
    hit_ids, probes = solar_hits(xyz, axes, opacity, plan, light, request["shadow"])
    distinct = np.unique(hit_ids)

    cam_file = "cameras/calibration.json"
    scene_path = campaign / "scene/scene-manifest.json"
    check_file(scene_path, request["config"]["scene_sha256"])
    scene = read_json(scene_path, "court_weather_sun_scene_v1")
    cameras = campaign / "scene" / cam_file
    check_file(cameras, scene["files"][cam_file])
    wanted = {row["base_sample_id"]: row["light_id"] for row in request["views"]}
    by_camera = {}
    for camera in read_json(cameras, "court_weather_sun_cameras_v1")["cameras"]:
        key = camera["base_sample_id"]
        if key in wanted:
            by_camera[key] = {
                "assigned_light": wanted[key],
                **camera_coverage(xyz, axes, opacity, distinct, camera),
            }
    if len(by_camera) != len(wanted):
        raise ValueError("A requested calibration camera is missing")
    return {
        "schema": "tennis_s1_blocker_camera_evidence_v1",
        "method": "CPU Gaussian alpha approximation at nearest centre pixel, without CUDA tile clipping",
        "geometry_step": probe["geometry_step"],
        "geometry_sha256": geometry["sha256"],
        "shadow_probe_sha256": receipt["output_files"][probe_path.name],
        "receiver_sha256": receiver["sha256"],
        "light_sha256": sha256(light_path),
        "light_id": LIGHT,
        "court_probe_count": probes,
        "court_probes_crossing_half_opacity": len(hit_ids),
        "distinct_blocker_centres": len(distinct),
        "ao_cells_native": native_ao_cells(xyz),
        "positions_m_p10_p50_p90": np.quantile(
            court_points(xyz[hit_ids], np.linalg.inv(np.asarray(plan["nht_from_reference_court"]))),
            [0.1, 0.5, 0.9], axis=0,
        ).tolist(),
        "centre_projection_by_calibration_camera": by_camera,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--supplement", action="store_true")
    parser.add_argument("--shadow-directory", type=Path, help="Read a completed shadow probe by its receipt")
    args = parser.parse_args()
    if args.supplement and args.shadow_directory is not None:
        parser.error("--supplement already selects its own probe directories")
    result = supplement(args.campaign) if args.supplement else run(args.campaign, args.shadow_directory)
    write_json(args.output, result)
