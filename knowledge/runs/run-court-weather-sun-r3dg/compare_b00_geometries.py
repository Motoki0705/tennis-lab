"""Compare frozen B00 geometry using one opacity, visibility and RGB protocol."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from compare_sun_receivers import (
    EXPECTED_GEOMETRY,
    EXPECTED_REQUEST,
    overview_camera,
    splat,
    sun_rays,
)
from PIL import Image
from production_jobs import sha

GEOMETRY_SHA256 = {
    "S1": "3baff19821ae6501d2bcb414f4dd6ea836c23150ab1b2ac5a3f42ed25a318a6a",
    "S2": EXPECTED_GEOMETRY,
    "W2": "27ee8c2f5e0b5c4261b50bc3e04350cc5d9225eab86864472e8350a912bfa0fe",
}


@dataclass(frozen=True)
class GaussianTensors:
    xyz: torch.Tensor
    opacity_logits: torch.Tensor
    log_scales: torch.Tensor
    quaternion: torch.Tensor
    sh_dc: torch.Tensor
    sh_rest: torch.Tensor


def read_geometry(path, method, train_ids=None):
    if method == "W2":
        from plyfile import PlyData

        vertex = PlyData.read(path, mmap="c")["vertex"].data

        def columns(names):
            return torch.from_numpy(
                np.stack([vertex[key] for key in names], axis=1).astype(
                    np.float32, copy=False
                )
            )

        xyz = columns(("x", "y", "z"))
        opacity = columns(("opacity",))
        scales = columns(f"scale_{i}" for i in range(3))
        rotation = columns(f"rot_{i}" for i in range(4))
        dc = columns(f"f_dc_{i}" for i in range(3))[:, None]
        rest = (
            columns(f"f_rest_{i}" for i in range(45)).reshape(-1, 3, 15).transpose(1, 2)
        )
    else:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if state["stage"] != "geometry":
            raise ValueError(f"Expected an unrelit geometry checkpoint for {method}")
        g = state["gaussians"]
        if g[0] != 3:
            raise ValueError(f"Expected degree-3 spherical harmonics for {method}")
        if method == "S2":
            _, xyz, _, dc, rest, scales, rotation, opacity, *_ = g
        else:
            if (
                method != "S1"
                or state["iteration"] != 30_000
                or set(state["contract"]["capture_ids"]) != set(train_ids)
            ):
                raise ValueError(
                    "S1 must be the final geometry on the frozen capture split"
                )
            _, xyz, dc, rest, scales, rotation, opacity, *_ = g
    expected = ((3,), (1,), (3,), (4,), (1, 3), (15, 3))
    values = (xyz, opacity, scales, rotation, dc, rest)
    if any(
        x.dtype != torch.float32 or x.shape != (len(xyz), *tail)
        for x, tail in zip(values, expected, strict=True)
    ):
        raise ValueError(f"Unexpected Gaussian tensor layout for {method}")
    return GaussianTensors(*(x.detach() for x in values))


def airborne_mask(centres, half_extent):
    outside = (centres[:, :2].abs() - centres.new_tensor(half_extent)).clamp_min(0)
    return (
        (outside.norm(dim=1) <= 0.5) & (centres[:, 2] >= 0.5) & (centres[:, 2] <= 5.0)
    )


def geometry_statistics(xyz, opacity, plan):
    matrix = xyz.new_tensor(
        plan["nht_from_reference_court"], dtype=torch.float64
    ).inverse()
    centres = xyz.double() @ matrix[:3, :3].T + matrix[:3, 3]
    selected = airborne_mask(centres, plan["playable_half_extent_m"])
    box = plan["weather_box"]
    box_mask = (
        (centres >= centres.new_tensor(box["minimum_m"]))
        & (centres <= centres.new_tensor(box["maximum_m"]))
    ).all(dim=1)
    return selected, {
        "gaussians": len(xyz),
        "in_weather_box": int(box_mask.sum()),
        "in_airborne_region": int(selected.sum()),
        "airborne_opacity_sum": float(opacity[selected].double().sum()),
    }


def cuda_model(tensors):
    return SimpleNamespace(
        get_xyz=tensors.xyz.cuda(),
        get_opacity=tensors.opacity_logits.cuda().sigmoid(),
        get_scaling=tensors.log_scales.cuda().exp(),
        get_rotation=torch.nn.functional.normalize(tensors.quaternion.cuda(), dim=-1),
        get_shs=torch.cat(
            (tensors.sh_dc.cuda(), tensors.sh_rest.cuda()), dim=1
        ).contiguous(),
        active_sh_degree=3,
    )


def compare_transmission(model, mask, request, assignments, measure):
    from bvh import RayTracer
    from tennis_s2.court import court_matrix, interior_court_points
    from utils.general_utils import build_scaling_rotation, strip_symmetric

    plan = request["receiver_plan"]
    matrix = court_matrix(plan, model.get_xyz)
    xyz = model.get_xyz[mask]
    scales, rotations = model.get_scaling[mask], model.get_rotation[mask]
    opacity = model.get_opacity[mask, 0].contiguous()
    distance = request["units_per_metre"]
    up = matrix[:3, 2].to(xyz)
    # A common downward normal admits all solar rays for any representation.
    normals = (-up / up.norm()).expand_as(xyz).contiguous()
    if len(xyz):
        bvh = RayTracer(xyz, scales, rotations)
        cov = build_scaling_rotation(1 / scales, rotations)
        inverse = strip_symmetric(cov @ cov.transpose(1, 2))
    results = []
    for row in assignments:
        light = row["light"]
        sun = model.get_xyz.new_tensor(light["direction_to_sun_in_court"])
        points = interior_court_points(plan, matrix, sun)
        directions, weights, _ = sun_rays(model, light)
        visibility = []
        for origins in points.split(8192):
            measure.guard()
            if not len(xyz):
                visibility.append(origins.new_ones(len(origins)))
                continue
            rays = directions[None].expand(len(origins), -1, -1).contiguous()
            t = bvh.trace_visibility(
                origins[:, None].expand_as(rays),
                rays,
                xyz,
                inverse,
                opacity,
                normals,
                origin_offset=distance * request["ray_bias_m"],
                min_distance=distance * request["ray_near_m"],
            )["visibility"][:, :, 0]
            visibility.append(t @ weights)
        t = torch.cat(visibility)
        if not torch.isfinite(t).all() or not ((t >= 0) & (t <= 1.000002)).all():
            raise ValueError(f"Invalid transmittance on {row['light_id']}")
        results.append(
            {
                "light_id": row["light_id"],
                "roi_points": len(t),
                "mean": float(t.mean()),
                "p10_p50_p90": t.quantile(t.new_tensor([0.1, 0.5, 0.9])).tolist(),
                "below_0p5": int((t < 0.5).sum()),
            }
        )
    return results


def check_w2_train_views(path, train_captures):
    cameras = json.loads(path.read_text())
    source = {Path(info.image_path).stem: info for info in train_captures.values()}
    names = [Path(row["img_name"]).stem for row in cameras]
    if len(cameras) != len(source) or set(names) != source.keys():
        raise ValueError("W2 static cameras differ from the frozen training split")
    for row, name in zip(cameras, names, strict=True):
        info = source[name]
        if (
            not np.allclose(row["position"], -info.R @ info.T, atol=1e-6, rtol=0)
            or not np.allclose(row["rotation"], info.R, atol=1e-6, rtol=0)
            or (row["width"], row["height"]) != (info.width, info.height)
            or not np.allclose(
                [row["fx"], row["fy"]], [info.fx, info.fy], atol=1e-6, rtol=0
            )
        ):
            raise ValueError(f"W2 static capture intrinsics or pose differs for {name}")


def capture_psnr_db(color, target):
    if color.shape != target.shape:
        raise ValueError("Rendered RGB and capture dimensions differ")
    mse = (color.clamp(0, 1) - target).square().mean()
    score = float(-10 * mse.log10())
    if not np.isfinite(score):
        raise ValueError("The capture PSNR is not finite")
    return score


def compare_one(
    method, path, request, cameras, capture_rows, assignments, output, measure
):
    from tennis_s2.data import capture_camera
    from tennis_s2.run_state import publish_json

    model = cuda_model(read_geometry(path, method, request["train_ids"]))
    mask, result = geometry_statistics(
        model.get_xyz, model.get_opacity, request["receiver_plan"]
    )
    measure.guard()
    result["transmittance"] = compare_transmission(
        model, mask, request, assignments, measure
    )
    feature = model.get_xyz.new_zeros((len(model.get_xyz), 1))
    for view_id, camera in cameras:
        color, *_ = splat(model, camera, feature, measure, contribution=False)
        rgb = (color.clamp(0, 1).permute(1, 2, 0) * 255).round().byte().cpu().numpy()
        Image.fromarray(rgb).save(output / f"{method}-{view_id}.png")
    scores = []
    for capture_id, info in capture_rows:
        camera = capture_camera(info)
        color, *_ = splat(model, camera, feature, measure, contribution=False)
        psnr = capture_psnr_db(color, camera.original_image)
        scores.append({"capture_id": capture_id, "psnr_db": psnr})
    result.update(
        method=method,
        geometry_sha256=GEOMETRY_SHA256[method],
        mean_psnr_db=float(np.mean([row["psnr_db"] for row in scores])),
        holdout=scores,
    )
    publish_json(output / f"{method}.json", result)
    print(method, result["in_airborne_region"], result["mean_psnr_db"], flush=True)
    return result


@torch.no_grad()
def compare(args):
    from tennis_s2.data import read_captures, render_camera
    from tennis_s2.run_state import GpuLimits, Measurement, publish_json

    request = json.loads(args.request.read_text())
    smoke = json.loads(args.calibration.read_text())
    paths = {method: getattr(args, method.lower()) for method in GEOMETRY_SHA256}
    if (
        sha(args.request) != EXPECTED_REQUEST
        or {k: sha(p) for k, p in paths.items()} != GEOMETRY_SHA256
    ):
        raise ValueError(
            "B00 comparison geometry or request differs from its fixed pin"
        )
    frozen_cameras = {
        row["camera"]["base_sample_id"]: row["camera"] for row in request["render"]
    }
    subset = [row["camera"] for row in smoke["render"]]
    if (
        smoke["view_sha256"] != request["view_sha256"]
        or len(subset) != 4
        or len({c["base_sample_id"] for c in subset}) != 4
        or any(c != frozen_cameras[c["base_sample_id"]] for c in subset)
    ):
        raise ValueError("Expected the four frozen B00 smoke calibration cameras")
    assignments = [
        row
        for row in request["render"]
        if row["camera"]["base_sample_id"] in request["direct_sun_ids"]
    ]
    if len(assignments) != 8:
        raise ValueError("Expected the eight frozen direct-sun settings")
    scene = Path(request["scene_root"])
    captures, _ = read_captures(scene, request["train_ids"])
    if len(captures["validation"]) != 62:
        raise ValueError("Expected 62 held-out B00 captures")
    check_w2_train_views(args.w2_cameras, captures["train"])

    args.output.mkdir(parents=True, exist_ok=True)
    measure = Measurement(GpuLimits(), "geometry-comparison", args.output)
    cameras = [
        (f"calibration-{i + 1}", render_camera(row)) for i, row in enumerate(subset)
    ]
    directions = [row["light"]["direction_to_sun_in_court"] for row in assignments]
    cameras.append(("nadir", overview_camera(request["receiver_plan"], directions)))
    results = []
    for method, path in paths.items():
        result = compare_one(
            method,
            path,
            request,
            cameras,
            tuple(captures["validation"].items()),
            assignments,
            args.output,
            measure,
        )
        results.append(
            {
                "method": method,
                "gaussians": result["gaussians"],
                "result_sha256": sha(args.output / f"{method}.json"),
            }
        )
        torch.cuda.empty_cache()
    report = args.output / "geometry-comparison.json"
    publish_json(
        report,
        {
            "schema": "court_weather_sun_b00_geometry_comparison_v1",
            "request_sha256": sha(args.request),
            "capture_split_sha256": sha(scene / "captured-splits.json"),
            "w2_cameras_sha256": sha(args.w2_cameras),
            "calibration_ids": [row["base_sample_id"] for row in subset],
            "nadir_size": [cameras[-1][1].image_width, cameras[-1][1].image_height],
            "rgb_sha256": {p.name: sha(p) for p in sorted(args.output.glob("*.png"))},
            "methods": results,
        },
    )
    measure.finish(max(row["gaussians"] for row in results), receipt_sha256=sha(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "calibration", "s1", "s2", "w2", "w2-cameras", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    compare(parser.parse_args())
