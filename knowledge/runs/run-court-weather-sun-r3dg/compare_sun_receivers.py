"""Compare aligned-floor ray probes and R3DG's rendered receiver visibility on B00."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from production_jobs import sha
from qualify_direct_sun import GROUPS, caster_groups
from torch.nn.functional import grid_sample

OFFSETS_M = (0.0, 0.02, 0.05, 0.10, 0.20)
OFFICIAL_OFFSET = 0.05  # NHT scene units, as in the upstream R3DG trace wrapper.
OFFICIAL_NEAR = 0.01
EXPECTED_REQUEST = "0532fca735fa2ce7f6f40f2ab5b596c321b64f009ae3bed30a9a7fa3e639b814"
EXPECTED_GEOMETRY = "8d56394da5cabfbbce0ab50f593b741c48f22ffbb248f2184f9ac6bf88c400a5"


def classify_pixels(samples: torch.Tensor, in_frame: torch.Tensor) -> tuple[dict, torch.Tensor, torch.Tensor]:
    lit, potential, near, elevated, real, unknown = samples.unbind(-1)
    valid = in_frame & (potential > 1e-6) & samples.isfinite().all(-1)
    visibility = torch.where(valid, (lit / potential.clamp_min(1e-6)).clamp(0, 1), torch.nan)
    dark = valid & (visibility < 0.5)
    fake = near + elevated
    missing = dark & (unknown >= torch.maximum(fake, real))
    falses = dark & ~missing & (fake >= real)
    lower = falses & (near >= elevated)
    higher = falses & ~lower
    real_shadow = dark & ~missing & ~falses
    labels = torch.full_like(lit, -1, dtype=torch.int8)
    labels[valid] = 0
    labels[real_shadow] = 1
    labels[lower] = 2
    labels[higher] = 3
    labels[missing] = 4
    result = {
        "roi_points": len(valid), "in_frame_points": int(in_frame.sum()), "measured_points": int(valid.sum()),
        "blocked_points": int(dark.sum()), "near_floor_false_points": int(lower.sum()),
        "elevated_false_points": int(higher.sum()), "real_blocked_points": int(real_shadow.sum()),
        "unattributed_points": int(missing.sum()), "fake_blocked_fraction_of_roi": float(falses.sum()) / len(valid),
        "visibility_p10_p50_p90": visibility[valid].quantile(lit.new_tensor([0.1, 0.5, 0.9])).tolist() if valid.any() else [],
    }
    result["floor_passed"] = bool(valid.all() and not missing.any() and 20 * int(falses.sum()) <= len(valid))
    return result, visibility, labels


def offsets_allowed(case: dict) -> bool:
    floors = [light["top_down_floor"] for light in case["lights"]]
    if not any(floor["fake_blocked_fraction_of_roi"] > 0.05 for floor in floors):
        return False
    return sum(x["near_floor_false_points"] for x in floors) > sum(x["elevated_false_points"] for x in floors)


def sun_rays(model, light):
    like = model.get_xyz
    directions = like.new_tensor(light["disk_samples"]["directions_in_nht_scene"])
    weights = like.new_tensor(light["disk_samples"]["weights_sr"])
    center = like.new_tensor(light["direction_to_sun_in_nht_scene"])
    if directions.shape != (16, 3) or weights.shape != (16,) or not (weights > 0).all():
        raise ValueError("Expected the fixed 16-ray disk quadrature")
    torch.testing.assert_close(directions.norm(dim=1), torch.ones_like(weights), atol=2e-6, rtol=0)
    torch.testing.assert_close(center.norm(), center.new_ones(()), atol=2e-6, rtol=0)
    return directions, weights / weights.sum(), center


def center_hits(points, center, tracer):
    from bvh_tracing import _C

    direction = center.expand_as(points).contiguous()
    return _C.trace_bvh_first_hit(
        tracer.tracer.tree, tracer.tracer.aabb, points + direction * tracer.bias, direction,
        tracer.caster_points, tracer.inverse_cov, tracer.opacity, tracer.caster_normals, tracer.near,
    ).long()


def receiver_features(tracer, rays, caster_labels, measure, receivers=slice(None)):
    directions, weights, center = rays
    features, hits = [], []
    receiver_points, receiver_normals = tracer.points[receivers], tracer.normals[receivers]
    for start in range(0, len(receiver_points), 8192):
        measure.guard()
        points = receiver_points[start:start + 8192]
        normals = receiver_normals[start:start + 8192]
        cosine_weights = (normals @ directions.T).clamp_min(0) * weights
        front = cosine_weights > 0
        rows, columns = front.nonzero(as_tuple=True)
        per_ray = torch.zeros_like(cosine_weights)
        if len(rows):
            per_ray[rows, columns] = tracer.trace(points[rows], directions[columns])[:, 0]
        potential = cosine_weights.sum(dim=1)
        lit = (cosine_weights * per_ray).sum(dim=1)
        loss = (potential - lit).clamp_min(0)
        attenuated = loss > 1e-7
        first = torch.full((len(points),), -1, dtype=torch.long, device=points.device)
        if attenuated.any():
            first[attenuated] = center_hits(points[attenuated], center, tracer)
        labels = torch.where(first >= 0, caster_labels[first.clamp_min(0)], -1)
        features.append(torch.stack((lit, potential, loss * (labels == 3), loss * (labels == 4),
                                     loss * ((labels >= 0) & (labels <= 2)), loss * (labels == -1)), dim=-1))
        hits.append(first)
    return torch.cat(features), torch.cat(hits)


def floor_receivers(court_centres, tolerance):
    return (court_centres[:, 2].abs() <= tolerance).nonzero().flatten()


def overview_half_extents(plan, directions=()):
    half_extents = np.asarray(plan["playable_half_extent_m"]) + 0.75
    if len(directions):
        sun = np.asarray(directions, dtype=np.float64)
        profile = np.asarray(plan["net"]["profile"], dtype=np.float64)
        starts = np.column_stack((profile[:, 0], np.zeros(len(profile))))
        shadow = -sun[:, :2] / np.linalg.norm(sun[:, :2], axis=1, keepdims=True)
        length = profile[:, 1, None] * np.linalg.norm(sun[:, :2], axis=1) / sun[:, 2]
        before = starts[:, None] - 0.6 * shadow
        after = starts[:, None] + (length + 0.6)[..., None] * shadow
        endpoints = np.abs(np.stack((before, after))).max(axis=(0, 1, 2))
        half_extents = np.maximum(half_extents, endpoints + 0.05)
    return half_extents


def overview_camera(plan, directions=()):
    from tennis_s2.data import make_camera

    ground = np.asarray(plan["nht_from_reference_court"])
    axes = ground[:3, :3] / np.linalg.norm(ground[:3, :3], axis=0)
    world_to_camera = np.diag([1, -1, -1]) @ axes.T
    height_m = 32.0
    center = (ground @ [0, 0, height_m, 1])[:3]
    width, height = (int(np.ceil(2 * extent / 0.025)) for extent in overview_half_extents(plan, directions))
    focal = height_m / 0.025
    intrinsic = [[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]]
    return make_camera(width, height, intrinsic, world_to_camera, -(world_to_camera @ center), "court-overview")


def splat(model, camera, features, measure, *, contribution, receivers=slice(None)):
    from gaussian_renderer.r3dg_rasterization import (
        GaussianRasterizationSettings,
        GaussianRasterizer,
    )

    measure.guard()
    settings = GaussianRasterizationSettings(
        image_height=camera.image_height, image_width=camera.image_width,
        tanfovx=camera.image_width / (2 * camera.fx), tanfovy=camera.image_height / (2 * camera.fy),
        cx=camera.cx, cy=camera.cy, bg=features.new_zeros(3), scale_modifier=1.0,
        viewmatrix=camera.world_view_transform, projmatrix=camera.full_proj_transform,
        sh_degree=model.active_sh_degree, campos=camera.camera_center, prefiltered=False,
        backward_geometry=False, computer_pseudo_normal=False, debug=False, max_pixel_weight=contribution,
    )
    positions = model.get_xyz[receivers]
    _, _, color, opacity, _, pixels, _, _, weights, _ = GaussianRasterizer(settings)(
        means3D=positions, means2D=torch.zeros_like(positions), shs=model.get_shs[receivers],
        opacities=model.get_opacity[receivers], scales=model.get_scaling[receivers], rotations=model.get_rotation[receivers],
        features=features,
    )
    measure.guard()
    return color, opacity, pixels, weights[:, 0]


def sample_image(pixels, camera, points):
    view = points @ camera.world_view_transform[:3, :3] + camera.world_view_transform[3, :3]
    z = view[:, 2]
    uv = view[:, :2] / z[:, None].clamp_min(1e-6)
    uv = uv * uv.new_tensor([camera.fx, camera.fy]) + uv.new_tensor([camera.cx, camera.cy])
    grid = 2 * uv / uv.new_tensor([camera.image_width - 1, camera.image_height - 1]) - 1
    valid = (z > 0) & (grid.abs() <= 1).all(dim=-1)
    values = grid_sample(pixels[None], grid[None, :, None], mode="bilinear", align_corners=True)[0, :, :, 0].T
    return values, valid


def post_profiles(pixels, camera, plan, matrix, sun):
    from tennis_s2.court import profile_distances, shadow_interval, transform_points

    profiles = []
    for x, height in plan["net"]["profile"]:
        offsets, shadow, length = profile_distances(height, sun, matrix.device)
        xy = offsets[:, None] * shadow + offsets.new_tensor([x, 0])
        points = transform_points(torch.column_stack((xy, torch.zeros_like(offsets))), matrix).float()
        samples, in_frame = sample_image(pixels, camera, points)
        _, vis, _ = classify_pixels(samples, in_frame)
        known = bool(vis.isfinite().all())
        interval = shadow_interval(offsets.tolist(), vis.tolist(), length, plan["ground_alignment_q95_m"]) if known else {"passed": False}
        profiles.append({"x_m": x, "expected_length_m": length, "net_height_m": height,
                         "in_frame_points": int(in_frame.sum()), "measured_points": int(vis.isfinite().sum()),
                         "sample_points": len(points), "visibility_complete": known, **interval})
    post_height = plan["net"]["post_height_m"]
    passed = all(any(p["x_m"] * sign > 0 and p["net_height_m"] == post_height and p["passed"]
                     for p in profiles) for sign in (-1, 1))
    return profiles, passed


def plane_observation(points, rays, tracer, caster_labels, measure):
    from tennis_s2.qualification import light_visibility

    directions, weights, center = rays
    vis = light_visibility(points, directions, weights, tracer, 8192, measure.guard)
    dark = vis < 0.5
    labels = torch.full_like(vis, -1, dtype=torch.long)
    for rows in dark.nonzero().flatten().split(8192):
        if len(rows):
            measure.guard()
            hit = center_hits(points[rows], center, tracer)
            labels[rows] = torch.where(hit >= 0, caster_labels[hit.clamp_min(0)], -1)
    return {"roi_points": len(vis), "blocked_points": int(dark.sum()),
            "visibility_p10_p50_p90": vis.quantile(vis.new_tensor([0.1, 0.5, 0.9])).tolist(),
            "unattributed_points": int((dark & (labels == -1)).sum()),
            "groups": {name: int((labels == i).sum()) for i, name in enumerate(GROUPS)}}


def camera_case(model, tracer, caster_labels, assignment, plan, matrix, camera, measure, *, plane, receivers=None):
    from tennis_s2.court import interior_court_points
    from tennis_s2.data import render_camera

    light = assignment["light"]
    rays = sun_rays(model, light)
    sun = model.get_xyz.new_tensor(light["direction_to_sun_in_court"])
    points = interior_court_points(plan, matrix, sun)
    selected = slice(None) if receivers is None else receivers
    features, first = receiver_features(tracer, rays, caster_labels, measure, selected)
    rgb, _, top, weights = splat(model, camera, features, measure, contribution=True, receivers=selected)
    fixed_camera = render_camera(assignment["camera"])
    fixed_rgb, _, fixed, _ = splat(model, fixed_camera, features, measure, contribution=False, receivers=selected)
    top_floor, top_vis, labels = classify_pixels(*sample_image(top, camera, points))
    fixed_floor, _, _ = classify_pixels(*sample_image(fixed, fixed_camera, points))
    profiles, posts = post_profiles(top, camera, plan, matrix, sun)
    post_gate = receivers is not None or light["azimuth_deg"] in (90, 270)
    if receivers is not None and any(p["in_frame_points"] != p["sample_points"] for p in profiles):
        raise ValueError("The nadir camera clipped a frozen net or post profile")
    result = {
        "light_id": assignment["light_id"], "azimuth_deg": light["azimuth_deg"], "elevation_deg": light["elevation_deg"],
        "base_sample_id": assignment["camera"]["base_sample_id"], "top_down_floor": top_floor, "fixed_view_floor": fixed_floor,
        "post_gate_applied": post_gate, "post_gate_passed": not post_gate or posts, "profiles": profiles,
        "passed": top_floor["floor_passed"] and (not post_gate or posts),
    }
    if plane:
        result["plane_same_distances"] = plane_observation(points, rays, tracer, caster_labels, measure)
    contributions = weights * (features[:, 1] - features[:, 0]).clamp_min(0)
    active = (first >= 0) & (contributions > 0)
    caster_scores = torch.zeros_like(tracer.opacity).scatter_add_(0, first[active], contributions[active])
    planes = {"top_visible": (top[0] / top[1].clamp_min(1e-6)).clamp(0, 1), "top_rgb": rgb,
              "fixed_visible": (fixed[0] / fixed[1].clamp_min(1e-6)).clamp(0, 1), "fixed_rgb": fixed_rgb,
              "floor_visibility": top_vis, "floor_classes": labels, "caster_scores": caster_scores}
    return result, {name: image.cpu().numpy() for name, image in planes.items()}


def run(args):
    from tennis_s2.court import court_matrix, transform_points
    from tennis_s2.qualification import capture_evidence
    from tennis_s2.run_state import (
        GpuLimits,
        Measurement,
        publish_json,
        read_checkpoint,
        restore_model,
    )
    from tennis_s2.visibility import TraceScene

    request_hash, geometry_hash = sha(args.request), sha(args.checkpoint)
    if (request_hash, geometry_hash) != (EXPECTED_REQUEST, args.checkpoint_sha256):
        raise ValueError("B00 request and S2 30,000-update checkpoint pins differ")
    request = json.loads(args.request.read_text())
    cases = [("upstream_distances", OFFICIAL_OFFSET, OFFICIAL_NEAR),
             ("b00_distances", request["ray_bias_m"] * request["units_per_metre"],
              request["ray_near_m"] * request["units_per_metre"])]
    if args.floor_layer:
        cases = cases[:1]
    if args.baseline:
        prior = json.loads(args.baseline.read_text())
        if (prior["request_sha256"], prior["checkpoint_sha256"]) != (request_hash, geometry_hash):
            raise ValueError("Offset sweep must use the verified baseline geometry and inputs")
        if not prior["offsets_allowed"]:
            publish_json(args.output / "receiver-sun.json", {"state": "skipped", "baseline_sha256": sha(args.baseline),
                         "reason": "Official gate passed or near-floor false first hits did not dominate"})
            return
        cases = [(f"offset_{value:.2f}m", value * request["units_per_metre"], OFFICIAL_NEAR) for value in OFFSETS_M]
    measure = Measurement(GpuLimits(), "receiver-sun", args.output)
    state = read_checkpoint(args.checkpoint)
    if state["stage"] != "geometry" or state["step"] != 30_000:
        raise ValueError("Expected the completed geometry stage")
    model = restore_model(state)
    frozen = state["frozen_sha256"]
    del state
    scale = request["units_per_metre"]
    plan = request["receiver_plan"]
    tracer = TraceScene(model, scale, request["ray_bias_m"], request["ray_near_m"], plan)
    caster_ids = tracer.caster_mask.nonzero().flatten()
    matrix = court_matrix(plan, tracer.points)
    centers_m = transform_points(tracer.caster_points, torch.linalg.inv(matrix)).cpu().numpy()
    labels = torch.as_tensor(caster_groups(centers_m, plan), device=tracer.points.device)
    assignments = [row for row in request["render"] if row["camera"]["base_sample_id"] in request["direct_sun_ids"]]
    if {(r["light"]["azimuth_deg"], r["light"]["elevation_deg"]) for r in assignments} != {(a, e) for a in (0, 90, 180, 270) for e in (45, 75)} or len(assignments) != 8:
        raise ValueError("Expected the eight frozen B00 light assignments")
    directions = [row["light"]["direction_to_sun_in_court"] for row in assignments] if args.floor_layer else ()
    camera = overview_camera(plan, directions)
    receivers = None
    if args.floor_layer:
        receiver_m = transform_points(tracer.points, torch.linalg.inv(matrix))
        receivers = floor_receivers(receiver_m, plan["ground_alignment_q95_m"])
        if not len(receivers):
            raise ValueError("The aligned floor layer has no receivers")
    summaries = []
    observed = np.zeros(len(caster_ids), dtype=bool)
    for name, bias, near in cases:
        tracer.bias, tracer.near = bias, near
        results, arrays = [], {}
        for index, assignment in enumerate(assignments):
            light, data = camera_case(model, tracer, labels, assignment, plan, matrix, camera, measure,
                                      plane=not (args.baseline or args.floor_layer), receivers=receivers)
            results.append(light)
            observed |= data["caster_scores"] > 0
            arrays.update({f"{index}_{key}": value for key, value in data.items()})
            print(name, light["light_id"], light["top_down_floor"]["fake_blocked_fraction_of_roi"], light["passed"], flush=True)
        artifact = args.output / f"{name}.npz"
        np.savez_compressed(artifact, **arrays)
        case = {"name": name, "offset_m": bias / scale, "near_m": near / scale,
                "artifact": artifact.name, "artifact_sha256": sha(artifact), "lights": results,
                "passed": all(light["passed"] for light in results)}
        summaries.append(case)
        if args.baseline and case["passed"]:
            break
    selected = np.flatnonzero(observed)
    ids = caster_ids[torch.as_tensor(selected, device=caster_ids.device)]
    total_casters = len(caster_ids)
    del tracer
    weights, views = capture_evidence(model, ids, Path(request["scene_root"]), request["train_ids"], measure.guard)
    evidence = args.output / "capture-contributions.npz"
    np.savez_compressed(evidence, gaussian_id=ids.cpu().numpy(), local_index=selected,
                        center_m=centers_m[selected], group=labels.cpu().numpy()[selected],
                        max_pixel_weight=weights.cpu().numpy(), max_capture_index=views.cpu().numpy())
    default = summaries[0]
    receipt = {"state": "measured", "schema": "r3dg_receiver_sun_v1", "request_sha256": request_hash,
               "checkpoint_sha256": geometry_hash, "frozen_sha256": frozen, "cases": summaries,
               "offsets_allowed": not (args.baseline or args.floor_layer) and not default["passed"] and offsets_allowed(default),
               "selected_case": next((case["name"] for case in summaries if case["passed"]), None) if args.baseline else (default["name"] if default["passed"] else None),
               "capture_ids": request["train_ids"], "capture_contributions_sha256": sha(evidence)}
    if args.floor_layer:
        receipt.update(schema="r3dg_floor_layer_sun_v1",
                       receiver_centre_max_abs_height_m=plan["ground_alignment_q95_m"],
                       receiver_gaussians=len(receivers), caster_gaussians=total_casters,
                       nadir_width_height=[camera.image_width, camera.image_height],
                       receiver_plan_sha256=request["receiver_plan_sha256"],
                       scene_sha256=request["scene_sha256"], lighting_sha256=request["lighting_sha256"],
                       view_sha256=request["view_sha256"])
    publish_json(args.output / "receiver-sun.json", receipt)
    measure.finish(len(model.get_xyz), caster_gaussians=total_casters, receipt_sha256=sha(args.output / "receiver-sun.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", default=EXPECTED_GEOMETRY)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", type=Path)
    mode.add_argument("--floor-layer", action="store_true")
    args = parser.parse_args()
    if args.checkpoint_sha256 != EXPECTED_GEOMETRY and not args.floor_layer:
        parser.error("A different pinned checkpoint requires the floor-layer mode")
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        run(args)


if __name__ == "__main__":
    main()
