"""Measure filtered direct shadows on the same eight v2 floor and post probes."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from tennis_s1.__main__ import Measurements
from tennis_s1.fit import model_from_checkpoint, require_completed
from tennis_s1.floor_irradiance import floor_shadow_casters
from tennis_s1.inputs import digest, read_json
from tennis_s1.observe_blockers import ground_coordinates
from tennis_s1.optics import field, with_floor_depth_bias
from tennis_s1.relight import read_receiver_plan, receiver_domain, sun_samples
from tennis_s1.shadow_probe import in_unobstructed_interior, net_profiles
from tennis_s1.shadow_v2 import (
    FLOATING,
    SELF_SHADOW,
    check_crossing_fixture,
    class_summary,
    summarize_post,
    trace_disk,
    traced_map,
)


def verified(reference):
    path = Path(reference["path"])
    if digest(path) != reference["sha256"]:
        raise ValueError(f"Frozen input has changed: {path}")
    return path


def replay(points, axis, rays, strengths, args, normal, texels, bias):
    centre, centre_ids = traced_map(axis, *args)
    raw_maps, map_ids = zip(*(traced_map(ray, *args) for ray in rays), strict=True)
    centre = with_floor_depth_bias(centre, normal, texels)
    maps = [with_floor_depth_bias(image, normal, texels) for image in raw_maps]
    del raw_maps
    vis, covered, hit = trace_disk(
        points, centre, centre_ids, maps, map_ids, rays, strengths, axis, bias
    )
    return vis, covered, hit, maps


@torch.no_grad()
def measure(plan, output, metric):
    request = read_json(verified(plan["request"]), "tennis_s1_request_v1")
    record = read_json(verified(plan["baseline"]), "tennis_s1_shadow_v2_bias_sweep_v1")
    settings = request["shadow"]
    texels = settings["depth_bias_texels"]
    if texels != 2 or record["selected_texels"] != texels:
        raise ValueError("The experiment requires the accepted v2 depth correction")
    saved_lights = next(
        item["lights"] for item in record["candidates"] if item["texels"] == texels
    )
    model, saved = model_from_checkpoint(request["material"])
    require_completed(saved, "material")
    if saved["geometry_sha256"] != record["geometry_sha256"]:
        raise ValueError("Material and probes use different Gaussian geometry")
    gaussians = field(model)
    xyz = gaussians[0]
    check_crossing_fixture(xyz.device)
    court = read_receiver_plan(settings["receiver_plan"])
    matrix = xyz.new_tensor(court["nht_from_reference_court"])
    normal = matrix[:3, 2]
    _, xy, points = ground_coordinates(court, matrix)
    domain, crop = receiver_domain(settings, gaussians, court)
    if not crop:
        raise ValueError("The probes require the shared v2 receiver crop")
    weather_mask, _ = floor_shadow_casters(xyz, court, "weather_box")
    filtered_mask, classes = floor_shadow_casters(xyz, court, "v2_real")
    with np.load(verified(plan["observation"]), allow_pickle=False) as source:
        weights = torch.from_numpy(source["scene_max_weights"]).to(xyz.device)
    if weights.shape != xyz.shape[:1] or not torch.isfinite(weights).all():
        raise ValueError("Capture weights do not cover the frozen geometry")
    args = [
        (
            domain,
            tuple(values[mask] for values in gaussians),
            mask.nonzero().flatten(),
            settings["resolution"],
            settings["padding_scene_units"],
        )
        for mask in (weather_mask, filtered_mask)
    ]
    bias = settings["bias_metres"] * request["config"]["scene_units_per_metre"]
    result = {}
    for light_id, prior in saved_lights.items():
        light = read_json(
            verified(plan["lights"][light_id]), "court_weather_sun_light_v1"
        )
        axis = xyz.new_tensor(light["direction_to_sun_in_nht_scene"])
        court_axis = xyz.new_tensor(light["direction_to_sun_in_court"])
        rays, strengths = sun_samples(light, xyz.device)
        region = in_unobstructed_interior(xy, court, court_axis)
        if int(region.sum()) != prior["floor_roi_points"]:
            raise ValueError(f"{light_id}: the frozen floor ROI has changed")
        vis, covered, hit, maps = replay(
            points, axis, rays, strengths, args[0], normal, texels, bias
        )
        old_shadow = region & (vis < 0.5)
        old_class = classes[hit.clamp_min(0)]
        old_false = old_shadow & ((old_class == SELF_SHADOW) | (old_class == FLOATING))
        old_real = old_shadow & ~old_false
        if not covered[region].all() or not (hit[old_shadow] >= 0).all():
            raise ValueError(
                f"{light_id}: original shadow samples are not fully attributed"
            )
        for code, name in enumerate(
            ("tall", "perimeter", "net_post", "self_shadow", "floating"), 1
        ):
            if (
                int((old_shadow & (old_class == code)).sum())
                != prior["classes"][name]["floor_points"]
            ):
                raise ValueError(
                    f"{light_id}: stored v2 {name} count does not reproduce"
                )
        del maps
        vis, covered, hit, maps = replay(
            points, axis, rays, strengths, args[1], normal, texels, bias
        )
        shadow = region & (vis < 0.5)
        if not covered[region].all() or not (hit[shadow] >= 0).all():
            raise ValueError(
                f"{light_id}: filtered shadow samples are not fully attributed"
            )
        hit = torch.where(shadow, hit, -1)
        labels = torch.where(shadow, classes[hit.clamp_min(0)], 0)
        stats = class_summary(labels, hit, region, weights)
        false_count = (
            stats["self_shadow"]["floor_points"] + stats["floating"]["floor_points"]
        )
        real_count = int(shadow.sum()) - false_count
        row = {
            "floor_roi_points": prior["floor_roi_points"],
            "v2_real": int(old_real.sum()),
            "v2_false": int(old_false.sum()),
            "a4_real": real_count,
            "a4_false": false_count,
            "v2_real_became_lit": int((old_real & ~shadow).sum()),
            "v2_false_stayed_shadowed": int((old_false & shadow).sum()),
            "v2_lit_became_shadowed": int((region & ~old_shadow & shadow).sum()),
            "classes": stats,
        }
        if "net_post" in prior:
            profiles = net_profiles(court, matrix, court_axis, maps, strengths, bias)
            row["net_post"] = summarize_post(
                profiles, court["net"]["post_x_m"], court["ground_alignment_q95_m"]
            )
        result[light_id] = row
        del maps
    posts = [row["net_post"] for row in result.values() if "net_post" in row]
    checks = {
        "false_shadow_zero": all(row["a4_false"] == 0 for row in result.values()),
        "v2_real_area_equal": all(
            row["a4_real"] == row["v2_real"] for row in result.values()
        ),
        "post_shadows_passed": len(posts) == 4 and all(row["pass"] for row in posts),
    }
    summary = {
        "schema": "tennis_s1_floor_filtered_gate_v1",
        "geometry_sha256": saved["geometry_sha256"],
        "checks": checks,
        "passed": all(checks.values()),
        "lights": result,
    }
    with (output / "filtered-gate.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    metric.update(
        gaussians=len(xyz),
        v2_casters=int(weather_mask.sum()),
        a4_casters=int(filtered_mask.sum()),
        light_conditions=len(result),
        checks=checks,
        output_bytes=(output / "filtered-gate.json").stat().st_size,
    )


def main():
    if (
        not os.environ.get("TENNIS_RUN_ID")
        or os.environ.get("GSIR_REQUIRE_COMPILED_PBR") != "1"
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability() != (12, 0)
    ):
        raise RuntimeError("Use the managed single-device CUDA queue")
    plan, output = map(Path, sys.argv[1:])
    source = read_json(plan, "tennis_s1_floor_filtered_gate_plan_v1")
    output.mkdir(parents=True, exist_ok=False)
    measures = Measurements(output / "metrics.jsonl")
    measures.start()
    with measures.stage("floor_filtered_shadow_gate") as metric:
        measure(source, output, metric)


if __name__ == "__main__":
    main()
