"""Connect sparse QA receivers to the pinned GS-IR v2 shadow tracer."""

import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tennis_s1.__main__ import Measurements
from tennis_s1.fit import model_from_checkpoint, require_completed
from tennis_s1.inputs import digest, read_json
from tennis_s1.observe_blockers import coordinates_in_court
from tennis_s1.optics import field, weather_box_mask, with_floor_depth_bias
from tennis_s1.relight import (
    read_receiver_plan,
    receiver_domain,
    save_image_arrays,
    sun_samples,
)
from tennis_s1.shadow_v2 import (
    CLASS_NAMES,
    caster_classes,
    check_crossing_fixture,
    trace_disk,
    traced_map,
)


def verified(reference):
    path = Path(reference["path"])
    if digest(path) != reference["sha256"]:
        raise ValueError(f"Input hash changed: {path}")
    return path


@torch.no_grad()
def trace(plan, output, metric):
    request = read_json(verified(plan["render"]), "tennis_s1_request_v1")
    settings = request["shadow"]
    if settings["depth_bias_texels"] != 2:
        raise ValueError("Expected the rendering's approved 2-texel correction")
    model, saved = model_from_checkpoint(request["material"])
    require_completed(saved, "material")
    if saved["geometry_sha256"] != plan["geometry_sha256"]:
        raise ValueError(
            "Material checkpoint geometry differs from the measured casters"
        )
    gaussians = field(model)
    xyz = gaussians[0]
    check_crossing_fixture(xyz.device)
    court = read_receiver_plan(settings["receiver_plan"])
    matrix = torch.as_tensor(
        court["nht_from_reference_court"], dtype=torch.float64, device=xyz.device
    )
    coordinates = coordinates_in_court(xyz, matrix)
    with np.load(verified(plan["v2_samples"]), allow_pickle=False) as baseline:
        if not torch.equal(
            coordinates, torch.from_numpy(baseline["caster_centres_m"]).to(xyz.device)
        ):
            raise ValueError(
                "The rendered Gaussian IDs differ from the v2 geometry order"
            )
    with np.load(verified(plan["observation"]), allow_pickle=False) as observation:
        weights = torch.from_numpy(observation["scene_max_weights"]).to(xyz.device)
    if weights.shape != xyz.shape[:1] or not torch.isfinite(weights).all():
        raise ValueError("Missing or invalid photographed-view contributions")
    classes = caster_classes(coordinates, court)
    domain, cropped = receiver_domain(settings, gaussians, court)
    if not cropped:
        raise ValueError("The shadow tracer requires the shared caster crop")
    box_ids = weather_box_mask(xyz, court).nonzero().flatten()
    casters = tuple(values[box_ids] for values in gaussians)
    normal = matrix[:3, 2].float()
    bias = settings["bias_metres"] * request["config"]["scene_units_per_metre"]
    map_args = (
        domain,
        casters,
        box_ids,
        settings["resolution"],
        settings["padding_scene_units"],
    )
    groups = defaultdict(list)
    for row in plan["views"]:
        groups[row["light_id"].rsplit("-i", 1)[0]].append(row)
    max_delta, traced_pixels, dark_pixels, built = 0.0, 0, 0, 0
    for rows in groups.values():
        maps = None
        for row in rows:
            with np.load(verified(row["probe"]), allow_pickle=False) as raw:
                pixels = torch.from_numpy(raw["pixels"])
                points = torch.from_numpy(raw["points_nht"]).to(xyz.device)
                previous = torch.from_numpy(raw["visibility"]).to(xyz.device)
            if len(points):
                light = read_json(
                    Path(request["lights"]) / f"{row['light_id']}.json",
                    "court_weather_sun_light_v1",
                )
                axis = xyz.new_tensor(light["direction_to_sun_in_nht_scene"])
                rays, strengths = sun_samples(light, xyz.device)
                if maps is None:
                    first_rays, first_axis = rays, axis
                    centre, centre_ids = traced_map(axis, *map_args)
                    centre = with_floor_depth_bias(
                        centre, normal, settings["depth_bias_texels"]
                    )
                    raw_maps, map_ids = zip(
                        *(traced_map(ray, *map_args) for ray in rays), strict=True
                    )
                    maps = [
                        with_floor_depth_bias(
                            image, normal, settings["depth_bias_texels"]
                        )
                        for image in raw_maps
                    ]
                    del raw_maps
                    built += len(maps) + 1
                if not (rays.equal(first_rays) and axis.equal(first_axis)):
                    raise ValueError(
                        "Cannot reuse shadow maps across different directions"
                    )
                visibility, coverage, hit = trace_disk(
                    points,
                    centre,
                    centre_ids,
                    maps,
                    map_ids,
                    rays,
                    strengths,
                    axis,
                    bias,
                )
                shaded = visibility < 0.5
                if not coverage.all() or not torch.equal(shaded, previous < 0.5):
                    raise ValueError(
                        "The traced coverage or shadow boundary differs from the scored pixels"
                    )
                torch.testing.assert_close(visibility, previous, atol=1e-6, rtol=0)
                if not (hit[shaded] >= 0).all():
                    raise ValueError(
                        "A covered shaded endpoint has no opacity-crossing caster"
                    )
                max_delta = max(max_delta, float((visibility - previous).abs().max()))
                dark_pixels += int(shaded.sum())
                hit = torch.where(shaded, hit, -1)
            else:
                visibility = previous
                hit = torch.empty(0, dtype=torch.long, device=xyz.device)
            labels = torch.where(hit >= 0, classes[hit.clamp_min(0)], 0)
            maximum = torch.where(hit >= 0, weights[hit.clamp_min(0)], torch.nan)
            traced_pixels += len(pixels)
            save_image_arrays(
                output / f"{row['method']}--{row['base_sample_id']}.npz",
                {
                    "pixels": pixels,
                    "visibility": visibility,
                    "caster": hit,
                    "class": labels,
                    "max_capture_contribution": maximum,
                },
            )
    metric.update(
        gaussians=len(xyz),
        box_gaussians=len(box_ids),
        shadow_maps=built,
        traced_pixels=traced_pixels,
        shadowed_pixels=dark_pixels,
        classes=list(CLASS_NAMES),
        max_saved_visibility_error=max_delta,
        output_bytes=sum(file.stat().st_size for file in output.glob("*.npz")),
    )


def main():
    if (
        not os.environ.get("TENNIS_RUN_ID")
        or os.environ.get("GSIR_REQUIRE_COMPILED_PBR") != "1"
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability() != (12, 0)
    ):
        raise RuntimeError("Use the managed single-device CUDA queue")
    source, output = map(Path, sys.argv[1:])
    plan = read_json(source, "tennis_s1_stripe_shadow_trace_plan_v1")
    output.mkdir(parents=True, exist_ok=False)
    measures = Measurements(output / "metrics.jsonl")
    measures.start()
    with measures.stage("stripe_shadow_trace") as metric:
        trace(plan, output, metric)


if __name__ == "__main__":
    main()
