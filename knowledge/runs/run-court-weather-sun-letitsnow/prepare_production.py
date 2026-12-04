"""Validate the existing B00 capture split and the approved W1/W2 proxy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adapter import scene_geometry
from frozen_views import FrozenViews
from prepare_b00_mpm import b00_domain
from prepare_inputs import (
    SCENE_SHA,
    VIEW_SHA,
    captured_train_images,
    filter_colmap_images,
    read_pin,
)

from src.synthetic_data_generation.dataset.court.assets import file_sha256
from src.utils.io import save_json_atomic

PROXY_SHA = "6bf532ad3c0050845be4896fe743c69b64e11cd336464ac333ab064de49aa448"
PROXY_MANIFEST_SHA = "f7a3cc06128768fbb5dadf5e50b0f7eaae279c79c9a7f59b871a97ef3c3935b8"


def prepare(args: argparse.Namespace) -> dict:
    scene = json.loads(
        read_pin(args.scene_export / "scene-manifest.json", SCENE_SHA).read_text()
    )
    files = scene["files"]
    train = captured_train_images(args.scene_export, files)
    source = json.loads((args.static_input / "source.json").read_text())
    images_path = "sparse/0/images.txt"
    image_bytes = read_pin(
        args.scene_export / images_path, files[images_path]
    ).read_text()
    staged = read_pin(args.static_input / images_path, source["images_sha256"])
    if (
        source["scene_manifest_sha256"] != SCENE_SHA
        or source["capture_count"] != len(train)
        or len(train) != 429
        or staged.read_text() != filter_colmap_images(image_bytes, train)
        or {item.name for item in (args.static_input / "images").iterdir()}
        != set(train)
    ):
        raise ValueError("The static fit must use the frozen B00 training captures")
    for path in [
        "sparse/0/cameras.txt",
        "sparse/0/points3D.ply",
        *(f"images/{name}" for name in train),
    ]:
        read_pin(args.static_input / path, files[path])

    proxy = json.loads(read_pin(args.proxy_manifest, PROXY_MANIFEST_SHA).read_text())
    mesh = read_pin(args.proxy_manifest.parent / proxy["geometry"]["path"], PROXY_SHA)
    views = FrozenViews.read(args.views, VIEW_SHA)
    info = scene_geometry(views, args.nht_scene.resolve(strict=True).parents[2])
    box = info["vendor_scene"]
    if (
        proxy["definition"] != "court_aligned_floor_tsdf_structures_no_net_v1"
        or proxy["mesh_sha256"] != PROXY_SHA
        or proxy["view_manifest_sha256"] != VIEW_SHA
        or proxy["mesh"]["analytic_floor_xy_m"]
        != [box["minimum_m"][:2], box["maximum_m"][:2]]
        or info["nht_scene_units_per_metre"] != proxy["nht_scene_units_per_metre"]
    ):
        raise ValueError("The approved proxy and frozen metric scene disagree")
    domain = b00_domain(
        {
            **box,
            "schema": "w2_b00_tsdf_plan_v1",
            "view_manifest_sha256": VIEW_SHA,
            "nht_scene_units_per_metre": info["nht_scene_units_per_metre"],
        }
    )
    args.output.mkdir(parents=True, exist_ok=True)
    domain_path = args.output / "domain.json"
    if domain_path.exists():
        if json.loads(domain_path.read_text()) != domain:
            raise ValueError(
                "The production MPM domain is already pinned to other inputs"
            )
    else:
        save_json_atomic(domain, domain_path)
    config = {}
    for effect, particles in (("rain", 1000), ("fog", 5000)):
        config_path = args.vendor / "configs" / f"{effect}.json"
        values = json.loads(config_path.read_text())
        simulation = values["simulation"]
        if (
            values["effect"] != effect
            or simulation["num_simulation_steps"] != 500
            or simulation["num_particles_per_emission"] != particles
            or simulation["emission_interval"] != 2
        ):
            raise ValueError(f"The fixed {effect} production settings changed")
        config[effect] = file_sha256(config_path)
    return {
        "schema": "w2_b00_production_plan_v1",
        "scene_manifest_sha256": SCENE_SHA,
        "view_manifest_sha256": VIEW_SHA,
        "static_camera_count": len(train),
        "static_images_sha256": source["images_sha256"],
        "proxy_manifest_sha256": PROXY_MANIFEST_SHA,
        "proxy_mesh_sha256": file_sha256(mesh),
        "proxy_triangle_count": proxy["mesh"]["faces"],
        "domain_sha256": file_sha256(domain_path),
        "config_sha256": config,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "scene-export",
        "nht-scene",
        "static-input",
        "views",
        "proxy-manifest",
        "vendor",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(args)
    path = args.output / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("A different B00 production plan already exists")
    if not path.exists():
        save_json_atomic(plan, path)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
