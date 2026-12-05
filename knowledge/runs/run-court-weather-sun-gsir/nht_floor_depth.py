"""Read camera z from the frozen A0 renderer through its public file boundary."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from make_request import reference, write_json
from production_appearance import PLAN_SCHEMA, checked_path, render_views
from run_gsir import check_file, read_json, sha256

from src.synthetic_data_generation.rendering.nht import (
    NHTRenderCamera,
    NHTRenderCommandRequest,
    NHTRenderRequest,
)
from src.synthetic_data_generation.rendering.nht.client import NHTRenderClient
from src.synthetic_data_generation.scene_contract import RigidTransform

DEPTH_PLAN_SCHEMA = "tennis_s1_nht_floor_depth_plan_v1"
DEPTH_RECEIPT_SCHEMA = "tennis_s1_nht_floor_depth_receipt_v1"


def a0_renderer(
    base: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    manifest_path = checked_path(base["manifest"])
    manifest = read_json(manifest_path, "court_weather_sun_view_manifest_v1")
    pool_path = manifest_path.parent / manifest["b00_pool"]["path"]
    check_file(pool_path, manifest["b00_pool"]["sha256"])
    pool = read_json(pool_path, "court_scale_dataset_version_v1")
    request_path = pool_path.parent / pool["request_path"]
    check_file(request_path, pool["request_sha256"])
    renderer = read_json(request_path, "court_scale_condition_request_v1")["renderer"]
    asset = pool["scenes"][0]
    asset_path = pool_path.parent / asset["asset_manifest_path"]
    check_file(asset_path, asset["asset_manifest_sha256"])
    scene = read_json(asset_path, "court_scale_scene_assets_v2")
    return manifest, renderer, scene


def depth_request(
    base: dict[str, Any],
    label: str,
    directory: Path,
) -> tuple[NHTRenderCommandRequest, dict[str, Any]]:
    manifest, renderer, scene = a0_renderer(base)
    executable = Path(renderer["executable"])
    check_file(executable, renderer["launcher_sha256"])
    for pin in renderer["runtime_source"]:
        checked_path(pin)
    scene_path = Path(scene["source_scene_path"]).resolve()
    scene_root = scene_path.parents[2]
    for key in ("scene_export", "checkpoint", "runtime_config", "alignment"):
        pin = manifest["scene"][key]
        check_file(scene_root / pin["path"], pin["sha256"])
    if scene_path != scene_root / manifest["scene"]["scene_export"]["path"]:
        raise ValueError("The A0 renderer must use the frozen B00 export")
    split, pairs = render_views(label, base)
    rows = {row["base_sample_id"]: row for row in manifest["samples"][split]}
    cameras = []
    for pair in pairs:
        row = rows[pair["base_sample_id"]]
        camera = row["camera"]
        cameras.append(
            NHTRenderCamera(
                camera_id=row["base_sample_id"],
                width=camera["width"],
                height=camera["height"],
                intrinsics=tuple(camera["intrinsics"]),
                camera_to_scene=RigidTransform.from_matrix(
                    np.asarray(row["camera_to_nht_scene"]).reshape(4, 4)
                ),
            )
        )
    return NHTRenderCommandRequest(
        scene_path=scene_path,
        output_directory=directory / "nht",
        arbitrary_cameras=NHTRenderRequest(cameras=tuple(cameras)),
        arbitrary_request_path=directory / "cameras.json",
        executable=executable,
        without_source_images=scene["without_source_images"],
    ), renderer


def render_depth(base: dict[str, Any], label: str, directory: Path) -> Path:
    if not os.environ.get("TENNIS_RUN_ID"):
        raise RuntimeError("Run A0 depth rendering through the shared training queue")
    command, renderer = depth_request(base, label, directory)
    directory.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    result = NHTRenderClient().render(command)
    path = directory / "depth-receipt.json"
    write_json(
        path,
        {
            "schema": DEPTH_RECEIPT_SCHEMA,
            "run_id": os.environ["TENNIS_RUN_ID"],
            "label": label,
            "view_manifest_sha256": base["manifest"]["sha256"],
            "launcher_sha256": renderer["launcher_sha256"],
            "argv": command.argv(),
            "cameras": reference(directory / "cameras.json"),
            "wall_s": perf_counter() - started,
            "views": [
                {
                    "base_sample_id": item.camera_id,
                    "depth": reference(item.depth_path),
                    "alpha": reference(item.alpha_path),
                }
                for item in result.records
            ],
            "output_bytes": sum(
                p.stat().st_size
                for p in command.output_directory.rglob("*")
                if p.is_file()
            ),
        },
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "render"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--base-sha256")
    parser.add_argument("--plan-sha256")
    args = parser.parse_args()
    plan_path = args.plan.resolve()
    if args.operation == "prepare":
        base_ref = {"path": str(args.base.resolve()), "sha256": args.base_sha256}
        base = read_json(checked_path(base_ref), PLAN_SCHEMA)
        command, _ = depth_request(base, "qa", plan_path.parent / "nht-qa")
        write_json(
            plan_path,
            {
                "schema": DEPTH_PLAN_SCHEMA,
                "base": base_ref,
                "launcher": reference(Path(__file__)),
                "argv": command.argv(),
                "ids": list(command.expected_camera_ids),
            },
        )
        print(f"{sha256(plan_path)}  {plan_path}")
    else:
        check_file(plan_path, args.plan_sha256)
        plan = read_json(plan_path, DEPTH_PLAN_SCHEMA)
        checked_path(plan["launcher"])
        base = read_json(checked_path(plan["base"]), PLAN_SCHEMA)
        directory = plan_path.parent / "nht-qa"
        command, _ = depth_request(base, "qa", directory)
        if plan["argv"] != list(command.argv()) or plan["ids"] != list(
            command.expected_camera_ids
        ):
            raise ValueError("The A0 depth request changed after preflight")
        print(render_depth(base, "qa", directory))


if __name__ == "__main__":
    main()
