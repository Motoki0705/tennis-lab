"""Raycast the existing shared weather mesh for the frozen training edits."""

from __future__ import annotations

import argparse
import resource
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any

import numpy as np
from adapter import MANIFEST_SHA, _read_pin, read_shared_proxy, scene_geometry
from frozen_views import FrozenViews
from proxy import MAX_RSS_BYTES, classify, load_mesh, mesh_intersector, raycast_camera_z
from smoke import GRID_PROXY_SHA

from src.utils.data.image_record_store import file_sha256
from src.utils.io import save_json_atomic

TRAIN_DEPTH_SCHEMA = "court_weather_sun_weather_grid_train_depth_v1"


def edit_rows(views: FrozenViews) -> list[dict[str, Any]]:
    rows = [row for row in views.rows("train") if row["edit"] is not None]
    groups = Counter(
        (row["edit"]["weather"]["kind"], row["edit"]["weather"]["strength"])
        for row in rows
    )
    if groups != {
        (kind, level): 256 for kind in ("rain", "fog") for level in ("weak", "medium")
    }:
        raise ValueError(
            "Expected the frozen 256 IDs in each weather and strength group."
        )
    return rows


def build(
    views: FrozenViews, scene_root: Path, calibration: Path, output: Path
) -> None:
    started = monotonic()
    rows = edit_rows(views)
    if file_sha256(calibration) != GRID_PROXY_SHA:
        raise ValueError("The shared calibration proxy pin changed.")
    scene = scene_geometry(views, scene_root)
    proxy = read_shared_proxy(calibration, views, scene)
    geometry_path = _read_pin(proxy["geometry"], calibration.parent)
    tree, mesh = mesh_intersector(*load_mesh(geometry_path, proxy["mesh_sha256"]))
    output = output.resolve()
    if output.exists() or output.is_relative_to(views.root):
        raise ValueError("Use a new training depth directory outside frozen inputs.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".weather-depth-") as temporary:
        bundle = Path(temporary) / "depth"
        bundle.mkdir()
        records = {}
        for index, row in enumerate(rows, 1):
            camera, key = row["camera"], row["base_sample_id"]
            depth = raycast_camera_z(
                tree,
                camera["width"],
                camera["height"],
                np.asarray(camera["intrinsics"]).reshape(3, 3),
                np.asarray(row["camera_to_nht_scene"]).reshape(4, 4),
                scene["near_z"],
                scene["far_z"],
            )
            path, classes = bundle / (key + ".npy"), bundle / (key + ".classes.npy")
            np.save(path, depth, allow_pickle=False)
            np.save(classes, classify(depth, None), allow_pickle=False)
            records[key] = {
                "path": path.name,
                "sha256": file_sha256(path),
                "classes": {"path": classes.name, "sha256": file_sha256(classes)},
            }
            if index % 128 == 0:
                print(
                    f"Prepared {index}/{len(rows)} frozen edit depth rasters",
                    flush=True,
                )
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        if peak > MAX_RSS_BYTES:
            raise ValueError("Training depth generation exceeded 8 GiB RSS.")
        del mesh
        save_json_atomic(
            {
                "schema": TRAIN_DEPTH_SCHEMA,
                "calibration_proxy_sha256": GRID_PROXY_SHA,
                "geometry_sha256": proxy["mesh_sha256"],
                "view_manifest_sha256": views.sha,
                "near_z": scene["near_z"],
                "far_z": scene["far_z"],
                "peak_host_rss_bytes": peak,
                "wall_seconds": monotonic() - started,
                "views": records,
            },
            bundle / "manifest.json",
        )
        bundle.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "scene-root", "calibration-proxy", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    build(
        FrozenViews.read(args.inputs, MANIFEST_SHA),
        args.scene_root,
        args.calibration_proxy,
        args.output,
    )


if __name__ == "__main__":
    main()
