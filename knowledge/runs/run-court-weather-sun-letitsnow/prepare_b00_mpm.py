"""Stage the B00 late-tick diagnostic at the production emission rates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from prepare_inputs import COURT_TO_Y_UP, VIEW_SHA, read_pin

from src.synthetic_data_generation.dataset.court.assets import file_sha256
from src.utils.io import save_json_atomic

POINTS_SHA = "5eaf6f465820576632e838cb49b09958034101f8c380dd458d6b36bfa843a17e"
LATE_TICK = 250
FRAMES = 9


def b00_domain(plan: dict[str, Any]) -> dict[str, Any]:
    if (
        plan["schema"] != "w2_b00_tsdf_plan_v1"
        or plan["view_manifest_sha256"] != VIEW_SHA
    ):
        raise ValueError("Expected the TSDF plan for the frozen B00 weather box")
    scale = float(plan["nht_scene_units_per_metre"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid B00 scene scale")
    basis = np.asarray(plan["nht_from_court"]).reshape(4, 4)
    rotation = COURT_TO_Y_UP @ (basis[:3, :3] / scale).T
    shift = -rotation @ basis[:3, 3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-7):
        raise ValueError("Invalid B00 court rotation")
    a, b = np.asarray([plan["minimum_m"], plan["maximum_m"]])
    if not np.isclose(a[2], 0.0, atol=1e-9) or not np.all(a < b):
        raise ValueError("Expected the shared box above the accepted court floor")
    limits = np.array([[a[0], 0, -b[1]], [b[0], b[2], -a[1]]]) * scale
    return {
        "schema": "fixed_weather_domain_v1",
        "court": "court-000",
        "ground_R": rotation.tolist(),
        "ground_T": shift.tolist(),
        "nht_scene_units_per_metre": scale,
        "bounds_in_ground": limits.tolist(),
    }


def prepare(
    plan: Path, mesh_dir: Path, points: Path, vendor: Path, output: Path
) -> None:
    receipt = json.loads((mesh_dir / "receipt.json").read_text())
    if (
        receipt["schema"] != "w2_b00_tsdf_result_v1"
        or receipt["mesh_path"] != "fuse_post.ply"
    ):
        raise ValueError("Expected the post-processed common B00 mesh")
    plan_path = read_pin(plan, receipt["plan_sha256"])
    domain = b00_domain(json.loads(plan_path.read_text()))
    mesh = read_pin(mesh_dir / "fuse_post.ply", receipt["mesh_sha256"])
    points = read_pin(points, POINTS_SHA)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=".b00-mpm-") as temporary:
        stage = Path(temporary) / "stage"
        stage.mkdir()
        save_json_atomic(domain, stage / "domain.json")
        for effect, emissions in (("rain", 1000), ("fog", 5000)):
            config = json.loads((vendor / "configs" / f"{effect}.json").read_text())
            physics = config["simulation"]
            if (
                config["effect"] != effect
                or physics["num_particles_per_emission"] != emissions
                or physics["emission_interval"] != 2
                or physics["num_simulation_steps"] != 500
            ):
                raise ValueError(
                    f"The pinned {effect} production emission recipe changed"
                )
            physics["num_simulation_steps"] = LATE_TICK + FRAMES
            save_json_atomic(config, stage / f"{effect}.json")
        (stage / "points.ply").symlink_to(points)
        (stage / "mesh.ply").symlink_to(mesh)
        save_json_atomic(
            {
                "schema": "w2_b00_late_fixture_v1",
                "clip_start": LATE_TICK,
                "frames": FRAMES,
                "tsdf_plan_sha256": receipt["plan_sha256"],
                "proxy_sha256": receipt["mesh_sha256"],
                "points_sha256": POINTS_SHA,
                "domain_sha256": file_sha256(stage / "domain.json"),
                "config_sha256": {
                    effect: file_sha256(stage / f"{effect}.json")
                    for effect in ("rain", "fog")
                },
            },
            stage / "source.json",
        )
        stage.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "mesh-dir", "points", "vendor", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.plan, args.mesh_dir, args.points, args.vendor, args.output)


if __name__ == "__main__":
    main()
