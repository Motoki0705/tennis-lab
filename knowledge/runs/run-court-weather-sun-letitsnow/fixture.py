"""Prepare a deterministic small rain/fog test scene and a 16-tick simulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from prepare_inputs import letterbox_K

from src.synthetic_data_generation.dataset.court.assets import file_sha256


def make(root: Path, vendor: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    (root / "mesh.ply").write_text("""ply
format ascii 1.0
element vertex 8
property float x
property float y
property float z
element face 2
property list uchar int vertex_indices
end_header
-0.6 0 -0.6
0.6 0 -0.6
-0.6 0 0.6
0.6 0 0.6
-0.6 1 -0.6
0.6 1 -0.6
-0.6 1 0.6
0.6 1 0.6
3 0 1 2
3 1 3 2
""")
    points = [
        (x, 0.015, z)
        for x in np.linspace(-0.54, 0.54, 9)
        for z in np.linspace(-0.54, 0.54, 9)
    ]
    with (root / "points.ply").open("w") as file:
        file.write(
            f"ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
        )
        for x, y, z in points:
            file.write(f"{x:.6f} {y:.6f} {z:.6f}\n")
    domain = {
        "schema": "fixed_weather_domain_v1",
        "ground_R": np.eye(3).tolist(),
        "ground_T": [0, 0, 0],
        "bounds_in_ground": [[-0.6, 0, -0.6], [0.6, 1, 0.6]],
    }
    (root / "domain.json").write_text(json.dumps(domain))
    for effect in ("rain", "fog"):
        path = vendor / "configs" / f"{effect}.json"
        config = json.loads(path.read_text())
        config["simulation"].update(
            num_simulation_steps=16, num_particles_per_emission=40
        )
        (root / f"{effect}.json").write_text(json.dumps(config, indent=2) + "\n")
    for width, height in ((352, 240), (720, 480)):
        key = f"{width}x{height}"
        K = np.array([[510.0, 0, 478.22], [0, 530.0, 267.5], [0, 0, 1.0]])
        K, support = letterbox_K(K, (959, 539), (width, height))
        left, top, right, bottom = support
        image = np.zeros((height, width, 3), np.uint8)
        image[top:bottom, left:right] = [45, 102, 65]
        image[height // 2 - 2 : height // 2 + 2] = [210, 220, 220]
        image[top:bottom, width // 3 : width // 3 + 3] = [210, 220, 220]
        paths = {"rgb": root / f"rgb-{key}.npy", "proxy_z": root / f"z-{key}.npy"}
        np.save(paths["rgb"], image, allow_pickle=False)
        np.save(
            paths["proxy_z"],
            np.full((height, width), 2.2, dtype=np.float32),
            allow_pickle=False,
        )
        camera_to_world = np.diag([1.0, -1.0, -1.0, 1.0])
        camera_to_world[:3, 3] = [0.0, 0.5, 1.5]
        row = {
            "id": "court_fixture",
            "K": K.ravel().tolist(),
            "camera_to_nht_scene": camera_to_world.ravel().tolist(),
            "width": width,
            "height": height,
            "near": 0.01,
            "far": 10.0,
            "support": list(support),
            "files": {
                name: {"path": p.name, "sha256": file_sha256(p)}
                for name, p in paths.items()
            },
        }
        (root / f"views-{key}.json").write_text(
            json.dumps({"schema": "fixed_weather_views_v1", "views": [row]})
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    make(args.output, args.vendor)


if __name__ == "__main__":
    main()
