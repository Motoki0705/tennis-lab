"""Compare a B00 TSDF proxy to court planes and public NHT expected Z."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from adapter import camera_rays, scene_geometry
from frozen_views import FrozenViews
from prepare_inputs import SCENE_SHA, VIEW_SHA, read_pin
from qa_anchors import ANCHOR_SCHEMA
from qa_metrics import _read_masks

from src.synthetic_data_generation.dataset.court.assets import file_sha256
from src.utils.io import save_json_atomic
from src.utils.schema.court import HALF_DOUBLES_WIDTH, NET_HEIGHT_CENTER


def plane_z(origin: float, direction: np.ndarray) -> np.ndarray:
    return np.divide(
        -origin,
        direction,
        out=np.full_like(direction, np.inf),
        where=np.abs(direction) > 1e-12,
    )


def measure(
    z: np.ndarray, reference: np.ndarray, pixels: np.ndarray, scale: float
) -> dict[str, Any]:
    hits = pixels & np.isfinite(z) & (z > 0)
    valid = pixels & np.isfinite(reference) & (reference > 0)
    both = hits & valid
    delta = (z[both] - reference[both]) / scale
    return {
        "pixels": int(pixels.sum()),
        "mesh_hit": int(hits.sum()),
        "reference_valid": int(valid.sum()),
        "paired": int(both.sum()),
        "signed_p50_m": float(np.median(delta)) if delta.size else None,
        "abs_p50_m": float(np.median(np.abs(delta))) if delta.size else None,
        "abs_p95_m": float(np.quantile(np.abs(delta), 0.95)) if delta.size else None,
    }


def court_reference(
    rays: np.ndarray,
    pose: np.ndarray,
    transforms: dict[str, Any],
    masks: dict[str, np.ndarray],
    near: float,
    far: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    floor = np.full(rays.shape[:2], np.inf)
    net = np.full_like(floor, np.inf)
    net_direction = np.zeros_like(floor)
    for court, transform in transforms.items():
        local = np.linalg.solve(np.asarray(transform).reshape(4, 4), pose)
        origin = local[:3, 3]
        directions = rays @ local[:3, :3].T
        ground_z = plane_z(origin[2], directions[..., 2])
        ground = masks[court] & (ground_z >= near) & (ground_z < far)
        floor = np.minimum(floor, np.where(ground, ground_z, np.inf))
        depth = plane_z(origin[1], directions[..., 1])
        valid = (near <= depth) & (depth < far)
        depth = np.where(valid, depth, 0)
        # Use the body inside the doubles span. Posts and the top tape have
        # separate geometric support and are excluded from the sheet probe.
        lateral = origin[0] + depth * directions[..., 0]
        height = origin[2] + depth * directions[..., 2]
        valid &= (
            (np.abs(lateral) < HALF_DOUBLES_WIDTH)
            & (height >= 0.12)
            & (height < NET_HEIGHT_CENTER - 0.05)
            & (depth < net)
        )
        net[valid] = depth[valid]
        net_direction[valid] = directions[..., 1][valid]
    return floor, net, net_direction


def read_qa_anchors(path: Path, ids: list[str]) -> list[dict[str, Any]]:
    anchors = json.loads(path.read_text())
    if (
        anchors["schema"] != ANCHOR_SCHEMA
        or anchors["view_manifest_sha256"] != VIEW_SHA
        or [view["base_sample_id"] for view in anchors["views"]] != ids
    ):
        raise ValueError("QA masks must cover the same pinned calibration views")
    return anchors["views"]


def qa(args: argparse.Namespace) -> None:
    views = FrozenViews.read(args.inputs, VIEW_SHA)
    rows = views.calibration()
    ids = [row["base_sample_id"] for row in rows]
    geometry = scene_geometry(views, args.scene_root)
    scale = geometry["nht_scene_units_per_metre"]
    near, far = geometry["near_z"], geometry["far_z"]
    mesh = read_pin(args.mesh, args.mesh_sha256)
    anchors = read_qa_anchors(args.anchors, ids)
    refs = json.loads((args.references / "manifest.json").read_text())
    if (
        refs["schema"] != "w2_mesh_qa_nht_expected_z_v1"
        or refs["view_manifest_sha256"] != VIEW_SHA
        or refs["scene_manifest_sha256"] != SCENE_SHA
        or (refs["near"], refs["far"]) != (near, far)
        or [view["id"] for view in refs["rows"]] != ids
    ):
        raise ValueError("QA references and masks must cover the same pinned 32 views")
    planned = [
        {
            "id": row["base_sample_id"],
            "K": row["camera"]["intrinsics"],
            "width": row["camera"]["width"],
            "height": row["camera"]["height"],
            "camera_to_nht_scene": row["camera_to_nht_scene"],
            "near": near,
            "far": far,
        }
        for row in rows
    ]
    results = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".mesh-qa-") as temporary:
        root = Path(temporary)
        manifest = root / "views.json"
        manifest.write_text(json.dumps({"views": planned}))
        subprocess.run(
            [
                str(args.vendor_python.absolute()),
                str(Path(__file__).with_name("proxy_z.py")),
                "--mesh",
                str(mesh),
                "--views",
                str(manifest),
                "--output",
                str(root / "depth"),
            ],
            check=True,
        )
        for view, anchor, ref in zip(planned, anchors, refs["rows"], strict=True):
            masks = _read_masks(args.anchors.parent, anchor)
            shape = (view["height"], view["width"])
            rays = camera_rays(
                view["width"], view["height"], np.asarray(view["K"]).reshape(3, 3)
            )
            pose = np.asarray(view["camera_to_nht_scene"]).reshape(4, 4)
            floor, net, normal = court_reference(
                rays, pose, geometry["court_transforms"], masks, near, far
            )
            proxy_z = np.load(root / "depth" / f"{view['id']}.npy", allow_pickle=False)
            ref_path = read_pin(args.references / ref["path"], ref["sha256"])
            with np.load(ref_path, allow_pickle=False) as payload:
                source, alpha = payload["depth"], payload["alpha"]
            if proxy_z.shape != shape or source.shape != shape or alpha.shape != shape:
                raise ValueError(f"QA raster changed for {view['id']}")
            nht = np.where(
                (alpha >= 0.5) & (source >= near) & (source < far), source, np.inf
            )
            net_mask = np.isfinite(net) & ~masks["post_candidate"]
            both = net_mask & np.isfinite(proxy_z)
            signed = (proxy_z[both] - net[both]) * np.abs(normal[both])
            near_sheet = np.abs(signed) <= 2 * 0.005 / scale
            net_stats = measure(proxy_z, net, net_mask, scale)
            net_stats.update(
                near_sheet=int(near_sheet.sum()),
                behind_sheet=int((~near_sheet & (signed > 0)).sum()),
            )
            results.append(
                {
                    "id": view["id"],
                    "floor": measure(
                        proxy_z,
                        floor,
                        np.isfinite(floor) & ~net_mask & ~masks["post_candidate"],
                        scale,
                    ),
                    "net_plane": net_stats,
                    "net_nht": measure(proxy_z, nht, net_mask, scale),
                    "post_nht_candidate": measure(
                        proxy_z, nht, masks["post_candidate"], scale
                    ),
                    "fence_nht_candidate": measure(
                        proxy_z, nht, masks["fence_candidate"], scale
                    ),
                }
            )
    save_json_atomic(
        {
            "schema": "w2_b00_mesh_qa_v1",
            "view_manifest_sha256": VIEW_SHA,
            "mesh_sha256": args.mesh_sha256,
            "qa_anchors_sha256": file_sha256(args.anchors),
            "nht_reference_sha256": file_sha256(args.references / "manifest.json"),
            "nht_reference_statistic": "expected_camera_z_alpha_ge_0.5",
            "net_plane_tolerance_m": 2 * 0.005 / scale,
            "views": results,
        },
        args.output,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "inputs",
        "scene-root",
        "mesh",
        "anchors",
        "references",
        "vendor-python",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mesh-sha256", required=True)
    qa(parser.parse_args())


if __name__ == "__main__":
    main()
