"""Check the shared weather proxy against the frozen B00 geometry references."""

from __future__ import annotations

import argparse
import resource
from pathlib import Path
from typing import Any

import numpy as np
from adapter import (
    MANIFEST_SHA,
    _read_pin,
    camera_rays,
    read_proxy_depth,
    read_shared_proxy,
    scene_geometry,
    vendor_view,
)
from frozen_views import IMAGE_SIZE, FrozenViews
from mesh_qa import court_reference, describe_floor_errors, measure, plane_z
from qa_metrics import _read_masks
from smoke import QA_ANCHORS_SHA, diagnostic_floor_z, select_calibration

from src.synthetic_data_generation.dataset.court.scale.publication import read_json
from src.utils.data.image_record_store import file_sha256
from src.utils.io import save_json_atomic

NHT_REFERENCE_SHA = "86f74680f8c65973544c23dd50efcdcf4ab8f1f3b2da6e2714c8358b9379d4ca"
FLOOR_PRECISION_M = 0.0001


def fog_depth_change(
    diagnostic: np.ndarray, shared: np.ndarray, ray_norm: np.ndarray, scale: float
) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    old_hit, new_hit = np.isfinite(diagnostic), np.isfinite(shared)
    paired = old_hit & new_hit
    delta_z = (shared[paired] - diagnostic[paired]) / scale
    delta_range = delta_z * ray_norm[paired]
    return (
        {
            "pixels": int(shared.size),
            "paired": int(paired.sum()),
            "shared_only": int((~old_hit & new_hit).sum()),
            "diagnostic_only": int((old_hit & ~new_hit).sum()),
            "both_miss": int((~old_hit & ~new_hit).sum()),
            "closer": int((delta_z < -FLOOR_PRECISION_M).sum()),
            "farther": int((delta_z > FLOOR_PRECISION_M).sum()),
        },
        delta_z,
        delta_range,
    )


def checked_references(
    anchors_path: Path, references: Path, ids: list[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    anchors = read_json(
        _read_pin({"path": str(anchors_path), "sha256": QA_ANCHORS_SHA})
    )
    ref_path = references / "manifest.json"
    refs = read_json(_read_pin({"path": str(ref_path), "sha256": NHT_REFERENCE_SHA}))
    if (
        anchors["view_manifest_sha256"] != MANIFEST_SHA
        or refs["view_manifest_sha256"] != MANIFEST_SHA
        or [row["base_sample_id"] for row in anchors["views"]] != ids
        or [row["id"] for row in refs["rows"]] != ids
    ):
        raise ValueError("W2 references and masks must cover the same frozen 32 views.")
    return anchors["views"], refs["rows"]


def net_checks(
    z: np.ndarray,
    net: np.ndarray,
    normal: np.ndarray,
    net_roi: np.ndarray,
    ground: np.ndarray,
    rays: np.ndarray,
    pose: np.ndarray,
    geometry: dict[str, Any],
    band: dict[str, Any],
) -> dict[str, Any]:
    scale = geometry["nht_scene_units_per_metre"]
    hit = net_roi & np.isfinite(z)
    ground_in_roi = ground & net_roi
    other = hit & ~ground_in_roi
    direction = rays[other] @ pose[:3, :3].T
    point = pose[:3, 3] + z[other][:, None] * direction
    band_hit: np.ndarray = np.zeros(len(point), dtype=bool)
    for transform in geometry["court_transforms"].values():
        inverse = np.linalg.inv(np.asarray(transform).reshape(4, 4))
        local = point @ inverse[:3, :3].T + inverse[:3, 3]
        band_hit |= ((local >= band["minimum_m"]) & (local <= band["maximum_m"])).all(
            axis=1
        )
    signed = (z[hit] - net[hit]) * abs(normal[hit])
    tolerance = band["maximum_m"][1]
    return {
        **measure(z, net, net_roi, scale),
        "near_sheet": int((abs(signed) <= tolerance).sum()),
        "behind_sheet": int((signed > tolerance).sum()),
        "analytic_floor": int(ground_in_roi.sum()),
        "background_geometry": int((other & (z >= net)).sum()),
        "foreground_geometry": int((other & (z < net)).sum()),
        "miss": int((net_roi & ~hit).sum()),
        "retained_geometry_in_net_band": int(band_hit.sum()),
    }


def measure_candidate(
    z: np.ndarray, nht: np.ndarray, mask: np.ndarray, scale: float, ground: np.ndarray
) -> dict[str, Any]:
    return {
        **measure(z, nht, mask, scale),
        "analytic_floor": int((mask & ground).sum()),
        "above_floor_tsdf": int((mask & np.isfinite(z) & ~ground).sum()),
    }


def qa(args: argparse.Namespace) -> dict[str, Any]:
    views = FrozenViews.read(args.inputs, MANIFEST_SHA)
    geometry = scene_geometry(views, args.scene_root)
    near, far = geometry["near_z"], geometry["far_z"]
    scale = geometry["nht_scene_units_per_metre"]
    transforms = geometry["court_transforms"]
    floor_transform = {"court-000": transforms["court-000"]}
    floor_from_nht = np.linalg.inv(np.asarray(transforms["court-000"]).reshape(4, 4))
    proxy_path = args.proxy_manifest.resolve(strict=True)
    proxy = read_shared_proxy(proxy_path, views, geometry)
    rows = views.calibration()
    ids = [row["base_sample_id"] for row in rows]
    if proxy["views"].keys() != set(ids):
        raise ValueError("The shared calibration export must have all 32 views.")
    anchors, refs = checked_references(args.anchors, args.references, ids)
    raw = []
    floor_errors = []
    raycaster_errors = []
    raycaster_hit_mismatch = 0
    fog_samples: dict[str, tuple[dict[str, int], np.ndarray, np.ndarray]] = {}
    for row, key, anchor, ref in zip(rows, ids, anchors, refs, strict=True):
        masks = _read_masks(args.anchors.parent, anchor)
        path, z = read_proxy_depth(proxy_path, proxy, key, IMAGE_SIZE)
        w2_z = np.load(args.w2_depth / (key + ".npy"), allow_pickle=False)
        if w2_z.shape != z.shape or w2_z.dtype != np.float32 or not (w2_z > 0).all():
            raise ValueError(f"Invalid W2 CPU raycast for frozen view {key}.")
        common_hits = np.isfinite(z) & np.isfinite(w2_z)
        raycaster_errors.append(abs(z[common_hits] - w2_z[common_hits]) / scale)
        raycaster_hit_mismatch += int((np.isfinite(z) != np.isfinite(w2_z)).sum())
        request = vendor_view(row, geometry, path)
        k = np.asarray(request["K"]).reshape(3, 3)
        pose = np.asarray(request["camera_to_scene"]).reshape(4, 4)
        rays = camera_rays(request["width"], request["height"], k)
        with np.load(_read_pin(ref, args.references), allow_pickle=False) as data:
            source, alpha = data["depth"], data["alpha"]
        if source.shape != z.shape or alpha.shape != z.shape:
            raise ValueError(f"Expected the frozen W2 depth raster at {key}.")
        nht = np.where(
            (alpha >= 0.5) & (source >= near) & (source < far), source, np.inf
        )
        plane, net000, _ = court_reference(
            rays, pose, floor_transform, masks, near, far
        )
        floor_roi = np.isfinite(plane) & ~np.isfinite(net000) & ~masks["post_candidate"]
        floor_hit = floor_roi & np.isfinite(z)
        errors = (z[floor_hit] - plane[floor_hit]) / scale
        floor_errors.append(errors)
        _, net, normal = court_reference(rays, pose, transforms, masks, near, far)
        court_pose = floor_from_nht @ pose
        floor_plane = plane_z(court_pose[2, 3], rays @ court_pose[2, :3])
        hit = np.isfinite(z)
        ground = np.zeros_like(hit)
        ground[hit] = abs(z[hit] - floor_plane[hit]) <= FLOOR_PRECISION_M * scale
        counts, delta_z, delta_range = fog_depth_change(
            diagnostic_floor_z(rays, pose, geometry),
            z,
            np.linalg.norm(rays, axis=2),
            scale,
        )
        fog_samples[key] = (counts, delta_z, delta_range)
        raw.append(
            {
                "id": key,
                "effect": row["edit"]["weather"]["kind"],
                "floor": {
                    "pixels": int(floor_roi.sum()),
                    **describe_floor_errors(errors, int(floor_roi.sum())),
                    "off_plane_hits": int((abs(errors) > FLOOR_PRECISION_M).sum()),
                },
                "post_nht_candidate": measure_candidate(
                    z, nht, masks["post_candidate"], scale, ground
                ),
                "fence_nht_candidate": measure_candidate(
                    z, nht, masks["fence_candidate"], scale, ground
                ),
                "net_plane": net_checks(
                    z,
                    net,
                    normal,
                    np.isfinite(net) & ~masks["post_candidate"],
                    ground,
                    rays,
                    pose,
                    geometry,
                    proxy["mesh"]["net_band"],
                ),
                "depth_change": {
                    **counts,
                    "camera_z": describe_floor_errors(delta_z, counts["pixels"]),
                    "ray_range": describe_floor_errors(delta_range, counts["pixels"]),
                },
            }
        )
    floor_pixels = sum(r["floor"]["pixels"] for r in raw)
    errors = np.concatenate(floor_errors)
    candidate_keys = ("post_nht_candidate", "fence_nht_candidate", "net_plane")
    candidates = {}
    for name in candidate_keys:
        totals = {
            key: sum(r[name][key] for r in raw)
            for key, value in raw[0][name].items()
            if type(value) is int
        }
        candidates[name] = {
            **totals,
            "coverage": totals["mesh_hit"] / totals["pixels"],
        }
    fog_views = [r["id"] for r in raw if r["effect"] == "fog"]
    old_ladder = [r["base_sample_id"] for r in select_calibration(rows)]
    if len(fog_views) != 16:
        raise ValueError("Expected 16 fog-assigned calibration views.")
    comparisons = {}
    for name, keys in (("fog_16", fog_views), ("previous_ladder_16", old_ladder)):
        samples = [fog_samples[key] for key in keys]
        totals = {k: sum(s[0][k] for s in samples) for k in samples[0][0]}
        delta_z = np.concatenate([s[1] for s in samples])
        delta_range = np.concatenate([s[2] for s in samples])
        nearer = delta_z < -FLOOR_PRECISION_M
        comparisons[name] = {
            "views": keys,
            **totals,
            "camera_z": describe_floor_errors(delta_z, totals["pixels"]),
            "ray_range": describe_floor_errors(delta_range, totals["pixels"]),
            "shorter_range_px_p50_m": float(np.median(-delta_range[nearer]))
            if nearer.any()
            else None,
            "shorter_range_px_max_m": float(np.max(-delta_range[nearer]))
            if nearer.any()
            else None,
        }
    disagreements = np.concatenate(raycaster_errors)
    return {
        "schema": "b00_shared_weather_proxy_qa_v1",
        "proxy_manifest_sha256": file_sha256(proxy_path),
        "geometry_sha256": proxy["mesh_sha256"],
        "view_manifest_sha256": views.sha,
        "qa_anchors_sha256": QA_ANCHORS_SHA,
        "nht_reference_sha256": NHT_REFERENCE_SHA,
        "floor_precision_m": FLOOR_PRECISION_M,
        "floor": {
            "pixels": floor_pixels,
            **describe_floor_errors(errors, floor_pixels),
            "abs_max_m": float(np.max(np.abs(errors))) if errors.size else None,
            "off_plane_hits": int((abs(errors) > FLOOR_PRECISION_M).sum()),
        },
        **candidates,
        "w2_same_ply": {
            "views": len(rows),
            "coverage_disagreement_pixels": raycaster_hit_mismatch,
            "paired": int(disagreements.size),
            "delta_p95_m": float(np.quantile(disagreements, 0.95)),
            "delta_max_m": float(disagreements.max()),
            "delta_above_0p1mm": int((disagreements > FLOOR_PRECISION_M).sum()),
        },
        "depth_change": comparisons,
        "peak_host_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
        "views": raw,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "inputs",
        "scene-root",
        "anchors",
        "references",
        "proxy-manifest",
        "w2-depth",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a new weather proxy QA report path.")
    save_json_atomic(qa(args), args.output)
    print(args.output)


if __name__ == "__main__":
    main()
