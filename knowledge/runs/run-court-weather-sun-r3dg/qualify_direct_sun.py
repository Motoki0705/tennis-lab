"""Classify S2's B00 first-hit evidence using the shared direct-sun v2 criteria."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from production_jobs import sha

GROUPS = ("height_at_least_5m", "outside_court", "net_or_post", "near_floor", "above_floor")
POSTS = ("negative_x_post", "positive_x_post")


def caster_groups(centers: NDArray[np.float64], plan: dict[str, Any]) -> NDArray[np.intp]:
    half_extents = np.asarray(plan["playable_half_extent_m"])
    outside = np.linalg.norm(np.maximum(np.abs(centers[:, :2]) - half_extents, 0), axis=1)
    net_end = float(plan["net"]["post_x_m"])
    net_distance = np.hypot(np.maximum(np.abs(centers[:, 0]) - net_end, 0), centers[:, 1])
    return np.select(
        (centers[:, 2] >= 5.0, outside > 0.5, net_distance <= 0.3,
         centers[:, 2] <= plan["ground_alignment_q95_m"]),
        (0, 1, 2, 3),
        default=4,
    )


def light_result(
    light: dict[str, Any], visibility: NDArray[np.float32], hits: NDArray[np.int64],
    ids: NDArray[np.int64], groups: NDArray[np.intp], contribution: NDArray[np.float32],
) -> dict[str, Any]:
    if (not len(visibility) or hits.shape != visibility.shape or not np.isfinite(visibility).all()
            or np.any((visibility < 0) | (visibility > 1 + 2e-6)) or np.any(hits < -1)):
        raise ValueError("Invalid direct-sun floor evidence")
    blocked = visibility < 0.5
    if np.any(hits[~blocked] != -1):
        raise ValueError("First-hit rows must refer to blocked receivers")
    identified = hits[blocked & (hits != -1)]
    at = np.searchsorted(ids, identified)
    if np.any(at == len(ids)) or not np.array_equal(ids[at], identified):
        raise ValueError("A blocked floor point references an unrecorded Gaussian")
    labels = groups[at]
    real = int(np.count_nonzero(labels <= 2))
    fake = len(labels) - real
    unmatched = int(np.count_nonzero(blocked)) - len(labels)
    details = {}
    for index, name in enumerate(GROUPS):
        chosen = labels == index
        unique = np.unique(at[chosen])
        values = contribution[unique]
        details[name] = {
            "floor_points": int(chosen.sum()), "gaussians": len(unique),
            "positive_capture_contribution": int(np.count_nonzero(values > 0)),
            "max_pixel_weight_p10_p50_p90": np.quantile(values, (0.1, 0.5, 0.9)).tolist() if len(values) else [],
            "max_pixel_weight": float(values.max()) if len(values) else None,
        }
    check_posts = light["azimuth_deg"] in (90, 270)
    posts_passed = not check_posts or all(light["shadow_checks"][post] is True for post in POSTS)
    return {
        **light, "floor_roi_points": len(visibility), "blocked_floor_points": int(blocked.sum()),
        "real_blocked_floor_points": real, "fake_blocked_floor_points": fake,
        "unattributed_blocked_floor_points": unmatched,
        "real_blocked_fraction": real / len(visibility), "fake_blocked_fraction": fake / len(visibility),
        "groups": details, "post_gate_applied": check_posts, "post_gate_passed": posts_passed,
        "passed": fake * 20 <= len(visibility) and unmatched == 0 and posts_passed,
    }


def qualify(request_path: Path, trace_dir: Path, checkpoint: Path, fork_commit: str) -> dict[str, Any]:
    request = json.loads(request_path.read_text())
    receipt_path = trace_dir / "direct-sun-trace.json"
    npz_path = trace_dir / "direct-sun-trace.npz"
    receipt = json.loads(receipt_path.read_text())
    if (receipt["schema"] != "r3dg_direct_sun_trace_v2" or request["profile"] != "production"
            or receipt["fork_commit"] != fork_commit or receipt["request_sha256"] != sha(request_path)
            or receipt["receiver_plan_sha256"] != request["receiver_plan_sha256"]
            or receipt["checkpoint_sha256"] != sha(checkpoint) or receipt["trace_sha256"] != sha(npz_path)
            or receipt["capture_ids"] != request["train_ids"]):
        raise ValueError("Direct-sun trace hashes must match the production request and checkpoint")
    trace_metrics = json.loads((trace_dir / "direct-sun-trace-metrics.json").read_text())
    if (trace_metrics["stage"] != "direct-sun-trace" or trace_metrics["receipt_sha256"] != sha(receipt_path)
            or trace_metrics["trace_sha256"] != receipt["trace_sha256"]):
        raise ValueError("Completed direct-sun trace metrics are required")
    lights = receipt["lights"]
    chosen = [r for r in request["render"] if r["camera"]["base_sample_id"] in request["direct_sun_ids"]]
    if (len(lights) != 8 or len(chosen) != 8
            or {(r["light"]["azimuth_deg"], r["light"]["elevation_deg"]) for r in chosen}
            != {(a, e) for a in (0, 90, 180, 270) for e in (45, 75)}):
        raise ValueError("Direct-sun v2 requires the eight frozen lighting conditions")
    for light, row in zip(lights, chosen, strict=True):
        if (light["light_id"], light["base_sample_id"], light["azimuth_deg"], light["elevation_deg"]) != (
            row["light_id"], row["camera"]["base_sample_id"], row["light"]["azimuth_deg"], row["light"]["elevation_deg"],
        ):
            raise ValueError("Direct-sun trace lighting differs from the frozen assignments")

    with np.load(npz_path, allow_pickle=False) as arrays:
        ids, centers = arrays["gaussian_id"], arrays["center_m"]
        contribution, view = arrays["max_pixel_weight"], arrays["max_capture_index"]
        if (ids.ndim != 1 or ids.dtype != np.int64 or np.any(np.diff(ids) <= 0)
                or np.any((ids < 0) | (ids >= receipt["gaussians"]))
                or centers.shape != (len(ids), 3) or not np.isfinite(centers).all()
                or contribution.shape != ids.shape or not np.isfinite(contribution).all()
                or np.any((contribution < 0) | (contribution > 1)) or view.shape != ids.shape
                or np.any((view < -1) | (view >= len(receipt["capture_ids"])))
                or np.any((contribution == 0) != (view == -1))):
            raise ValueError("Invalid caster location or capture contribution evidence")
        groups = caster_groups(centers, request["receiver_plan"])
        by_light = [
            light_result(light, arrays[f"visibility_{i}"], arrays[f"first_hit_{i}"], ids, groups, contribution)
            for i, light in enumerate(lights)
        ]
    return {
        "schema": "r3dg_direct_sun_v2", "passed": all(row["passed"] for row in by_light),
        **{key: request[key] for key in ("scene_sha256", "lighting_sha256", "view_sha256", "receiver_plan_sha256")},
        **{key: receipt[key] for key in ("fork_commit", "checkpoint_sha256", "frozen_sha256", "trace_sha256")},
        "trace_receipt_sha256": sha(receipt_path), "first_hit_direction": "solar_center",
        "caster_gaussians": receipt["caster_gaussians"], "lights": by_light,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("request", "trace-dir", "checkpoint", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    pins = json.loads(Path(__file__).with_name("vendor.json").read_text())
    result = qualify(args.request, args.trace_dir, args.checkpoint, pins["direct_sun_v2"]["commit"])
    pending = args.output.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(args.output)
    print(json.dumps({"passed": result["passed"], "path": str(args.output), "sha256": sha(args.output)}))


if __name__ == "__main__":
    main()
