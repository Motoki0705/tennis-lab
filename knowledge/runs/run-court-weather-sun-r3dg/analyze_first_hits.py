"""Measure the ray distance and individual opacity of B00's recorded first hits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from production_jobs import sha
from qualify_direct_sun import GROUPS, caster_groups

PERCENTILES = (0.1, 0.5, 0.9)


def inverse_axes(
    quaternion: NDArray[np.float64], scale: NDArray[np.float64]
) -> NDArray[np.float64]:
    w, x, y, z = (quaternion / np.linalg.norm(quaternion, axis=1, keepdims=True)).T
    columns = np.stack(
        (1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
         2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
         2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)),
        axis=1,
    )
    return columns.reshape(-1, 3, 3) / scale[:, None, :]


def first_hit_geometry(
    origin: NDArray[np.float64], direction: NDArray[np.float64],
    center: NDArray[np.float64], axes: NDArray[np.float64], opacity: NDArray[np.float32],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    delta = np.einsum("ij,ijk->ik", center - origin, axes)
    ray = np.einsum("j,ijk->ik", direction, axes)
    distance = np.sum(delta * ray, axis=1) / np.sum(ray**2, axis=1)
    power = -0.5 * np.sum((delta - distance[:, None] * ray)**2, axis=1)
    return distance, opacity * np.exp(power)


def quantiles(values: NDArray[Any]) -> list[float]:
    return np.quantile(values, PERCENTILES).tolist() if values.size else []


def analyze(request: Path, checkpoint: Path, trace_dir: Path) -> dict[str, Any]:
    payload = json.loads(request.read_text())
    trace_path = trace_dir / "direct-sun-trace.npz"
    receipt = json.loads((trace_dir / "direct-sun-trace.json").read_text())
    if (receipt["request_sha256"], receipt["checkpoint_sha256"], receipt["trace_sha256"]) != (
        sha(request), sha(checkpoint), sha(trace_path)
    ):
        raise ValueError("First-hit evidence must match the recorded request and geometry")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if state["stage"] != "geometry" or state["step"] != 30_000 or state["frozen_sha256"] != receipt["frozen_sha256"]:
        raise ValueError("Expected the completed B00 geometry")
    _, means, normals, _, _, log_scale, rotation, _ = state["gaussians"][:8]
    matrix = np.asarray(payload["receiver_plan"]["nht_from_reference_court"])
    metre = payload["units_per_metre"]
    lights = {row["light_id"]: row["light"] for row in payload["render"]}
    per_light = []
    with np.load(trace_path, allow_pickle=False) as trace:
        ids, court_centers = trace["gaussian_id"], trace["center_m"]
        groups = caster_groups(court_centers, payload["receiver_plan"])
        opacity, sigma, weight = trace["opacity"], trace["sigma_max_m"], trace["max_pixel_weight"]
        centers = means[ids].detach().numpy().astype(np.float64)
        facing = normals[ids].detach().numpy().astype(np.float64)
        quaternions = rotation[ids].detach().numpy().astype(np.float64)
        axes = inverse_axes(quaternions, np.exp(log_scale[ids].detach().numpy().astype(np.float64)))
        np.testing.assert_allclose(centers, court_centers @ matrix[:3, :3].T + matrix[:3, 3], atol=1e-6, rtol=0)
        occurrences = np.zeros(len(ids), dtype=np.int64)
        for index, light in enumerate(receipt["lights"]):
            hits = trace[f"first_hit_{index}"]
            valid = hits >= 0
            indices = np.searchsorted(ids, hits[valid])
            if np.any(indices >= len(ids)) or not np.array_equal(ids[indices], hits[valid]):
                raise ValueError("Missing first-hit Gaussian")
            occurrences += np.bincount(indices, minlength=len(ids))
            direction = np.asarray(lights[light["light_id"]]["direction_to_sun_in_nht_scene"])
            origins = trace[f"floor_xy_m_{index}"][valid] @ matrix[:3, :2].T + matrix[:3, 3]
            origins += metre * payload["ray_bias_m"] * direction
            distance, alpha = first_hit_geometry(origins, direction, centers[indices], axes[indices], opacity[indices])
            if (not np.isfinite(alpha).all() or np.any(distance < metre * payload["ray_near_m"] - 1e-5)
                    or np.any(facing[indices] @ direction > 1e-7)):
                raise ValueError("CPU first hits disagree with ray distances or facing normals")
            per_light.append({
                "light_id": light["light_id"],
                **{
                    GROUPS[label]: {
                        "peak_distance_m_p10_p50_p90": quantiles(distance[groups[indices] == label] / metre),
                        "fraction_with_individual_alpha_gt_0_1": float(np.mean(alpha[groups[indices] == label] > 0.1)),
                    }
                    for label in (3, 4) if np.any(groups[indices] == label)
                },
            })
        return {
            "per_light": per_light,
            "groups": {
                name: {
                    "unique_first_hit_gaussians": int(np.count_nonzero(groups == label)),
                    "first_hit_occurrences": int(occurrences[groups == label].sum()),
                    "center_height_m_p10_p50_p90": quantiles(court_centers[groups == label, 2]),
                    "maximum_sigma_m_p10_p50_p90": quantiles(sigma[groups == label]),
                    "opacity_p10_p50_p90": quantiles(opacity[groups == label]),
                    "capture_max_pixel_weight_p10_p50_p90": quantiles(weight[groups == label]),
                    "positive_capture_contribution": int(np.count_nonzero(weight[groups == label] > 0)),
                }
                for label, name in enumerate(GROUPS)
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "checkpoint", "trace-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.request, args.checkpoint, args.trace_dir)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
