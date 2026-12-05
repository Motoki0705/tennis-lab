"""Summarize the W2 transmittance over the frozen target-court footprint."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from adapter import camera_rays, court_plane_depth
from frozen_views import FrozenViews
from prepare_inputs import VIEW_SHA
from shards import RECEIPT_SCHEMA
from smoke import DISTANCE_BINS_M, _measure_attenuation

from src.synthetic_data_generation.dataset.court.scale.publication import read_json
from src.synthetic_data_generation.dataset.court.scale.quality import roi_mask
from src.utils.io import save_json_atomic

STRENGTH_SCHEMA = "court_weather_sun_w2_strength_shard_v1"
LEVELS = ("weak", "medium")
EFFECTS = ("rain", "fog")
METRICS = ("attenuation_p50", "attenuation_p95", "coverage_02", "coverage_10")


def court_strength(
    transmittance: np.ndarray,
    view: dict[str, Any],
    record: dict[str, Any],
    geometry: dict[str, Any],
) -> dict[str, Any]:
    width, height = view["width"], view["height"]
    if (
        transmittance.shape != (height, width)
        or not np.isfinite(transmittance).all()
        or np.any((transmittance < 0) | (transmittance > 1))
    ):
        raise ValueError(
            "Expected finite native-raster weather transmittance in [0, 1]"
        )
    scale = float(geometry["nht_scene_units_per_metre"])
    transform = np.asarray(geometry["court_transforms"]["court-000"]).reshape(4, 4)
    pose = np.asarray(view["camera_to_nht_scene"]).reshape(4, 4)
    rays = camera_rays(width, height, np.asarray(view["K"]).reshape(3, 3))
    near, far = float(view["near"]), float(view["far"])
    depth = court_plane_depth(rays, pose, transform, near, far)
    distance = (depth * np.linalg.norm(rays, axis=-1) / scale).astype(np.float32)
    target = {**record, "target_court": {"binding": {"court_instance_id": "court-000"}}}
    return _measure_attenuation(transmittance, distance, roi_mask(target, near / scale))


def summarize_strength(
    expected: dict[str, dict[str, Any]], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    actual = {row["base_sample_id"]: row for row in rows}
    if len(actual) != len(rows) or set(actual) != set(expected):
        raise ValueError(
            "Strength records must cover each frozen edited view exactly once"
        )
    if any(row["weather"] != expected[key] for key, row in actual.items()):
        raise ValueError("Strength records change the frozen weather assignment")

    groups = {}
    for effect in EFFECTS:
        for level in LEVELS:
            views = [
                row["attenuation"]
                for row in rows
                if (row["weather"]["kind"], row["weather"]["strength"])
                == (effect, level)
            ]
            bins = []
            for index in range(len(DISTANCE_BINS_M) - 1):
                measurements = [view["distance_bins"][index] for view in views]
                received = [row for row in measurements if row["pixels"]]
                values = {}
                for metric in METRICS:
                    if received:
                        points = np.asarray(
                            [row[metric] for row in received], dtype=float
                        )
                        if not np.isfinite(points).all() or np.any(
                            (points < 0) | (points > 1)
                        ):
                            raise ValueError("Invalid attenuation statistic")
                        values[metric] = np.percentile(points, [10, 50, 90]).tolist()
                    else:
                        values[metric] = None
                bins.append(
                    {
                        "min_distance_m": DISTANCE_BINS_M[index],
                        "max_distance_m": (
                            DISTANCE_BINS_M[index + 1]
                            if index + 1 < len(DISTANCE_BINS_M) - 1
                            else None
                        ),
                        "views": len(received),
                        "pixels": sum(row["pixels"] for row in received),
                        "view_p10_p50_p90": values,
                    }
                )
            groups[f"{effect}-{level}"] = {
                "views": len(views),
                "court_without_plane_pixels": sum(
                    view["court_without_proxy_pixels"] for view in views
                ),
                "distance_bins": bins,
            }
    return groups


def collect_strength(frozen: FrozenViews, shard_root: Path) -> dict[str, Any]:
    expected = {
        row["base_sample_id"]: row["edit"]["weather"]
        for row in frozen.rows("train")
        if row["edit"] is not None
    }
    if len(expected) != 1024:
        raise ValueError("Expected 1,024 W2 training edits")
    rows = []
    for path in sorted(shard_root.glob("[0-9][0-9][0-9][0-9]/w2-strength.json")):
        sidecar = read_json(path)
        receipt = read_json(path.with_name("receipt.json"))
        cohort = sidecar["views"]
        if (
            sidecar["schema"] != STRENGTH_SCHEMA
            or sidecar["view_manifest_sha256"] != frozen.sha
            or receipt["schema"] != RECEIPT_SCHEMA
            or receipt["condition"] != "W2"
            or sidecar["settings_sha256"] != receipt["settings_sha256"]
            or sidecar["checkpoint_sha256"] != receipt["checkpoint_sha256"]
            or [row["base_sample_id"] for row in cohort] != receipt["base_sample_ids"]
            or any(
                row["jpeg_sha256"] != receipt["jpeg_sha256"][row["base_sample_id"]]
                for row in cohort
            )
        ):
            raise ValueError(
                f"Strength records disagree with their committed W2 shard: {path}"
            )
        rows.extend(cohort)
    groups = summarize_strength(expected, rows)
    if any(group["views"] != 256 for group in groups.values()):
        raise ValueError("Expected 256 frozen views per effect and strength")
    return {
        "schema": "court_weather_sun_w2_strength_summary_v1",
        "view_manifest_sha256": frozen.sha,
        "role": "train",
        "court": "court-000",
        "n_views": len(rows),
        "groups": groups,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    views = FrozenViews.read(args.inputs, VIEW_SHA)
    if args.output.resolve().is_relative_to(views.root):
        raise ValueError("Keep strength reports outside the frozen inputs")
    report = collect_strength(views, args.shards)
    save_json_atomic(report, args.output)


if __name__ == "__main__":
    main()
