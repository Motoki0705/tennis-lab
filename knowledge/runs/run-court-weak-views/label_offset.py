"""Measure how far the synthetic court labels lie from the painted lines.

Every image that sees a service-line point from close by is resampled onto the court
plane around that point's label. The mean over many views shows the painted lines; the
distance from the label to their centres is the label error on the court.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.synthetic_data_generation.dataset.court.sample_store import open_court_store
from src.utils.io import write_json_atomic

HALF_M, SIZE = 0.5, 200  # patch half-width and pixels: 5 mm per pixel
NEAR_M = 9.0
SERVICE_POINTS = range(8, 14)  # the only points most views see from this close


def patches(
    job: tuple[str, list[dict[str, Any]]],
) -> tuple[str, dict[tuple[str, int], Any]]:
    scene, rows = job
    cv2.setNumThreads(1)
    stores: dict[str, Any] = {}
    seen = defaultdict(list)
    for row in rows:
        store = stores.setdefault(row["store"], open_court_store(Path(row["store"])))
        record = store.record(row["index"])
        binding = record["target_court"]["binding"]
        court = binding["court_instance_id"]
        (projection,) = (
            p for p in record["projection"]["courts"] if p["court_instance_id"] == court
        )
        scene_from_court = np.asarray(binding["scene_from_court"]).reshape(4, 4)
        camera = record["camera"]
        camera_from_scene = np.linalg.inv(
            np.asarray(camera["camera_to_scene"]).reshape(4, 4)
        )
        image_from_court = (
            np.asarray(camera["intrinsics"]).reshape(3, 3)
            @ (camera_from_scene @ scene_from_court)[:3][:, [0, 1, 3]]
        )
        image = None
        for item in projection["classes"]:
            point = item["points"][0]
            if (
                point["physical_index"] not in SERVICE_POINTS
                or point["renderer_visible"] is not True
                or point["camera_depth_m"] > NEAR_M
            ):
                continue
            x, y, z, _ = np.linalg.inv(scene_from_court) @ [*point["scene_xyz_m"], 1.0]
            if abs(z) > 0.05:
                raise ValueError("A court label is not on the court plane.")
            if image is None:
                image = store.rgb(row["index"]).astype(np.float32).mean(2)
            step = 2 * HALF_M / SIZE
            court_from_patch = np.array(
                [[step, 0, x - HALF_M], [0, step, y - HALF_M], [0, 0, 1]]
            )
            patch = cv2.warpPerspective(
                image, image_from_court @ court_from_patch, (SIZE, SIZE),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            )  # fmt: skip
            seen[court, point["physical_index"]].append(
                (patch - patch.mean()) / (patch.std() + 1e-3)
            )
    return scene, {k: (np.mean(v, 0), len(v)) for k, v in seen.items()}


def line_position(profile: np.ndarray) -> float:
    """Centre of the brightest line in a profile, in metres from the label."""
    smooth = np.convolve(profile, np.ones(9) / 9, mode="same")
    peak = int(np.argmax(smooth[10:-10])) + 10
    window = slice(max(0, peak - 12), peak + 13)
    weight = np.clip(profile[window] - np.median(profile), 0, None)
    position = (np.arange(len(profile))[window] * weight).sum() / weight.sum()
    return float((position + 0.5) * 2 * HALF_M / SIZE - HALF_M)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-scene", type=int, default=1200)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = [r for r in json.loads(args.views.read_text()) if r["distance"] < 14]
    rng = np.random.default_rng(0)
    jobs = []
    for scene in sorted({r["scene"] for r in rows}):
        own = [r for r in rows if r["scene"] == scene]
        jobs.append(
            (scene, [own[i] for i in rng.permutation(len(own))[: args.per_scene]])
        )
    points, tiles = [], []
    with ProcessPoolExecutor(4) as executor:
        for scene, means in executor.map(patches, jobs):
            for (court, index), (mean, count) in sorted(means.items()):
                if count < 20:
                    continue
                # Every service point lies on a line along x and on one along y.
                along_x = line_position(mean.mean(1))
                along_y = line_position(mean.mean(0))
                points.append({
                    "scene": scene, "court": court, "physical_index": index, "views": count,
                    "dx_m": along_y, "dy_m": along_x, "offset_m": float(np.hypot(along_x, along_y)),
                })  # fmt: skip
                grey = np.clip((mean - mean.min()) / np.ptp(mean) * 255, 0, 255)
                tile = cv2.cvtColor(grey.astype(np.uint8), cv2.COLOR_GRAY2BGR)
                centre = SIZE // 2
                cv2.drawMarker(
                    tile, (centre, centre), (0, 200, 255), cv2.MARKER_CROSS, 24, 1
                )
                found = tuple(
                    int((v + HALF_M) / (2 * HALF_M) * SIZE) for v in (along_y, along_x)
                )
                cv2.circle(tile, found, 5, (80, 255, 80), 1)
                text = f"{scene} {court[-1]} p{index} n{count}"
                cv2.putText(tile, text, (4, 14), 0, 0.42, (80, 255, 80), 1)
                tiles.append(tile)
    offsets = [p["offset_m"] for p in points]
    print(
        f"{len(points)} points, median {np.median(offsets):.3f} m, max {max(offsets):.3f} m"
    )
    for p in points:
        print(
            p["scene"],
            p["court"],
            p["physical_index"],
            p["views"],
            f"{p['dx_m']:+.3f} {p['dy_m']:+.3f}",
        )
    write_json_atomic(
        args.output, {"half_width_m": HALF_M, "near_m": NEAR_M, "points": points}
    )
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 8)
    sheet = np.vstack([np.hstack(tiles[i : i + 8]) for i in range(0, len(tiles), 8)])
    cv2.imwrite(str(args.output.with_suffix(".png")), sheet)


if __name__ == "__main__":
    main()
