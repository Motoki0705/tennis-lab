"""Read frozen checkpoints or assemble the measured geometry RGB comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compare_b00_geometries import GEOMETRY_SHA256, geometry_statistics, read_geometry
from compare_sun_receivers import EXPECTED_REQUEST
from PIL import Image, ImageDraw
from production_jobs import sha


def summarize_history(vendor, output):
    run = Path(__file__).resolve().parent
    early = json.loads((run / "tnt-geometry-evidence.json").read_text())
    production = json.loads((run / "production-v2-evidence.json").read_text())
    probe = vendor / "b00-tnt-geometry-3000-v1"
    full = vendor / "b00-production-tnt-v2"
    request_path = vendor / "requests/b00-production-v1.json"
    if sha(request_path) != EXPECTED_REQUEST:
        raise ValueError("Expected the frozen B00 production request")
    plan = json.loads(request_path.read_text())["receiver_plan"]
    segments = [
        row for row in production["queue_runs"] if row["name"].startswith("geometry-")
    ]
    checkpoints = [
        (probe / r["name"], r["step"], r["gaussians"], r["sha256"])
        for r in early["checkpoints"]
    ]
    checkpoints.extend(
        (
            full / r["name"] / r["terminal_checkpoint"]["name"],
            r["last_step"],
            r["gaussians"],
            r["terminal_checkpoint"]["sha256"],
        )
        for r in segments
    )
    if [row[1] for row in checkpoints] != [
        *range(500, 3001, 500),
        *range(6000, 30_001, 3000),
    ]:
        raise ValueError(
            "Expected all six early and nine production geometry snapshots"
        )
    rows = []
    for path, step, gaussians, expected in checkpoints:
        if sha(path) != expected:
            raise ValueError(f"Checkpoint digest mismatch at step {step}")
        geometry = read_geometry(path, "S2")
        _, stats = geometry_statistics(
            geometry.xyz, geometry.opacity_logits.sigmoid(), plan
        )
        if stats["gaussians"] != gaussians:
            raise ValueError(f"Checkpoint Gaussian count differs at step {step}")
        rows.append(
            {"step": step, "sha256": expected, "bytes": path.stat().st_size, **stats}
        )
        print(step, stats, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "schema": "court_weather_sun_s2_airborne_history_v1",
                "request_sha256": EXPECTED_REQUEST,
                "last_density_update": production["density"]["last_density_update"],
                "geometry_queue_seconds": early["terminal_receipt"][
                    "queue_elapsed_seconds"
                ]
                + sum(r["queue_seconds"] for r in segments),
                "geometry_compute_wall_seconds": early["geometry_metrics"][
                    "wall_seconds"
                ]
                + sum(r["wall_seconds"] for r in segments),
                "snapshots": rows,
            },
            indent=2,
        )
        + "\n"
    )


def plot_geometries(measured, output):
    receipt = json.loads((measured / "geometry-comparison.json").read_text())
    if (
        receipt["request_sha256"] != EXPECTED_REQUEST
        or len(receipt["calibration_ids"]) != 4
    ):
        raise ValueError("The comparison does not pin the four common B00 cameras")
    views = [f"calibration-{i + 1}" for i in range(4)] + ["nadir"]
    labels = [f"Calibration {i + 1}" for i in range(4)] + ["Nadir"]
    tile_w, tile_h, x0, y0 = 250, 164, 54, 56
    figure = Image.new(
        "RGB", (x0 + len(views) * tile_w + 14, y0 + 3 * tile_h + 8), "#f2f3f5"
    )
    draw = ImageDraw.Draw(figure)
    draw.text((14, 10), "B00 geometry before relighting", fill="#142538")
    for col, label in enumerate(labels):
        draw.text(
            (x0 + col * tile_w + tile_w // 2, y0 - 17),
            label,
            fill="#142538",
            anchor="mm",
        )
    for row, method in enumerate(GEOMETRY_SHA256):
        draw.text(
            (15, y0 + row * tile_h + tile_h // 2), method, fill="#142538", anchor="lm"
        )
        for col, view in enumerate(views):
            path = measured / f"{method}-{view}.png"
            if sha(path) != receipt["rgb_sha256"][path.name]:
                raise ValueError(f"RGB digest mismatch for {path.name}")
            with Image.open(path) as file:
                image = file.convert("RGB")
                image.thumbnail((tile_w - 8, tile_h - 8), Image.Resampling.LANCZOS)
            figure.paste(
                image,
                (
                    x0 + col * tile_w + (tile_w - image.width) // 2,
                    y0 + row * tile_h + (tile_h - image.height) // 2,
                ),
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.quantize(colors=256).save(output, optimize=True)
    if output.stat().st_size > 512 * 1024:
        raise ValueError("The RGB comparison exceeds the knowledge figure limit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--vendor",
        type=Path,
        help="Audit the S2 checkpoint history under this vendor directory",
    )
    mode.add_argument(
        "--measured", type=Path, help="Plot the three measured geometry RGB outputs"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.vendor:
        summarize_history(args.vendor, args.output)
    else:
        plot_geometries(args.measured, args.output)
