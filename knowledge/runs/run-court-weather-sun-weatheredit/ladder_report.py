"""Summarize a W1 intensity sweep and plot visibility and rendering costs."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
from typing import Any

from src.synthetic_data_generation.dataset.court.scale.core import digest
from src.synthetic_data_generation.dataset.court.scale.publication import read_json
from src.utils.data.image_record_store import file_sha256
from src.utils.io import save_json_atomic

BIN_LABELS = ("0–5 m", "5–10 m", "10–20 m", "20+ m")


def summarize(calibration: dict[str, Any]) -> dict[str, Any]:
    grid = calibration.get("schema") == "court_weather_sun_w1_grid_qa_v1"
    steps = {}
    for effect, recipes in calibration["candidate_settings"].items():
        for label, recipe in recipes.items():
            all_views = [
                row for row in calibration["views"] if row["candidate"] == label
            ]
            views = [
                row for row in all_views if not grid or row["effect_matches_assignment"]
            ]
            count = 32 if grid else 8
            if (
                len(all_views) != count
                or len({v["base_sample_id"] for v in all_views}) != count
                or len(views) != (16 if grid else 8)
            ):
                raise ValueError(f"Wrong calibration view inventory for {label}.")
            attenuation = []
            for index in range(len(BIN_LABELS)):
                bins = [view["attenuation"]["distance_bins"][index] for view in views]
                valid = [b for b in bins if b["pixels"]]
                attenuation.append(
                    {
                        "views": len(valid),
                        "p50": median(b["attenuation_p50"] for b in valid)
                        if valid
                        else None,
                        "p95": median(b["attenuation_p95"] for b in valid)
                        if valid
                        else None,
                        "coverage_10": median(b["coverage_10"] for b in valid)
                        if valid
                        else None,
                    }
                )
            matched = matched_metrics(views) if grid else None
            if matched is None:
                contrast = []
                for view in views:
                    values = view["color"]["contrast"]
                    base = values["a0"]["contrast"]
                    edited = values["vendor"]["contrast"]
                    if base is not None and base > 1e-6 and edited is not None:
                        contrast.append(edited / base)
                line_contrast = {
                    "p50": median(contrast) if contrast else None,
                    "n": len(contrast),
                }
            else:
                line_contrast = matched["all"]["line_contrast_retention"]
            steps[label] = {
                "effect": effect,
                **recipe,
                "views": len(views),
                "attenuation": attenuation,
                "contrast_retention_p50": line_contrast["p50"],
                "contrast_views": line_contrast["n"],
                "anchors": sum(v["geometry"]["a0_anchors"] for v in all_views),
                "paired": sum(v["geometry"]["paired"] for v in all_views),
                "tile_overlaps_max": max(v["tile_overlaps"] for v in all_views),
                "gpu_used_mib_max_sampled": max(v["gpu_used_mib"] for v in all_views),
                "cuda_peak_allocated_bytes": max(
                    v["peak_allocated_bytes"] for v in all_views
                ),
                "cuda_peak_reserved_bytes": max(
                    v["peak_reserved_bytes"] for v in all_views
                ),
                "host_peak_rss_bytes": max(v["host_peak_rss_bytes"] for v in all_views),
                "cuda_ms_p50": median(v["raster_cuda_ms"] for v in all_views),
                "render_compose_ms_p50": 1000
                * median(
                    v["elapsed_seconds"] + v["compose_seconds"] for v in all_views
                ),
                "jpeg_bytes_p50": median(v["jpeg_bytes"] for v in all_views),
            }
            if matched is not None:
                steps[label].update(
                    {
                        "qa": calibration["gates"][label],
                        "qa_jpegs_sha256": digest(
                            {v["base_sample_id"]: v["jpeg_sha256"] for v in all_views}
                        ),
                        "qa_render_wall_seconds": sum(
                            v["elapsed_seconds"] + v["compose_seconds"]
                            for v in all_views
                        ),
                        "calibration_matched": matched,
                    }
                )
    return {
        "view_manifest_sha256": calibration["view_manifest_sha256"],
        "qa_anchors_sha256": calibration["qa_anchors_sha256"],
        "geometry_rule": calibration["geometry_rule"],
        "proxy": calibration["proxy"],
        "strength_status": calibration["strength_status"],
        "bin_labels": list(BIN_LABELS),
        "steps": steps,
        "forecast": calibration["forecast"],
    }


def matched_metrics(views: list[dict[str, Any]]) -> dict[str, Any]:
    fields = (
        ("court", "coverage_10"),
        ("line", "coverage_10"),
        ("surface_contrast", "retention"),
        ("line_contrast", "retention"),
    )
    summary = {}
    for level, count in (("all", 16), ("weak", 8), ("medium", 8)):
        group = [
            view["weather_metrics"]
            for view in views
            if level == "all" or view["assigned_strength"] == level
        ]
        if len(group) != count:
            raise ValueError(f"Expected {count} assigned views for {level}.")
        row = {}
        for region, field in fields:
            values = [v[region][field] for v in group if v[region][field] is not None]
            row[region + "_" + field] = {
                "n": len(values),
                "p50": median(values) if values else None,
            }
        summary[level] = row
    return summary


def record_caches(summary: dict[str, Any], cache: Path, calibration_sha: str) -> None:
    summary["calibration_sha256"] = calibration_sha
    for name, step in summary["steps"].items():
        path = cache / name / "manifest.json"
        if not path.exists():
            step["cache_status"] = (
                "pending" if step["qa"]["passed"] else "rejected_by_qa"
            )
            continue
        manifest = read_json(path)
        if (
            not step["qa"]["passed"]
            or manifest["plan"]["name"] != name
            or manifest["plan"]["calibration_sha256"] != calibration_sha
            or len(manifest["images"]) != 512
        ):
            raise ValueError(f"Unexpected W1 candidate cache manifest for {name}.")
        step["cache_status"] = "cached"
        step["cache_manifest_sha256"] = file_sha256(path)
        step["cache"] = {
            k: manifest[k]
            for k in (
                "wall_seconds",
                "raster_cuda_seconds",
                "jpeg_bytes",
                "job_ids",
                "peaks",
            )
        }


def draw(summary: dict[str, Any], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(11, 7.4), layout="constrained")
    for row, effect in enumerate(("rain", "fog")):
        steps = [step for step in summary["steps"].values() if step["effect"] == effect]
        ticks = [f"{step['count']:,}\nk={step['opacity_factor']:g}" for step in steps]
        x = list(range(len(steps)))
        attenuation, visibility = axes[row]
        for index, label in enumerate(BIN_LABELS):
            (curve,) = attenuation.plot(
                x,
                [s["attenuation"][index]["p50"] for s in steps],
                marker="o",
                label=label,
            )
            attenuation.plot(
                x,
                [s["attenuation"][index]["p95"] for s in steps],
                ls="--",
                alpha=0.55,
                color=curve.get_color(),
            )
        visibility.plot(
            x,
            [s["contrast_retention_p50"] for s in steps],
            "o-",
            label="Line contrast retained",
        )
        visibility.plot(
            x,
            [s["paired"] / s["anchors"] if s["anchors"] else None for s in steps],
            "s-",
            label="A0 intersections recovered",
        )
        attenuation.set(
            title=f"{effect.title()} attenuation",
            ylabel="1 − transmission",
            ylim=(-0.025, 1.025),
        )
        visibility.set(
            title=f"{effect.title()} visibility",
            ylabel="Fraction of A0",
            ylim=(-0.025, None),
        )
        for axis in (attenuation, visibility):
            axis.set_xticks(x, ticks, fontsize=8)
            axis.grid(axis="y", alpha=0.3)
            axis.legend(fontsize=8, loc="best")
    figure.suptitle(
        "B00 W1 calibration · particles and opacity exponent k\n"
        "Attenuation p50 (solid) and p95 (dashed)"
    )
    figure.savefig(output / "ladder.png", dpi=140)
    plt.close(figure)

    figure, (tiles, memory, timing) = plt.subplots(
        1, 3, figsize=(11, 3.7), layout="constrained"
    )
    for effect, color in (("rain", "tab:blue"), ("fog", "tab:orange")):
        steps = [step for step in summary["steps"].values() if step["effect"] == effect]
        counts = [step["count"] for step in steps]
        tiles.plot(
            counts,
            [s["tile_overlaps_max"] for s in steps],
            "o-",
            color=color,
            label=effect.title(),
        )
        memory.plot(
            counts,
            [s["gpu_used_mib_max_sampled"] for s in steps],
            "o-",
            color=color,
            label=f"{effect.title()} GPU",
        )
        memory.plot(
            counts,
            [s["host_peak_rss_bytes"] / 2**20 for s in steps],
            "s--",
            color=color,
            label=f"{effect.title()} vendor RSS",
        )
        timing.plot(
            counts,
            [s["render_compose_ms_p50"] for s in steps],
            "o-",
            color=color,
            label=f"{effect.title()} render + JPEG",
        )
        timing.plot(
            counts,
            [s["cuda_ms_p50"] for s in steps],
            "s--",
            color=color,
            label=f"{effect.title()} CUDA",
        )
    tiles.set(title="Gaussian–tile overlaps", ylabel="Stage maximum", yscale="log")
    memory.set(title="GPU and host memory", ylabel="Stage peak (MiB)", ylim=(0, None))
    timing.set(title="Rendering time", ylabel="Median ms per frame", yscale="log")
    for axis in (tiles, memory, timing):
        axis.set(xscale="log", xlabel="Particles")
        axis.grid(axis="y", alpha=0.3)
        axis.legend(fontsize=8, loc="best")
    figure.suptitle("B00 W1 calibration · rendering costs")
    figure.savefig(output / "ladder-costs.png", dpi=140)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--cache", type=Path, help="Read training cache receipts for the shared grid."
    )
    args = parser.parse_args()
    summary = summarize(read_json(args.calibration))
    if args.cache is not None:
        record_caches(summary, args.cache, file_sha256(args.calibration))
    args.output.mkdir(parents=True, exist_ok=False)
    save_json_atomic(summary, args.output / "ladder-summary.json")
    draw(summary, args.output)


if __name__ == "__main__":
    main()
