"""Publish a per-pass timing table and plots from the verified repeat report."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping
from math import sqrt
from pathlib import Path
from typing import Any

GIB = 1 << 30
ACCURACY = {
    "recall_0_50": "Overall Recall@0.50 (%)",
    "recall_0_75": "Overall Recall@0.75 (%)",
    "small_recall_0_50": "Small-player Recall@0.50 (%)",
}


def write_timing(
    report: Mapping[str, Any], previous: Mapping[str, Any], output: Path
) -> None:
    rows = []
    for name, measurements in report["measurements"].items():
        previous_case = previous["measurements"].get(name, {})
        first, second = measurements["attempts"]
        for trial in (first, second):
            load = trial["load"]
            row = {
                "condition": name,
                "round": trial["round"],
                "order": "forward" if trial["round"] == 1 else "reverse",
                "new_eligibility": load["status"],
                "old_eligibility": load["legacy"]["status"],
                "new_reasons": "|".join(load["reasons"]),
                "old_reasons": "|".join(load["legacy"]["reasons"]),
                "preflight": trial["preflight"]["status"],
                "preflight_wait_seconds": trial["preflight"]["wait_seconds"],
                "measured_cpu_intervals": load["samples"],
                "external_cpu_median_cores": load["median_external_cores"],
                "external_cpu_p95_cores": load["p95_external_cores"],
                "steady_frames": trial["stage_wall"]["samples"],
                **{
                    f"{metric}_p{pct}_ms": trial[metric][f"p{pct}_ms_per_item"]
                    for metric in ("stage_wall", "model_gpu")
                    for pct in (50, 95)
                },
                "nvml_peak_delta_gib": trial["nvml_sampled_peak_delta_bytes"] / GIB,
                "torch_peak_reserved_gib": trial["torch_peak_reserved_bytes"] / GIB,
                "lookahead_source_frames": trial["lookahead_source_frames"],
                "previous_contended_wall_p50_ms": previous_case.get("ms_per_frame"),
                "previous_contended_wall_p95_ms": previous_case.get(
                    "steady_wall_p95_ms"
                ),
                **{
                    f"reverse_minus_forward_{metric}_p{pct}_pct": (
                        (
                            second[metric][f"p{pct}_ms_per_item"]
                            / first[metric][f"p{pct}_ms_per_item"]
                            - 1
                        )
                        * 100
                        if trial["round"] == 2
                        else None
                    )
                    for metric in ("stage_wall", "model_gpu")
                    for pct in (50, 95)
                },
            }
            rows.append(row)
    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_frontiers(report: Mapping[str, Any], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.2), layout="constrained")
    names = sorted(report["measurements"])
    styles = {
        "single-frame": ("#245589", "o"),
        "temporal": ("#b34424", "s"),
        "shared load": ("#777777", "x"),
    }
    for row, metric, label in zip(
        axes,
        ("stage_wall", "model_gpu"),
        ("Eligible wall P50", "CUDA-event model P50"),
        strict=True,
    ):
        ranking = report["rankings"][metric]
        for axis, (key, ylabel) in zip(row, ACCURACY.items(), strict=True):
            for index, name in enumerate(names, 1):
                entry = report["measurements"][name]
                fallback = metric == "stage_wall" and entry[metric] is None
                data = entry["shared_load_wall"] if fallback else entry[metric]
                timing = data["p50_ms"]
                recall = entry["accuracy"][key] * 100
                peak = (
                    max(
                        trial["nvml_sampled_peak_delta_bytes"]
                        for trial in entry["attempts"]
                    )
                    / GIB
                )
                group = (
                    "shared load"
                    if fallback
                    else "single-frame"
                    if "/" in name
                    else "temporal"
                )
                color, marker = styles[group]
                axis.scatter(
                    timing,
                    recall,
                    s=22 + 16 * sqrt(peak),
                    color=color,
                    marker=marker,
                    zorder=2,
                )
                if name in ranking["joint_frontier"] or group != "single-frame":
                    axis.annotate(
                        str(index),
                        (timing, recall),
                        xytext=(3, 2),
                        textcoords="offset points",
                        fontsize=7,
                    )
            frontier = [
                ranking["conditions"][name] for name in ranking["frontiers"][key]
            ]
            axis.step(
                [p["ms_per_frame"] for p in frontier],
                [p[key] * 100 for p in frontier],
                where="post",
                color="#245589",
                linewidth=0.8,
                linestyle="--",
                alpha=0.75,
            )
            axis.set(xscale="log", xlabel=f"{label} (ms/frame)", ylabel=ylabel)
            axis.grid(alpha=0.22)
    fig.suptitle("Meiji 4cam · paired continuous-input repeat · person score ≥0.50")
    legend = [
        Line2D([], [], color=color, marker=marker, linestyle="", label=group)
        for group, (color, marker) in styles.items()
    ]
    axes[0, 0].legend(handles=legend, loc="center right", fontsize=8)
    # Keep model labels outside the panels and group them in display order.
    labels = [f"{index}. {name}" for index, name in enumerate(names, 1)]
    fig.supxlabel(
        " · ".join(labels[:7])
        + "\n"
        + " · ".join(labels[7:])
        + "\nMarker area reflects sampled NVML peak delta. All conditions have zero lookahead.",
        fontsize=8,
    )
    fig.savefig(output, dpi=145)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repeated, previous = (
        json.loads(path.read_bytes()) for path in (args.repeat, args.previous)
    )
    if (
        repeated["schema"] != "meiji_temporal_detection_repeat_pareto_v1"
        or previous["schema"] != "meiji_temporal_detection_pareto_v1"
        or repeated["speed_manifest_sha256"] != previous["speed_manifest_sha256"]
    ):
        raise ValueError(
            "The speed reports must use the same fixed continuous input manifest"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    write_timing(repeated, previous, args.output / "timing-passes.csv")
    plot_frontiers(repeated, args.output / "paired-repeat-frontiers.png")


if __name__ == "__main__":
    main()
