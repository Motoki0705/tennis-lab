"""Summarize the measured B00 density arms against the unchanged reference."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from matplotlib.figure import Figure
from plot_receiver_sun import save
from production_jobs import sha
from run_b00_density_diagnostic import ARM_SELECTION, CHECKPOINT_STEPS

LABELS = {
    "reference": "Official settings",
    "screen-only": "Screen gradients only",
    "dense-only": "percent_dense = 0.01",
    "screen-and-dense": "Both changes",
}


def checked_report(directory, name, schema):
    path = directory / f"{name}.json"
    report = json.loads(path.read_text())
    metrics = json.loads((directory / f"{name}-metrics.json").read_text())
    if report["schema"] != schema or metrics["receipt_sha256"] != sha(path):
        raise ValueError(f"Incomplete or invalid PSNR report at {directory}")
    return report


def pre_reset_rows(directory, reference, groups):
    inputs = json.loads((directory / "inputs.json").read_text())
    if (
        inputs["request_sha256"] != reference["request_sha256"]
        or inputs["step"] != 2000
    ):
        raise ValueError("Expected the frozen 2,000-update inputs")
    records = {}
    for arm, prior in groups.items():
        report = checked_report(
            directory / arm, "capture-psnr", "r3dg_b00_capture_psnr_v1"
        )
        if any(
            report[key] != reference[key]
            for key in ("request_sha256", "capture_split_sha256")
        ):
            raise ValueError(f"Unexpected pre-reset capture input for {arm}")
        (row,) = report["checkpoints"]
        if (
            row["step"] != 2000
            or row["checkpoint_sha256"] != inputs["checkpoints"][arm]["sha256"]
            or not prior
            or row["optimization"] != prior[0]["optimization"]
        ):
            raise ValueError(f"Unexpected pre-reset settings for {arm}")
        records[arm] = row
    return records


def plot(reference, measured, output, pre_reset=None):
    official = checked_report(reference, "capture-psnr", "r3dg_b00_capture_psnr_v1")
    arms = checked_report(
        measured, "density-capture-psnr", "r3dg_b00_density_capture_psnr_v1"
    )
    for key in ("request_sha256", "capture_split_sha256"):
        if official[key] != arms[key]:
            raise ValueError(f"The density comparison requires matching {key}")
    rows = {r["step"]: r for r in official["checkpoints"]}
    if set(rows) != {3000, 6000, 30000}:
        raise ValueError("Expected the three pinned reference checkpoints")
    groups = {
        "reference": [rows[step] for step in CHECKPOINT_STEPS],
        **{key: [] for key in ARM_SELECTION},
    }
    seen = set()
    for row in arms["checkpoints"]:
        arm, step = row["arm"], row["step"]
        key = arm, step
        if arm not in ARM_SELECTION or step not in CHECKPOINT_STEPS or key in seen:
            raise ValueError(f"Unexpected density arm checkpoint {key}")
        normal, dense = ARM_SELECTION[arm]
        expected = {
            **rows[step]["optimization"],
            "densify_grad_normal_threshold": normal,
            "percent_dense": dense,
        }
        if row["optimization"] != expected:
            raise ValueError(f"Optimizer settings differ for {arm} at {step}")
        seen.add(key)
        groups[arm].append(row)
    missing = {(r["arm"], r["step"]) for r in arms["incomplete"]}
    if (
        missing
        != {(arm, step) for arm in ARM_SELECTION for step in CHECKPOINT_STEPS} - seen
    ):
        raise ValueError("Missing density checkpoints must be accounted for explicitly")

    expected_ids = {
        name: [s["capture_id"] for s in split["samples"]]
        for name, split in rows[3000]["splits"].items()
    }
    if {k: len(set(v)) for k, v in expected_ids.items()} != {
        "train": 429,
        "validation": 62,
    }:
        raise ValueError("Expected 429 training and 62 holdout captures")
    steps = CHECKPOINT_STEPS
    if pre_reset:
        early = pre_reset_rows(pre_reset, official, groups)
        for arm, row in early.items():
            groups[arm].insert(0, row)
        steps = (2000, *CHECKPOINT_STEPS)
    for row in [
        rows[30000],
        *(record for group in groups.values() for record in group),
    ]:
        for name, ids in expected_ids.items():
            split = row["splits"][name]
            if [s["capture_id"] for s in split["samples"]] != ids or not math.isclose(
                fmean(s["psnr_db"] for s in split["samples"]),
                split["mean_psnr_db"],
                abs_tol=1e-9,
                rel_tol=0,
            ):
                raise ValueError(
                    f"Capture scores differ for {name} at update {row['step']}"
                )

    figure = Figure(figsize=(11, 6.7), dpi=110, layout="constrained")
    if pre_reset:
        figure.supxlabel(
            "Training updates (3,000 and 6,000 are immediately after opacity resets)",
            fontsize=10,
        )
    axes = figure.subplots(2, 3, sharex=True)
    specs = (
        ("Total Gaussians", lambda r: r["gaussians"]),
        ("Airborne Gaussians", lambda r: r["in_airborne_region"]),
        ("Airborne opacity sum", lambda r: r["airborne_opacity_sum"]),
        ("Train PSNR (dB)", lambda r: r["splits"]["train"]["mean_psnr_db"]),
        ("Holdout PSNR (dB)", lambda r: r["splits"]["validation"]["mean_psnr_db"]),
        (
            "Train minus holdout (dB)",
            lambda r: (
                r["splits"]["train"]["mean_psnr_db"]
                - r["splits"]["validation"]["mean_psnr_db"]
            ),
        ),
    )
    for axis, (title, value) in zip(axes.flat, specs, strict=True):
        axis.set_title(title)
        axis.set_xticks(steps, [f"{step:,}" for step in steps])
        axis.grid(alpha=0.25)
        for (arm, records), marker in zip(
            groups.items(), ("o", "s", "^", "D"), strict=True
        ):
            records.sort(key=lambda r: r["step"])
            axis.plot(
                [r["step"] for r in records],
                [value(r) for r in records],
                marker=marker,
                label=LABELS[arm],
            )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, ncols=4, loc="outside upper center")
    output.parent.mkdir(parents=True, exist_ok=True)
    save(figure, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "measured", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--pre-reset", type=Path)
    args = parser.parse_args()
    plot(args.reference, args.measured, args.output, args.pre_reset)
