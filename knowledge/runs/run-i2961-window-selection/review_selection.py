"""Rank the development grid with the buffered held-out interval removed."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np

from src.tennis_scene.unsegmented.windows import (
    BallTrack,
    WindowConfig,
    cut_windows,
    flight_spans,
)
from src.utils.checksum import dual_sha256
from src.utils.io import load_json, write_json_atomic
from tune import covers, needs

START, END = 150.0, 450.0
GRID_KEYS = ("merge_gap_s", "lead_s", "tail_s", "anchor_speed_mps", "edge_support_s")
TRACK_PINS = {
    "current": "4d369aa34b139f08b886efa8ef38e87efde432f25ca45ee35e5bac718debcb45",
    "wasb": "efe1eb6b9841c59b4951cc5acf69b71106a1a80339623e7c9accb9601fffa939",
}


def load_track(path, pin):
    if dual_sha256(path) != pin:
        raise ValueError(f"Unexpected pilot detector track: {path.name}")
    with np.load(path) as data:
        return BallTrack(
            data["times"], data["positions"], data["valid"], float(data["fps"]),
            tuple(int(index) for index in data["chunk_starts"]),
        )


def retained_spans(held_out, halo):
    start = START
    spans = []
    for clip in sorted(held_out, key=lambda clip: clip["global_start_sec"]):
        left = max(START, clip["global_start_sec"] - halo)
        right = min(END, clip["global_end_sec"] + halo)
        if left > start:
            spans.append((start, left))
        start = max(start, right)
    if start < END:
        spans.append((start, END))
    return spans


def crop(track, left, right):
    first, stop = map(int, np.searchsorted(track.times, (left, right)))
    return BallTrack(
        track.times[first:stop], track.positions[first:stop], track.valid[first:stop],
        track.fps, (0, *(i - first for i in track.chunk_starts if first < i < stop)),
    )


def run(reference, tracks, output):
    directory = Path(__file__).resolve().parent
    summary = load_json(directory / "summary.json")
    if dual_sha256(reference) != summary["reference_sha256"]:
        raise ValueError("C3 reference checksum mismatch")
    rows = load_json(reference)["clips"]
    pilot = [
        row for row in rows
        if START <= row["global_start_sec"] < row["global_end_sec"] <= END
    ]
    held_out = [
        row for row in rows
        if row["split"] == "test"
        and row["global_start_sec"] < END and START < row["global_end_sec"]
    ]
    development = {row["clip_id"]: needs(row) for row in pilot if row["split"] != "test"}
    with (directory / "grid.csv").open(newline="") as handle:
        grid = list(csv.DictReader(handle))
    # The isolated scores depend on train/val detector clips only. The old pilot
    # coverage and window times in the grid are deliberately not read.
    halo = max(float(row[key]) for row in grid for key in ("lead_s", "tail_s"))
    retained = retained_spans(held_out, halo)
    if any(
        not any(left <= start <= end <= right for left, right in retained)
        for start, end in development.values()
    ):
        raise ValueError("A development reference overlaps the buffered test interval")
    inputs = {
        method: load_track(tracks / f"pilot-ball-{method}.npz", pin)
        for method, pin in TRACK_PINS.items()
    }
    spans = {
        method: [(left, right, crop(track, left, right)) for left, right in retained]
        for method, track in inputs.items()
    }
    anchors = sorted({float(row["anchor_speed_mps"]) for row in grid})
    flights = {
        (method, anchor): [
            (left, right, flight_spans(part, WindowConfig(anchor_speed_mps=anchor)))
            for left, right, part in parts
        ]
        for method, parts in spans.items()
        for anchor in anchors
    }
    eligible = []
    for row in grid:
        isolated = int(row["train_val_covered"])
        if isolated < 0.95 * summary["train_val"]:
            continue
        method = row["method"]
        config = WindowConfig(**{key: float(row[key]) for key in GRID_KEYS})
        windows = [
            window
            for left, right, part in flights[method, config.anchor_speed_mps]
            for window in cut_windows(part, left, right, config)
        ]
        covered = sum(covers(windows, bounds) for bounds in development.values())
        if covered >= 0.95 * len(development):
            seconds = sum(window.end_sec - window.start_sec for window in windows)
            eligible.append((seconds, method, config, isolated, covered))
    seconds, method, config, isolated, covered = min(
        eligible,
        key=lambda entry: (
            entry[0], entry[1], *(getattr(entry[2], key) for key in GRID_KEYS)
        ),
    )
    selection = {"method": method, "config": asdict(config)}
    previous = load_json(directory / "selection.json")
    # Score the frozen configuration on the full pilot, including the held-out clip.
    windows = cut_windows(flight_spans(inputs[method], config), START, END, config)
    full_seconds = sum(window.end_sec - window.start_sec for window in windows)
    full_coverage = {row["clip_id"]: covers(windows, needs(row)) for row in pilot}
    result = {
        "selection": selection,
        "selection_changed": any(selection[key] != previous[key] for key in selection),
        "grid_candidates": len(grid),
        "eligible_candidates": len(eligible),
        "halo_s": halo,
        "retained_spans": retained,
        "held_out": [row["clip_id"] for row in held_out],
        "development_window_seconds": seconds,
        "development_coverage": [covered, len(development)],
        "isolated_train_val_coverage": [isolated, summary["train_val"]],
        "pilot_window_seconds": full_seconds,
        "pilot_window_count": len(windows),
        "pilot_window_fraction": full_seconds / (END - START),
        "pilot_coverage": full_coverage,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output / "review-selection.json", result)
    write_json_atomic(output / "selection.json", selection)
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "tracks", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(args.reference, args.tracks, args.output)


if __name__ == "__main__":
    main()
