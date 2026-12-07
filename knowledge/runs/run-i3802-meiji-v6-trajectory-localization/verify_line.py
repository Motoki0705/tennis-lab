"""Audit train uncertainty and exercise line calls with independently integrated bounces."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.integrate import solve_ivp
from sqlalchemy import text

from replay import LINE_CALLS, compare, replay
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.facts.reader import read_fact_tables
from src.tennis_scene.analytics.facts.references import for_scored_splits
from src.tennis_scene.analytics.geometry import EventPosition, GeometryEvent, _landing
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.point_outcome.sequence.meiji import V6_MANIFEST
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from src.utils.physics.ball import localization

PROFILE = SOFT_TENNIS_STANDARD
DRAG = 0.035
GRAVITY = np.array([0.0, 0.0, -9.81])


def write_csv(path, rows):
    assert rows
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reference_csv(path, split):
    with path.open(newline="") as file:
        return {
            (r["clip"], int(r["frame"])): r
            for r in csv.DictReader(file)
            if r["split"] == split
        }


def status(call, truth):
    if call not in LINE_CALLS:
        return "held"
    return "correct" if (call == "in") == (truth == "in") else "wrong"


def val_audit(initial_csv, current_csv, output):
    initial = reference_csv(initial_csv, "val")
    current = reference_csv(current_csv, "val")
    assert set(initial) == set(current) and len(initial) == 36
    rows = []
    for (clip, frame), before in sorted(initial.items()):
        after = current[clip, frame]
        assert (before["label"], before["source"]) == (after["label"], after["source"])
        row = {"clip": clip, "frame": frame, "reference": before["label"], "source": before["source"]}
        for version, source in (("initial", before), ("final", after)):
            call = source["after_landing_result"]
            row.update({
                f"{version}_call": call,
                f"{version}_status": status(call, row["reference"]),
                f"{version}_margin_m": source["after_line_margin_m"],
                f"{version}_hold": source["after_landing_missing_reason"] or source["after_hold"],
            })
        rows.append(row)
    write_csv(output / "val-audit.csv", rows)
    return {
        version: dict(Counter(r[f"{version}_status"] for r in rows))
        for version in ("initial", "final")
    } | {
        "initial_csv_sha256": hashlib.sha256(initial_csv.read_bytes()).hexdigest(),
        "retained_identical": sum(r["final_call"] in LINE_CALLS and r["final_call"] == r["initial_call"] for r in rows),
        "new_or_changed_confirmations": sum(r["final_call"] in LINE_CALLS and r["final_call"] != r["initial_call"] for r in rows),
    }


def train_audit(release, current_csv, output):
    labels = reference_csv(current_csv, "train")
    engine = analytics_engine(os.environ["REVIEWED_DB_URL"])
    benchmark = IdentityBenchmark.load(release, V6_MANIFEST)
    with engine.begin() as connection:
        connection.execute(text("SET TRANSACTION READ ONLY"))
        tables, _ = read_fact_tables(connection, match_context_id=1, owner_team_id=1)
        tables = for_scored_splits(tables, frozenset({"train"}))
        original, projected = replay(connection, tables, release, benchmark, False)
        with patch.object(localization._Flight, "ground_crossing", return_value=None):
            _, unprojected = replay(connection, tables, release, benchmark, False)
    report, _ = compare(tables, original, projected)
    clips = {row["id"]: row["clip_id"] for row in tables["clips"]}
    rows = []
    for event, row in sorted(projected.items(), key=lambda pair: (clips[pair[1]["clip_id"]], pair[1]["contact_frame"])):
        before = unprojected[event]
        clip = clips[row["clip_id"]]
        label = labels.pop((clip, row["contact_frame"]), None)
        if label is not None:
            assert label["after_landing_result"] == row["landing_result"], (clip, row["contact_frame"])
        if row["first_bounce_frame"] is None and label is None:
            continue
        q = row["quality_json"]
        width_before = before["quality_json"].get("line_call_error_xy_m")
        width_after = q.get("line_call_error_xy_m")
        rows.append({
            "clip": clip,
            "contact_frame": row["contact_frame"],
            "bounce_frame": row["first_bounce_frame"],
            "reference": label["label"] if label else "",
            "source": label["source"] if label else "",
            "unprojected_call": before["landing_result"],
            "projected_call": row["landing_result"],
            "line_margin_m": row["line_margin_m"],
            "unprojected_error_x_m": width_before[0] if width_before else "",
            "unprojected_error_y_m": width_before[1] if width_before else "",
            "projected_error_x_m": width_after[0] if width_after else "",
            "projected_error_y_m": width_after[1] if width_after else "",
        })
    assert not labels and sum(bool(r["reference"]) for r in rows) == 137
    write_csv(output / "train-projection.csv", rows)
    return {
        "fit_diagnostics": report["fit_diagnostics"],
        "expanded_line_widths": sum(r["projected_error_x_m"] != r["unprojected_error_x_m"]
                                    or r["projected_error_y_m"] != r["unprojected_error_y_m"] for r in rows),
        "changed_calls": sum(r["projected_call"] != r["unprojected_call"] for r in rows),
        **{
            version: dict(Counter(status(r[f"{version}_call"], r["reference"]) for r in rows if r["reference"]))
            for version in ("unprojected", "projected")
        },
    }


def flight_samples(times, horizontal_speed, incidence):
    slope_speed = horizontal_speed * np.tan(np.deg2rad(incidence))
    heading = np.array([0.6, 0.8])
    center = [0.0, 0.0, PROFILE.ball_radius_m]

    def ode(_, state):
        vel = state[3:]
        return np.r_[vel, GRAVITY - DRAG * np.linalg.norm(vel) * vel]

    positions = []
    for side, velocity in (
        (times[times < 0], [*(heading * horizontal_speed), -slope_speed]),
        (times[times > 0], [*(heading * (0.78 * horizontal_speed)), 0.72 * slope_speed]),
    ):
        result = solve_ivp(ode, (0, max(side, key=abs)), [*center, *velocity],
                           dense_output=True, rtol=1e-10, atol=1e-12)
        assert result.success and result.sol is not None
        positions.extend(result.sol(side)[:3].T)
    return np.asarray(positions)


def synthetic(train, output, seed):
    rng = np.random.default_rng(seed)
    diag = train["fit_diagnostics"]
    residuals = diag["train:bounce:rms_m"]
    # Two fitted coefficients per coordinate. Use the three-sample case
    # to convert in-sample vector RMS into a conservative observation sigma.
    scenarios = (("exact", 0.0, 0.0), ("median", residuals["p50"], 0.0),
                 ("p90", residuals["p90"], 0.0),
                 ("height_minus", residuals["p90"], -diag["train:bounce:ground_height_error_m"]["p90"]),
                 ("height_plus", residuals["p90"], diag["train:bounce:ground_height_error_m"]["p90"]))
    counts = defaultdict(Counter)
    mistakes = []
    rows = []
    offsets = (-0.3, -0.225, -0.15, -0.075, 0.075, 0.15, 0.225, 0.3)
    for speed, angle, fps, phase in product((10, 20, 32), (10, 25, 45), (30, 60), (0.1, 0.4, 0.75)):
        exact = flight_samples((np.arange(-7, 9) - phase) / fps, speed, angle)
        for n_pre, n_post, (noise, sigma, bias) in product((3, 5, 8), (3, 5, 8), scenarios):
            positions = exact[8 - n_pre:8 + n_post].copy()
            positions += rng.normal(0, sigma, positions.shape)
            positions[:, 2] += bias
            frame = n_pre - 1 + (phase >= 0.5)
            fit = localization.fit_ball_event(
                positions, np.ones(len(positions), dtype=bool), fps=fps, center_frame=frame,
                frame_uncertainty=0, first_frame=0, last_frame=len(positions) - 1,
                drag_per_m=DRAG, bounce_height_m=PROFILE.ball_radius_m,
            )
            for axis, offset in product(("baseline", "sideline"), offsets):
                truth = "in" if offset < 0 else ("out_long" if axis == "baseline" else "out_wide")
                if fit.estimate is None:
                    call, reason = "", fit.missing_reason
                else:
                    x, y, z = fit.estimate.position_xyz_m
                    radius = PROFILE.ball_radius_m
                    if axis == "baseline":
                        y += PROFILE.half_length + radius + offset
                    else:
                        x += PROFILE.doubles_width_m / 2 + radius + offset
                        y += PROFILE.half_length / 2
                    landing, _, quality = _landing(
                        PROFILE, PROFILE.doubles_width_m, GeometryEvent("shot", 0, "shot", court_side=-1),
                        GeometryEvent("bounce", frame, "bounce"),
                        EventPosition(replace(fit.estimate, position_xyz_m=(x, y, z)), "observed"), -1,
                    )
                    call = landing.result
                    reason = landing.missing_reason or quality.get("line_call_held_reason")
                outcome = "held" if call not in LINE_CALLS else "correct" if call == truth else "wrong"
                row = {
                    "speed_mps": speed, "incidence_deg": angle, "fps": fps, "frame_phase": phase,
                    "before": n_pre, "after": n_post, "noise": noise, "axis": axis,
                    "offset_m": offset, "call": call, "reference": truth, "outcome": outcome,
                    "hold": reason,
                }
                rows.append(row)
                for key in ("all", f"noise:{noise}", f"angle:{angle}", f"axis:{axis}", f"abs_offset:{abs(offset)}"):
                    counts[key][outcome] += 1
                if outcome == "wrong":
                    assert fit.estimate is not None
                    e = fit.estimate
                    mistakes.append(row | {
                        "estimated_frame": e.fractional_frame, "position_xyz_m": e.position_xyz_m,
                        "error_xyz_m": e.error_xyz_m, "time_error_s": e.time_error_s,
                        "search_edge": e.at_search_limit, "v_pre": e.before.velocity_xyz_mps,
                        "v_post": e.after.velocity_xyz_mps, "height_error": e.ground_height_error_m,
                        "gap": e.flight_disagreement_m,
                        "rms_before": e.before.residual_rms_m, "rms_after": e.after.residual_rms_m,
                        "ground_frames": [e.before.ground_fractional_frame, e.after.ground_fractional_frame],
                    })
    write_csv(output / "synthetic-line-calls.csv", rows)
    return {"seed": seed, "counts": counts, "wrong": mistakes,
            "noise": [{"scenario": name, "axis_noise_sigma_m": sigma, "z_bias_m": bias} for name, sigma, bias in scenarios]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--current", type=Path)
    parser.add_argument("--train-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3802)
    parser.add_argument("--part", choices=("train", "val", "synthetic"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.part == "train":
        result = train_audit(args.release, args.current, args.output)
    elif args.part == "val":
        result = val_audit(args.initial, args.current, args.output)
    else:
        train = json.loads(args.train_report.read_text())
        result = synthetic(train, args.output, args.seed)
    result["implementation_head"] = subprocess.check_output(("git", "rev-parse", "HEAD"), text=True).strip()
    (args.output / f"{args.part}.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"{args.part} complete", flush=True)


if __name__ == "__main__":
    main()
