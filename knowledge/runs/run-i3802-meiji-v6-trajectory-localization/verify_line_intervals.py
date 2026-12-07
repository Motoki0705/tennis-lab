"""Audit train uncertainty and exercise line calls with independently integrated bounces."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from replay import LINE_CALLS
from src.tennis_scene.analytics.geometry import EventPosition, GeometryEvent, _landing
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


def translate_estimate(estimate, shift):
    def position(point):
        return point[0] + shift[0], point[1] + shift[1], point[2]

    def flight(evidence):
        ground = evidence.ground_xy_m
        return replace(
            evidence,
            position_xyz_m=position(evidence.position_xyz_m),
            ground_xy_m=None if ground is None else (ground[0] + shift[0], ground[1] + shift[1]),
        )

    return replace(estimate, position_xyz_m=position(estimate.position_xyz_m),
                   before=flight(estimate.before), after=flight(estimate.after))


def flight_samples(times, horizontal_speed, incidence, restitution, retention):
    slope_speed = horizontal_speed * np.tan(np.deg2rad(incidence))
    heading = np.array([0.6, 0.8])
    center = [0.0, 0.0, PROFILE.ball_radius_m]

    def ode(_, state):
        vel = state[3:]
        return np.r_[vel, GRAVITY - DRAG * np.linalg.norm(vel) * vel]

    positions = []
    for side, velocity in (
        (times[times < 0], [*(heading * horizontal_speed), -slope_speed]),
        (times[times > 0], [*(heading * (retention * horizontal_speed)), restitution * slope_speed]),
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
    rebounds = (("normal", 0.72, 0.78), ("weak_rebound", 0.25, 0.55), ("low_lift", 0.08, 0.90))
    counts = defaultdict(Counter)
    mistakes = []
    rows = []
    offsets = (-0.3, -0.225, -0.15, -0.075, 0.075, 0.15, 0.225, 0.3)
    for (rebounce, restitution, retention), speed, angle, fps, phase in product(
        rebounds, (10, 20, 32), (10, 25, 45), (30, 60), (0.1, 0.4, 0.75),
    ):
        exact = flight_samples(
            (np.arange(-7, 9) - phase) / fps, speed, angle, restitution, retention,
        )
        post_speed_z = restitution * speed * np.tan(np.deg2rad(angle))
        # After the next bounce these observations no longer belong to this flight.
        below_ground = np.flatnonzero(exact[8:, 2] < PROFILE.ball_radius_m)
        airborne_count = int(below_ground[0]) if len(below_ground) else 8
        for n_pre, n_post, (noise, sigma, bias) in product((3, 5, 8), (3, 5, 8), scenarios):
            positions = exact[8 - n_pre:8 + n_post].copy()
            positions += rng.normal(0, sigma, positions.shape)
            positions[:, 2] += bias
            used_post = min(airborne_count, n_post)
            frame = n_pre - 1 + (phase >= 0.5)
            # Keep the event anchor in the clip even when the next bounce
            # prevents its frame from being used as support.
            fit = localization.fit_ball_event(
                positions, np.ones(len(positions), dtype=bool), fps=fps, center_frame=frame,
                frame_uncertainty=0, first_frame=0, last_frame=n_pre + used_post - 1,
                drag_per_m=DRAG, bounce_height_m=PROFILE.ball_radius_m,
            )
            for axis, offset in product(("baseline", "sideline"), offsets):
                truth = "in" if offset < 0 else ("out_long" if axis == "baseline" else "out_wide")
                if fit.estimate is None:
                    call, reason = "", fit.missing_reason
                else:
                    radius = PROFILE.ball_radius_m
                    if axis == "baseline":
                        shift = 0.0, PROFILE.half_length + radius + offset
                    else:
                        shift = PROFILE.doubles_width_m / 2 + radius + offset, PROFILE.half_length / 2
                    landing, _, quality = _landing(
                        PROFILE, PROFILE.doubles_width_m, GeometryEvent("shot", 0, "shot", court_side=-1),
                        GeometryEvent("bounce", frame, "bounce"),
                        EventPosition(translate_estimate(fit.estimate, shift), "observed"), -1,
                    )
                    call = landing.result
                    reason = landing.missing_reason or quality.get("line_call_held_reason")
                outcome = "held" if call not in LINE_CALLS else "correct" if call == truth else "wrong"
                row = {
                    "speed_mps": speed, "incidence_deg": angle, "fps": fps, "frame_phase": phase,
                    "before": n_pre, "after": n_post, "after_airborne": used_post,
                    "rebound": rebounce, "post_vz_mps": float(post_speed_z), "noise": noise, "axis": axis,
                    "offset_m": offset, "call": call, "reference": truth, "outcome": outcome,
                    "hold": reason,
                }
                rows.append(row)
                for key in ("all", f"noise:{noise}", f"angle:{angle}", f"axis:{axis}",
                            f"abs_offset:{abs(offset)}", f"rebound:{rebounce}"):
                    counts[key][outcome] += 1
                if post_speed_z <= 0.30:
                    counts["post_vz_at_most_0.30_mps"][outcome] += 1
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
    parser.add_argument("--train-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train = json.loads(args.train_report.read_text())
    result = synthetic(train, args.output, args.seed)
    result["implementation_head"] = subprocess.check_output(("git", "rev-parse", "HEAD"), text=True).strip()
    (args.output / "synthetic.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("synthetic complete", flush=True)


if __name__ == "__main__":
    main()
