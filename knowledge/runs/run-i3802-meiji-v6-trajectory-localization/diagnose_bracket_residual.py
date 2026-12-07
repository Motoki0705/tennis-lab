"""Probe the archived line errors with known flight partitions and noise propagation."""
import argparse
import json
from dataclasses import replace
from itertools import product
from math import ceil, floor
from pathlib import Path

import numpy as np
import torch

from verify_line_bracket import DRAG, PROFILE, flight_samples, translate_estimate
from src.tennis_scene.analytics.geometry import EventPosition, GeometryEvent, _landing
from src.tennis_scene.analytics.point_outcome.sequence_settings import FLIGHT_MEASUREMENT_ERROR_M
from src.utils.physics.ball import localization as loc


def line_at(fit, row, frame):
    if fit.estimate is None:
        return fit.missing_reason
    offset = row["offset_m"] + PROFILE.ball_radius_m
    if row["axis"] == "baseline":
        shift = 0.0, PROFILE.half_length + offset
    else:
        shift = PROFILE.doubles_width_m / 2 + offset, PROFILE.half_length / 2
    landing, _, _ = _landing(
        PROFILE, PROFILE.doubles_width_m, GeometryEvent("shot", 0, "shot", court_side=-1),
        GeometryEvent("bounce", frame, "bounce"),
        EventPosition(translate_estimate(fit.estimate, shift), "observed"), -1,
    )
    return landing.result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-report", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    observed = json.loads(args.baseline.read_text())
    keys = ("rebound", "speed_mps", "incidence_deg", "fps", "frame_phase", "before", "after", "noise")
    by_case = {}
    for row in observed["wrong"]:
        by_case.setdefault(tuple(row[k] for k in keys), []).append(row)
    seed = observed["seed"]
    rng = np.random.default_rng(seed)
    train = json.loads(args.train_report.read_text())["fit_diagnostics"]
    residuals = train["train:bounce:rms_m"]
    height = train["train:bounce:ground_height_error_m"]["p90"]
    scenarios = (("exact", 0.0, 0.0), ("median", residuals["p50"], 0.0),
                 ("p90", residuals["p90"], 0.0), ("height_minus", residuals["p90"], -height),
                 ("height_plus", residuals["p90"], height))
    rebounds = (("normal", 0.72, 0.78), ("weak_rebound", 0.25, 0.55), ("low_lift", 0.08, 0.90))
    field = loc.BallField(
        gravity=9.81, k_drag=torch.tensor(DRAG, dtype=torch.float64),
        k_magnus=torch.zeros((), dtype=torch.float64), wind=torch.zeros(3, dtype=torch.float64),
    )

    data = []
    for (rebound, e, retention), speed, angle, fps, phase in product(
        rebounds, (10, 20, 32), (10, 25, 45), (30, 60), (0.1, 0.4, 0.75),
    ):
        for n_pre, n_post, (noise, sigma, bias) in product((3, 5, 8), (3, 5, 8), scenarios):
            perturbation = rng.normal(0, sigma, (n_pre + n_post, 3))
            case = rebound, speed, angle, fps, phase, n_pre, n_post, noise
            if case not in by_case:
                continue
            risks = by_case.pop(case)
            exact = flight_samples((np.arange(-7, 9) - phase) / fps, speed, angle, e, retention)
            samples = exact[8-n_pre:8+n_post] + perturbation
            samples[:, 2] += bias
            after_airborne = risks[0]["after_airborne"]
            last = n_pre + after_airborne - 1
            true_frame = n_pre - 1 + phase
            frame = int(true_frame + 0.5)
            fit = loc.fit_ball_event(
                samples, np.ones(len(samples), dtype=bool), fps=fps,
                center_frame=frame, frame_uncertainty=0, first_frame=0, last_frame=last,
                drag_per_m=DRAG, bounce_height_m=PROFILE.ball_radius_m,
            )
            est = fit.estimate
            assert est is not None and est.fractional_frame == risks[0]["estimated_frame"]
            pre, post = (loc._fit_flight(samples, f.frames, fps, field) for f in (est.before, est.after))
            search = max(0, frame - 1.25), min(last, frame + 1.25)
            edge_shift = 0.0
            if est.at_search_limit:
                left = est.before.frames[-1]
                _, _, unbounded = loc._intersection(
                    pre, post, fps, (max(left, search[0]), min(left + 1, search[1])),
                    PROFILE.ball_radius_m,
                )
                edge_shift = abs(unbounded - est.fractional_frame) / fps

            def with_measurement_error(flight):
                if len(flight.frames) != 3:
                    return flight
                return replace(flight, residual_sigma=np.full(3, FLIGHT_MEASUREMENT_ERROR_M))

            inflated = loc._estimate(with_measurement_error(pre), with_measurement_error(post),
                                     est.fractional_frame, fps, search, PROFILE.ball_radius_m, edge_shift)
            support = max(3, round(.10 * fps))
            first, next_ = floor(true_frame), ceil(true_frame)
            pre_known = tuple(range(max(0, first - support + 1), first + 1))
            post_known = tuple(range(next_, min(last + 1, next_ + support)))
            known = loc.EventFit(None, "trajectory_insufficient_samples")
            if min(len(pre_known), len(post_known)) >= 3:
                pre_known, post_known = (
                    loc._fit_flight(samples, f, fps, field) for f in (pre_known, post_known)
                )
                known_frame, _, _ = loc._intersection(
                    pre_known, post_known, fps, (first, next_), PROFILE.ball_radius_m
                )
                known = loc._estimate(pre_known, post_known, known_frame, fps, search, PROFILE.ball_radius_m, 0.0)
            for row in risks:
                assert line_at(fit, row, frame) == row["call"]
                data.append({
                    "case": dict(zip(keys, case, strict=True)), "axis": row["axis"], "offset_m": row["offset_m"],
                    "truth": row["reference"],
                    "true_frame": true_frame, "fit_frame": est.fractional_frame,
                    "fit_time_error_in_frames": est.time_error_s * fps,
                    "before_frames": est.before.frames, "after_frames": est.after.frames,
                    "before_residual_rms_m": est.before.residual_rms_m,
                    "before_residual_sigma_m": pre.residual_sigma.tolist(),
                    "baseline_call": row["call"],
                    "propagated_only_call": line_at(inflated, row, frame),
                    "correct_partition_call": line_at(known, row, frame),
                })
    assert not by_case and len(data) == len(observed["wrong"])
    text = json.dumps({"seed": seed, "rows": data}, indent=2, sort_keys=True) + "\n"
    args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
