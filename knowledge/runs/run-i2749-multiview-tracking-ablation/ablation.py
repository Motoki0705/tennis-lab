"""Fit CLIP-ReID costs on dev and replay the fixed factorial design."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter
from typing import Any

import numpy as np
from benchmark import (
    CHECKSUMS_SHA,
    DEV,
    MANIFEST_SHA,
    Clip,
    file_sha256,
    input_options,
    inputs_from_args,
    occupancy,
    read_json,
    write_json,
)
from cache_audit import CLIP_REID_CHECKPOINT_SHA
from evaluate import TrialFrame, load_labels, score
from missing_causes import report_clip
from numpy.typing import NDArray
from replay import prepare_clip, require_round_trip
from scipy.optimize import minimize
from scipy.special import expit

from src.tennis_scene.multiview_tracking.appearance import (
    Calibration,
    CandidateAppearance,
    PoolingConfig,
    Prototypes,
    pool,
    read_appearance,
    similarities,
)
from src.tennis_scene.multiview_tracking.reassignment import ReassignmentPlan
from src.tennis_scene.multiview_tracking.selection import COURT_HALF_X_M, COURT_HALF_Y_M
from src.tennis_scene.multiview_tracking.storage import publish_tracks, read_tracks
from src.tennis_scene.multiview_tracking.tracking import (
    TrackingStage,
    prepare_reassignment,
    solve_tracking,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef
from src.utils.io import json_value

POOLING = PoolingConfig()
PAIR_WINDOW_SECONDS = 0.4
PAIR_GAP_SECONDS = 1.5
SLOPE_PENALTY = 0.001  # L2 in units of 0.1 cosine
WEIGHTS = (0.10, 0.25, 0.40)
TERMS = {
    "T0": (False, False),
    "T1": (True, False),
    "T2": (False, True),
    "T3": (True, True),
}
Sample = tuple[float, float, bool]


@dataclass(frozen=True)
class Reference:
    path: Path
    players: tuple[str, ...]
    frames: list[TrialFrame]


@dataclass(frozen=True)
class Case:
    clip: Clip
    stage: TrackingStage
    reference: Reference
    appearance: CandidateAppearance
    stage1_seconds: float
    load_appearance_seconds: float
    plan: ReassignmentPlan
    graph_seconds: float


def appearance_for(
    clip: Clip, stage: TrackingStage, audit: dict[str, Any]
) -> CandidateAppearance:
    names = [f"person_detection/{camera}" for camera in clip.source.camera_ids]
    receipt = audit["clips"][clip.name]
    features = read_appearance(
        clip.observation_store,
        clip.source,
        stage.candidates,
        tuple(clip.observation(name, PersonDetectionOutput) for name in names),
        tuple(clip.pins["observations"][name] for name in names),
        checkpoint_sha256=CLIP_REID_CHECKPOINT_SHA,
        expected_pins=receipt["pins"],
    )
    if any(
        view.features is not None
        and [view.features.encoder_identity, view.features.preprocessing_identity]
        not in audit["runtime_identity"]
        for view in features.views
    ):
        raise ValueError(f"{clip.name}: CLIP-ReID encoder or preprocessing changed")
    return features


def make_case(clip: Clip, directory: Path, audit: dict[str, Any]) -> Case:
    begin = perf_counter()
    stage, views = prepare_clip(clip)
    stage_seconds = perf_counter() - begin
    begin = perf_counter()
    plan = prepare_reassignment(stage, views)
    graph_seconds = perf_counter() - begin
    path = directory / f"{clip.name}.json"
    players, frames = load_labels(
        path, stage.candidates, clip.source.clip_id, clip.pins["candidates"]["sha256"]
    )
    if len(frames) != clip.source.num_frames:
        raise ValueError(f"{clip.name}: dev or test evaluation must cover every frame")
    begin = perf_counter()
    features = appearance_for(clip, stage, audit)
    return Case(
        clip,
        stage,
        Reference(path, players, frames),
        features,
        stage_seconds,
        perf_counter() - begin,
        plan,
        graph_seconds,
    )


def calibration_pairs(case: Case) -> dict[str, list[Sample]]:
    """Same-side pairs in separate clip-local windows with verified source rows."""
    stage = case.stage
    centres = stage.observations.centres
    in_court = (abs(centres[:, 0]) <= COURT_HALF_X_M) & (
        abs(centres[:, 1]) <= COURT_HALF_Y_M
    )
    population: defaultdict[str, list[int]] = defaultdict(list)
    for frame in case.reference.frames:
        for index, person in frame.candidate_labels.items():
            if person in frame.confirmed_presence and in_court[index]:
                population[person].append(index)
    by_window: defaultdict[int, dict[str, Prototypes]] = defaultdict(dict)
    sides = {}
    bin_frames = max(1, round(PAIR_WINDOW_SECONDS * stage.fps))
    for person, indices in population.items():
        rows = np.asarray(indices, np.int64)
        sides[person] = np.sign(np.median(centres[rows, 1]))
        bins = stage.observations.frames[rows] // bin_frames
        for group in np.split(rows, np.flatnonzero(np.diff(bins)) + 1):
            window = int(stage.observations.frames[group[0]] // bin_frames)
            by_window[window][person] = pool(
                group,
                stage.candidates,
                case.appearance,
                stage.observations.frames,
                stage.fps,
                POOLING,
            )
    pairs: dict[str, list[Sample]] = {"same_camera": [], "different_camera": []}
    gap = round(PAIR_GAP_SECONDS * stage.fps) // bin_frames
    for window, left in by_window.items():
        for after in range(window + 1, window + gap + 1):
            for p, a in left.items():
                for q, b in by_window.get(after, {}).items():
                    if sides[p] != sides[q]:
                        continue
                    for same, cosine, quality in similarities(a, b):
                        domain = "same_camera" if same else "different_camera"
                        pairs[domain].append((cosine, quality, p == q))
    return pairs


def fit_balanced_logistic(samples: list[Sample]) -> dict[str, Any]:
    values = np.asarray(samples, dtype=float).reshape(-1, 3)
    raw, weights, labels = values.T
    positive = labels == 1
    if not np.any(positive) or not np.any(~positive):
        raise ValueError(
            "Appearance calibration requires verified same- and different-player pairs"
        )
    # The fit sees equal prior probability for both classes, so the logit is
    # the log-likelihood ratio under the sampled same-side pair distribution.
    weights[positive] *= 0.5 / weights[positive].sum()
    weights[~positive] *= 0.5 / weights[~positive].sum()
    centre = float(weights @ raw)
    design = np.column_stack([(raw - centre) / 0.1, np.ones(len(raw))])

    def loss(parameters: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        logit = design @ parameters
        value = weights @ (np.logaddexp(0, logit) - logit * labels)
        gradient: NDArray[np.float64] = design.T @ (weights * (expit(logit) - labels))
        gradient[0] += 2 * SLOPE_PENALTY * parameters[0]
        return float(value + SLOPE_PENALTY * parameters[0] ** 2), gradient

    result = minimize(
        loss, np.zeros(2), jac=True, method="L-BFGS-B", bounds=((0, None), (None, None))
    )
    if not result.success:
        raise RuntimeError(f"CLIP-ReID calibration failed: {result.message}")
    slope = float(result.x[0] / 0.1)
    return {
        "slope_intercept": [slope, float(result.x[1] - slope * centre)],
        "positive_pairs": int(positive.sum()),
        "negative_pairs": int((~positive).sum()),
        "positive_cosine_mean": float(
            np.average(raw[positive], weights=weights[positive])
        ),
        "negative_cosine_mean": float(
            np.average(raw[~positive], weights=weights[~positive])
        ),
        "penalized_cross_entropy": float(result.fun),
    }


def calibration_for(fit: dict[str, Any], weight: float) -> Calibration:
    return Calibration(
        same_camera=tuple(fit["same_camera"]["slope_intercept"]),
        different_camera=tuple(fit["different_camera"]["slope_intercept"]),
        weight=weight,
    )


def run_cases(
    case: Case, variants: dict[str, tuple[bool, bool, Calibration]], output: Path
) -> dict[str, Any]:
    clip, stage, reference = case.clip, case.stage, case.reference
    plan, graph_seconds = case.plan, case.graph_seconds
    stage_identity = {
        "candidate_sha256": clip.pins["candidates"]["sha256"],
        "predecessor_sha256": sha256(
            stage.links.predecessor.astype("<i8").tobytes()
        ).hexdigest(),
        "cores": [graph.cores for graph in stage.graphs],
    }
    outputs = {}
    for name, (appearance_on, overlap_on, calibration) in variants.items():
        begin = perf_counter()
        tracks, details = solve_tracking(
            stage,
            reassignment=plan if overlap_on else None,
            appearance=case.appearance if appearance_on else None,
            calibration=calibration if appearance_on else None,
            pooling=POOLING if appearance_on else None,
        )
        elapsed = perf_counter() - begin
        if details is None:
            raise ValueError("Ablation requires Stage-2 diagnostics")
        if name == "T0":
            require_round_trip(tracks, clip.archived_tracks())
        destination = output / name / clip.source.clip_id
        artifact = publish_tracks(
            destination,
            clip.source,
            ArtifactRef(**clip.pins["candidates"]),
            stage.config,
            tracks,
            details,
        )
        require_round_trip(
            tracks, read_tracks(destination, expected_artifact_id=artifact.artifact_id)
        )
        _, measured = occupancy(tracks)
        metrics = score(reference.players, reference.frames, tracks)
        correct_frames = set(metrics["confirmed_correct_frames"])
        missing_people = report_clip(
            tracks,
            reference.players,
            reference.frames,
            [
                frame.frame
                for frame in reference.frames
                if frame.frame not in correct_frames
            ],
            mapping=metrics["id_map"],
        )["people"]
        detail = details.reassignment
        edge_count = (
            len(plan.graph.links)
            if overlap_on
            else sum(len(g.links) for g in stage.graphs)
        )
        outputs[name] = {
            "tracks": json_value(artifact),
            "store": str(destination),
            "stage1_sha256": document_digest(stage_identity),
            "overlap_graph_sha256": detail["graph_sha256"]
            if detail is not None
            else None,
            "split_objective_difference": detail["max_split_objective_difference"]
            if detail is not None
            else None,
            "cores": stage_identity["cores"],
            "appearance": details.appearance,
            "milp": json_value(details.solver),
            "milp_times": json_value(details.timing),
            "candidate_count": int(tracks.observed.sum()),
            "edge_count": edge_count,
            "frames_with_four_measured": int((measured == 4).sum()),
            "stage1_seconds": case.stage1_seconds,
            "graph_seconds": graph_seconds if overlap_on else 0.0,
            "stage2_seconds": elapsed,
            "tracking_seconds": case.stage1_seconds
            + elapsed
            + (graph_seconds if overlap_on else 0),
            "appearance_cache_load_seconds": case.load_appearance_seconds
            if appearance_on
            else 0.0,
            "metrics": metrics,
            "missing_people_causes": missing_people,
        }
        print(
            clip.name,
            name,
            metrics["frames"].get("correct_four", 0),
            metrics["idf1"],
            [solver.status for solver in details.solver],
            flush=True,
        )
    if (
        len({item["stage1_sha256"] for item in outputs.values()}) != 1
        or len(
            {
                outputs[name]["overlap_graph_sha256"]
                for name, (_, overlap, _) in variants.items()
                if overlap
            }
        )
        > 1
    ):
        raise ValueError(
            f"{clip.name}: Stage-1, overlap graph or fixed cores changed across variants"
        )
    return outputs


def baseline_deltas(clips: dict[str, Any]) -> None:
    for conditions in clips.values():
        baseline = set(conditions["T0"]["metrics"]["confirmed_correct_frames"])
        for variant in conditions.values():
            correct = set(variant["metrics"]["confirmed_correct_frames"])
            variant["new_correct_frames"] = sorted(correct - baseline)
            variant["new_wrong_frames"] = sorted(baseline - correct)


def aggregate(clips: dict[str, Any], variant: str) -> dict[str, Any]:
    rows = [conditions[variant] for conditions in clips.values()]
    metrics = [row["metrics"] for row in rows]
    frames: Counter[str] = Counter()
    missing_causes: Counter[str] = Counter()
    status: Counter[str] = Counter()
    pc: dict[str, Counter[str]] = {"all": Counter(), "unambiguous": Counter()}
    for row, result in zip(rows, metrics, strict=True):
        frames.update(result["frames"])
        missing_causes.update(row["missing_people_causes"])
        status.update(solver["status"] for solver in row["milp"])
        for name, rate_counts in pc.items():
            rate_counts.update(
                {
                    key: result["precision_coverage"][name][key]
                    for key in ("count", "correct")
                }
            )

    def counts(key: str) -> int:
        return int(sum(result[key] for result in metrics))

    times = np.asarray([row["tracking_seconds"] for row in rows])
    tp, fp, fn = (counts(key) for key in ("hota_tp", "hota_fp", "hota_fn"))
    det = tp / max(1, tp + fp + fn)
    ass = sum(result["hota_association_sum"] for result in metrics) / max(1, tp)
    idtp, idfp, idfn = (counts(key) for key in ("idtp", "idfp", "idfn"))
    present = tp + fn
    predicted = tp + fp
    return {
        "frames": dict(frames),
        "correct_four_coverage": frames["correct_four"] / max(1, frames["gt_four"]),
        "possible_four_coverage": frames["possibly_correct_four"]
        / max(1, frames["gt_four"]),
        "candidate_conditioned_correct_four_coverage": frames["correct_four"]
        / max(1, frames["candidate_complete_four"]),
        "idf1": 2 * idtp / max(1, 2 * idtp + idfp + idfn),
        "hota": float(np.sqrt(det * ass)),
        "ass_a": ass,
        "det_a": det,
        "id_switches": counts("id_switches"),
        "fragments": counts("fragments"),
        "wrong_player_rate": (idfp - frames["unknown_predicted"]) / max(1, predicted),
        "annotation_unknown_rate": frames["unknown_predicted"] / max(1, predicted),
        "abstain_rate": max(0, present - predicted) / max(1, present),
        "duplicate_person_in_two_slots_rate": frames["duplicate_player_frame"]
        / max(1, frames["frames"]),
        "precision_coverage": {
            name: {
                "precision": item["correct"] / max(1, item["count"]),
                "coverage": item["count"] / max(1, present),
            }
            for name, item in pc.items()
        },
        "missing_people_causes": dict(missing_causes),
        "candidate_count": sum(row["candidate_count"] for row in rows),
        "edge_count": sum(row["edge_count"] for row in rows),
        "variables": sum(solver["variables"] for row in rows for solver in row["milp"]),
        "milp_calls": sum(solver["calls"] for row in rows for solver in row["milp"]),
        "margin_calls": sum(
            solver["margin_calls"] for row in rows for solver in row["milp"]
        ),
        "margin_seconds": sum(
            t["margin_seconds"] for row in rows for t in row["milp_times"]
        ),
        "milp_seconds": sum(
            t["total_seconds"] for row in rows for t in row["milp_times"]
        ),
        "solver_status": dict(status),
        "tracking_seconds": {
            "p50": float(np.median(times)),
            "p95": float(np.quantile(times, 0.95)),
        },
        "appearance_cache_load_seconds": sum(
            row["appearance_cache_load_seconds"] for row in rows
        ),
        "new_correct_frames": sum(len(row["new_correct_frames"]) for row in rows),
        "new_wrong_frames": sum(len(row["new_wrong_frames"]) for row in rows),
        "four_measured": sum(row["frames_with_four_measured"] for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_options(parser)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--appearance-audit", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    audit = read_json(args.appearance_audit)
    if audit["checkpoint_sha256"] != CLIP_REID_CHECKPOINT_SHA:
        raise ValueError("Unexpected appearance checkpoint pin")
    inputs = inputs_from_args(args)
    cases = []
    all_pairs: defaultdict[str, list[Sample]] = defaultdict(list)
    sample_counts: dict[str, dict[str, int]] = {}
    for clip in inputs.clips(names=DEV):
        case = make_case(clip, args.ground_truth, audit)
        cases.append(case)
        pairs = calibration_pairs(case)
        sample_counts[clip.name] = {}
        for kind, samples in pairs.items():
            all_pairs[kind].extend(samples)
            sample_counts[clip.name][kind] = len(samples)
    fit = {kind: fit_balanced_logistic(samples) for kind, samples in all_pairs.items()}
    variants: dict[str, tuple[bool, bool, Calibration]] = {
        name: (a, o, calibration_for(fit, WEIGHTS[0]))
        for name, (a, o) in TERMS.items()
        if not a
    }
    variants.update(
        {f"T3_w{w:.2f}": (True, True, calibration_for(fit, w)) for w in WEIGHTS}
    )
    outcomes = {
        case.clip.name: run_cases(case, variants, args.output) for case in cases
    }
    baseline_deltas(outcomes)
    totals = {variant: aggregate(outcomes, variant) for variant in variants}
    best = max(
        WEIGHTS,
        key=lambda w: (
            totals[f"T3_w{w:.2f}"]["correct_four_coverage"],
            totals[f"T3_w{w:.2f}"]["idf1"],
            -w,
        ),
    )
    for case in cases:
        selected = outcomes[case.clip.name]
        selected.update(
            run_cases(
                case, {"T1": (True, False, calibration_for(fit, best))}, args.output
            )
        )
        selected["T3"] = selected[f"T3_w{best:.2f}"]
    baseline_deltas(outcomes)
    write_json(
        args.output / "dev.json",
        {
            "manifest_sha256": MANIFEST_SHA,
            "checksums_sha256": CHECKSUMS_SHA,
            "appearance_audit_sha256": file_sha256(args.appearance_audit),
            "ground_truth_sha256": {
                case.clip.name: file_sha256(case.reference.path) for case in cases
            },
            "pooling": json_value(POOLING),
            "fit": fit,
            "calibration_pairs": sample_counts,
            "pair_window_seconds": PAIR_WINDOW_SECONDS,
            "pair_gap_seconds": PAIR_GAP_SECONDS,
            "slope_penalty": SLOPE_PENALTY,
            "weights": WEIGHTS,
            "weight_trials": totals,
            "chosen_calibration": json_value(calibration_for(fit, best)),
            "clips": outcomes,
            "totals": {name: aggregate(outcomes, name) for name in TERMS},
            "wall_seconds": perf_counter() - start,
            "peak_process_kib": getrusage(RUSAGE_SELF).ru_maxrss,
        },
    )


if __name__ == "__main__":
    main()
