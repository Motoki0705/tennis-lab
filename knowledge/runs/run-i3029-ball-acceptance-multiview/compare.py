"""Replay the preregistered C10 selection rules and the pinned C7/C9 controls."""

import argparse
import subprocess
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import Any

import candidate_tracks
import diagnose
import evaluate
import numpy as np
import replay_inputs
from diagnose import C7, C7_FULL_PIN, C7_SUMMARY_PIN, MEIJI, load_chunks
from evaluate import (
    POINT_INFERENCE_VERSION,
    read_settings,
    resolve_profile,
    run_condition,
)
from numpy.typing import NDArray
from replay_candidates import CONDITIONS, CONTROLS, predict_chunk
from replay_inputs import (
    DATASET_ID,
    SETTINGS_PIN,
    TIMELINE_PIN,
    V5_PIN,
    ReferenceClip,
    ball_samples,
    checked_json,
    load_reference_clips,
    load_track,
    require_pin,
    select_clips,
)
from src.tennis_scene.evaluation.ball3d.acceptance import AcceptanceStage
from stage_replay import (
    SPLITS,
    audit_chunk,
    error_summary,
    load_evidence,
    measure_condition,
    observed_at_reference,
    save_evidence,
    summarize_acceptance,
)

from src.tennis_scene.analytics.ingest.v4_reader import _splits
from src.tennis_scene.evaluation.ball3d.coverage import (
    BallSamples,
    FrameInterval,
    TimedBall,
    match_donor_frames,
)
from src.tennis_scene.unsegmented.ball import load_alignment
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic

RUN = Path(__file__).resolve().parent
C9 = C7.with_name("run-i3021-ball3d-stage-diagnosis")
C9_SUMMARY_PIN = "aa686e55068518ef2e65d78e10c0c5cc679ab253f609a8293686c3ac56e8a370"
REGISTRATION = "6034fd946f3e913720632104e1817e495db57a24"
TIMELINE = Path("knowledge/runs/run-i2937-b2-ball-first-pilot/reference.json")
SETTINGS = Path("knowledge/runs/run-i2937-auto-point-rule-stream/match-settings.json")
V5 = MEIJI / "benchmarks/multiview-v5"


def git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def schedules(
    intervals: Sequence[FrameInterval],
    assignments: Mapping[str, str],
    timeline: Sequence[dict[str, Any]],
) -> list[NDArray[np.bool_]]:
    selected = select_clips(assignments, timeline, pilot=False)
    active = [np.zeros(chunk.frames, bool) for chunk in intervals]
    held_out = [np.zeros_like(mask) for mask in active]
    for rows, output in (
        (selected, active),
        ([row for row in timeline if row["split"] == "test"], held_out),
    ):
        for row in rows:
            times = row["global_start_sec"] + np.arange(row["num_frames"]) / row["fps"]
            donor, local = match_donor_frames(intervals, times)
            for index in np.unique(donor[donor >= 0]):
                output[index][local[donor == index]] = True
    if any((keep & test).any() for keep, test in zip(active, held_out, strict=True)):
        raise ValueError("Train/val and held-out clips share a detector frame")
    return active


def save_track(
    path: Path, intervals: Sequence[FrameInterval], samples: Sequence[BallSamples]
) -> str:
    fps = intervals[0].fps
    offsets = np.cumsum([0, *(item.frames for item in intervals)], dtype=np.int64)
    np.savez_compressed(
        path,
        times=intervals[0].start_sec + np.arange(offsets[-1]) / fps,
        fps=fps,
        chunk_starts=offsets[:-1],
        positions=np.concatenate([item.positions for item in samples]),
        observed=np.concatenate([item.observed for item in samples]),
        valid=np.concatenate([item.available for item in samples]),
    )
    return dual_sha256(path)


def newly_observed(
    clips: Sequence[ReferenceClip],
    donors: Sequence[TimedBall] | None,
    baseline: Sequence[TimedBall],
) -> dict[str, dict[str, Any]]:
    rows = []
    for clip in clips:
        reference = ball_samples(clip.observations)
        old = observed_at_reference(clip, baseline)
        new = observed_at_reference(clip, donors)
        use = reference.available & new.observed & ~old.observed
        errors = np.linalg.norm(
            new.positions[use].astype(np.float64) - reference.positions[use], axis=1
        )
        rows.append((clip.split, errors))
    return {
        split: error_summary(
            np.concatenate(
                [
                    errors
                    for label, errors in rows
                    if split == "train_val" or label == split
                ]
            )
        )
        for split in SPLITS
    }


def selection(
    results: Mapping[str, Any], ordered: Sequence[str]
) -> tuple[str | None, dict[str, str]]:
    baseline = results["baseline"]["train_val"]["rules"]
    annotation = results["annotation_ball"]["train_val"]["rules"][
        "terminal_and_winner"
    ]["false_confirmed_rate"]
    eligible = {}
    ranks = {}
    for index, name in enumerate(ordered):
        metrics = results[name]["train_val"]
        rules = metrics["rules"]
        combined = rules["terminal_and_winner"]
        rate = combined["false_confirmed_rate"]
        if any(
            rules[key]["correct"] <= baseline[key]["correct"]
            for key in ("terminal_cause", "winner_team")
        ):
            eligible[name] = "no_gain_in_both_correct_counts"
        elif rate is None or annotation is None:
            eligible[name] = "no_scored_decisions_for_constraint"
        elif rate > annotation + 0.10:
            eligible[name] = "false_confirmation_over_limit"
        else:
            eligible[name] = "eligible"
            continuity = metrics["serve_continuity"]["landing"]["continuous_rate"]
            ranks[name] = (
                combined["correct"],
                -1.0 if continuity is None else continuity,
                rules["attempts"]["matched"],
                -index,
            )
    return max(ranks, key=ranks.__getitem__, default=None), eligible


def check_prior_sources(c7: Mapping[str, Any], c9: Mapping[str, Any]) -> None:
    expected = c7["inputs_sha256"]
    for label, module in (
        ("replay_inputs", replay_inputs),
        ("evaluate", evaluate),
        ("candidate_tracks", candidate_tracks),
    ):
        require_pin(Path(module.__file__), expected[label])
    require_pin(Path(diagnose.__file__), c9["input_sha256"]["diagnosis_script"])
    for label in ("alignment", "ball_receipt", "media", *replay_inputs.REFERENCE_PINS):
        if c9["input_sha256"][label] != expected[label]:
            raise ValueError(f"C7 and C9 disagree on the pinned {label}")
    if (
        c9["input_sha256"]["baseline_track"]
        != c7["candidates"]["baseline"]["track_sha256"]
    ):
        raise ValueError("C7 and C9 pin different current 3D trajectories")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "detector-run",
        "alignment",
        "i935-checkpoint",
        "s3-export",
        "baseline-track",
        "score-020-track",
        "c9-evidence",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    start = perf_counter()
    if args.workers < 1 or POINT_INFERENCE_VERSION != "analytics.point_rule.v3":
        raise ValueError("Use at least one CPU worker and the frozen C3 rule")
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(Path("outputs").resolve()):
        raise ValueError("Use a new versioned directory under outputs/")

    implementation = git("rev-parse", "HEAD")
    record = git("rev-parse", "HEAD", cwd=RUN)
    bundle_files = (
        "evaluation-plan.md",
        "compare.py",
        "replay_candidates.py",
        "stage_replay.py",
        "repro.sh",
    )
    if git("status", "--porcelain", "--", "src") or git(
        "status", "--porcelain", "--", *bundle_files, cwd=RUN
    ):
        raise ValueError("Commit the reproduction code before measuring")
    if git("diff", REGISTRATION, "--", "evaluation-plan.md", cwd=RUN):
        raise ValueError("The registered protocol has changed")
    script_pins = {name: dual_sha256(RUN / name) for name in bundle_files}

    c7 = checked_json(C7 / "train-val-summary.json", C7_SUMMARY_PIN)
    c7_full = checked_json(C7 / "full-chunk-evidence.json", C7_FULL_PIN)
    c9 = checked_json(C9 / "train-val-stage-summary.json", C9_SUMMARY_PIN)
    check_prior_sources(c7, c9)
    pins = c7["inputs_sha256"]
    model_pin = c7_full["detector"]["checkpoint_sha256"]
    if model_pin != c9["input_sha256"]["i935_checkpoint"]:
        raise ValueError("C7 and C9 use different detector checkpoints")
    require_pin(args.i935_checkpoint, model_pin)
    calibration = load_alignment(args.alignment, pins["alignment"])
    if calibration.geometry is None:
        raise ValueError("The fixed calibration has no geometry")
    cameras = calibration.geometry.cameras
    if tuple(camera.camera_id for camera in cameras) != diagnose.CAMERAS:
        raise ValueError("The fixed calibration has a different camera order")
    control_pins = {name: c7["candidates"][name]["track_sha256"] for name in CONTROLS}
    tracks: dict[str, list[TimedBall] | None] = {
        "annotation_ball": None,
        "baseline": load_track(args.baseline_track, control_pins["baseline"]),
        "score-020": load_track(args.score_020_track, control_pins["score-020"]),
    }
    baseline = tracks["baseline"]
    score_020 = tracks["score-020"]
    assert baseline is not None and score_020 is not None
    controls = {"baseline": baseline, "score-020": score_020}
    print(
        "Verified the C7/C9 records, detector checkpoint, fixed calibration and both control tracks",
        flush=True,
    )

    chunks = load_chunks(args.detector_run.resolve(strict=True), c7)
    intervals = [chunk.interval for chunk in chunks]
    if [chunk.source.clip_id for chunk in chunks] != c9["chunk_order"] or any(
        [row.interval for row in track] != intervals
        for track in tracks.values()
        if track is not None
    ):
        raise ValueError("The C7 and C9 chunk clocks must match")
    manifest = checked_json(V5 / "manifest.json", V5_PIN)
    split_ids = _splits(manifest, {row["clip_id"] for row in manifest["clips"]})
    schedule = schedules(
        intervals, split_ids, checked_json(TIMELINE, TIMELINE_PIN)["clips"]
    )
    ground_truth = MEIJI / "point_outcome_gt"
    clips = load_reference_clips(
        V5,
        TIMELINE,
        args.s3_export,
        ground_truth / "terminal_cause_gt.v1.json",
        ground_truth / "observations_v1/serves.tsv",
        pilot=False,
    )
    evidence = load_evidence(args.c9_evidence, c9, clips, intervals)
    settings = read_settings(SETTINGS)
    if settings.sha256 != SETTINGS_PIN:
        raise ValueError("The C3 match settings have changed")
    profile = resolve_profile(
        dataset_id=DATASET_ID, sport_type=settings.match.to_dict()["rules"]["type"]
    )
    print(
        f"Verified {len(evidence)} C9 frame files and scheduled {sum(int(mask.sum()) for mask in schedule)} train/val donor frames",
        flush=True,
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "tracks").mkdir()

    selected_indices = [index for index, keep in enumerate(schedule) if keep.any()]
    diagnostic_rows = {
        index: np.unique(
            np.concatenate(
                [
                    clip.arrays["donor_frame"][clip.arrays["donor"] == index]
                    for clip in evidence
                ]
            )
        )
        for index in selected_indices
    }
    if any(not schedule[index][rows].all() for index, rows in diagnostic_rows.items()):
        raise ValueError("A C9 frame was outside the train/val prediction schedule")
    readout = partial(predict_chunk, cameras=cameras, condition_names=tuple(CONDITIONS))
    bundle: dict[int, dict[str, BallSamples]] = {}
    predict_start = perf_counter()
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("spawn")
    ) as pool:
        results = pool.map(
            readout,
            (chunks[index] for index in selected_indices),
            (schedule[index] for index in selected_indices),
            (diagnostic_rows[index] for index in selected_indices),
        )
        for index, prediction in zip(selected_indices, results, strict=True):
            for name in CONTROLS:
                expected = controls[name][index].samples
                actual = prediction.balls[name]
                if not (
                    np.array_equal(actual.positions, expected.positions)
                    and np.array_equal(actual.observed, expected.observed)
                ):
                    raise ValueError(
                        f"{chunks[index].source.clip_id}: {name} 3D replay differs from C7"
                    )
            audit_chunk(index, prediction, evidence)
            bundle[index] = {name: prediction.balls[name] for name in CONDITIONS}
            print(
                f"Verified {chunks[index].source.clip_id}: {len(bundle)}/{len(selected_indices)} chunks",
                flush=True,
            )
    replay_seconds = perf_counter() - predict_start

    track_pins = {}
    for name in CONDITIONS:
        parts = []
        for i, chunk in enumerate(chunks):
            if i in bundle:
                parts.append(bundle[i][name])
            else:
                n = chunk.interval.frames
                mask = np.zeros(n, bool)
                parts.append(BallSamples(np.zeros((n, 3), np.float32), mask, mask))
        path = output / "tracks" / f"{name}.npz"
        track_pins[name] = save_track(path, intervals, parts)
        tracks[name] = load_track(path, track_pins[name])
    frames = save_evidence(output / "frames", evidence, c9)
    acceptance = summarize_acceptance(evidence)
    comparisons = {}
    window_stages = {}
    additions = {}
    score_start = perf_counter()
    for name, track in tracks.items():
        comparison = run_condition(clips, track, profile, settings.match_format)
        if (
            name in c7["conditions"]
            and {split: comparison[split] for split in SPLITS} != c7["conditions"][name]
        ):
            raise ValueError(f"{name} scoring did not reproduce C7")
        comparisons[name] = comparison
        window_stages[name] = measure_condition(name, evidence, track)
        additions[name] = newly_observed(clips, track, baseline)
        print(
            f"{name} Auto: {comparison['train_val']['rules']['terminal_and_winner']}",
            flush=True,
        )
    for split in SPLITS:
        for name, section in window_stages["baseline"][split].items():
            if any(
                c9["summary"][split][name][key] != value
                for key, value in section.items()
            ):
                raise ValueError(f"{split}/{name}: 3D stage aggregates differ from C9")
    if (
        additions["score-020"]["train_val"]
        != c7["diagnostics"]["paired_position_errors"]["score-020"]["newly_observed"]
    ):
        raise ValueError("Score-020 newly observed errors differ from C7")

    chosen, eligibility = selection(comparisons, tuple(CONDITIONS))
    report = {
        "schema": "ball_acceptance_multiview.v1",
        "scope": "train_val",
        "preregistration": REGISTRATION,
        "implementation_head": implementation,
        "record_head": record,
        "point_rule": POINT_INFERENCE_VERSION,
        "input_sha256": {
            **pins,
            "c7_summary": C7_SUMMARY_PIN,
            "c7_evidence": C7_FULL_PIN,
            "c9_summary": C9_SUMMARY_PIN,
            "i935_checkpoint": model_pin,
            "baseline_track": control_pins["baseline"],
            "score_020_track": control_pins["score-020"],
        },
        "code_sha256": script_pins,
        "chunk_order": c9["chunk_order"],
        "window_order": c9["window_order"],
        "scheduled_frames": sum(int(mask.sum()) for mask in schedule),
        "replayed_chunks": len(bundle),
        "track_sha256": track_pins,
        "frame_evidence_sha256": frames,
        "frame_evidence_conditions": [*CONTROLS, *CONDITIONS],
        "acceptance_codes": {
            stage.name.lower(): int(stage) for stage in AcceptanceStage
        },
        "acceptance_losses": acceptance,
        "window_stages": window_stages,
        "newly_observed": additions,
        "conditions": comparisons,
        "eligibility": eligibility,
        "selected": chosen,
        "configurations": {name: asdict(config) for name, config in CONDITIONS.items()},
        "gpu_seconds": 0,
        "cpu_wall_seconds": perf_counter() - start,
        "chunk_replay_wall_seconds": replay_seconds,
        "scoring_wall_seconds": perf_counter() - score_start,
    }
    write_json_atomic(output / "report.json", report)
    write_json_atomic(
        output / "selection.json",
        {
            "report_sha256": dual_sha256(output / "report.json"),
            "selected": chosen,
            "config": None if chosen is None else asdict(CONDITIONS[chosen]),
            "track_sha256": None if chosen is None else track_pins[chosen],
        },
    )
    print(
        f"Train/val selection: {chosen!r}. CPU wall time: {report['cpu_wall_seconds']:.2f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
