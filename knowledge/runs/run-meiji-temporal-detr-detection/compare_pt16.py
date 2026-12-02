"""Replay the completed PT16 production jobs and publish a checked comparison."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from baseline_inputs import CODINO_CONDITIONS, legacy_evidence, open_baseline
from media_plan import media_plan, open_series
from paired_speed import steady_metrics
from pareto import ACCURACY_AXES, frontier, read_suite
from protocol import (
    BASELINE_CONDITIONS,
    BOOTSTRAP_POLICY,
    COMMON_SCORE,
    EVALUATION_BOXES,
    EVALUATION_ID,
    EVALUATION_IMAGES,
    EVALUATION_SHA256,
    SOURCE_SHA256,
    TEMPORAL_POLICY,
)
from run_sequence import _fixed_archive, _select, execution
from score_baselines import _verify_published_score, open_reference
from sequence_outputs import read_condition
from temporal_conditions import CONDITIONS, DECISION

from src.tennis_scene.evaluation.player_pose.bundle import pinned_file
from src.tennis_scene.evaluation.player_pose.detection_bootstrap import compare_recall
from src.tennis_scene.evaluation.player_pose.temporal_detection import (
    DetectionEvaluation,
    TemporalReference,
    evaluate_detections,
    summarize_residuals,
)
from src.utils.checksum import dual_sha256
from src.utils.io import json_value, write_json_atomic

EXECUTION_HEAD = "6227a0b9a5e9028a3792fa9acfd458b8aa106893"
MODES = ("official", "score_ge_0_50")
STANDARD = ("taq-pt16-stride1", "memotr-pt16-stride1")
CODINO_REPORT_HEAD = "26ce556ada5a006bc868172f0e5609a1446298a3"
CODINO_REPORT_PATH = "knowledge/runs/run-meiji-codetr-dinov3-detection/comparison/trt16-full-cohort-evidence.json"
CODINO_REPORT_SHA256 = (
    "ef5e4d5e59152bd8ca1b11e5d81c1046f91eabc78443236781583ff19ac3edb2"
)
PT16 = {name: case for name, case in CONDITIONS.items() if case.backend == "pt16"}


def _read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _pin(root: Path, path: Path, digest: str | None = None) -> dict[str, Any]:
    return {
        "path": path.resolve().relative_to(root.resolve()).as_posix(),
        "sha256": digest or dual_sha256(path),
        "bytes": path.stat().st_size,
    }


def _queue_job(
    queue: Path,
    job_id: str,
    directory: Path,
    resource: str,
    *,
    execution_head: str = EXECUTION_HEAD,
) -> dict[str, Any]:
    name = job_id.removesuffix(".job")
    repro = queue / "repro" / name
    snapshot = _read(repro / "run.json")
    if (
        not (queue / "done" / job_id).is_file()
        or snapshot["run_id"] != name
        or str(snapshot["issue"]) != "2707"
        or snapshot["commit"] != execution_head
        or snapshot["resource"] != resource
        or any(
            (repro / f).stat().st_size for f in ("git_status.txt", "uncommitted.patch")
        )
        or not Path((repro / "output_dir.txt").read_text().strip()).samefile(directory)
    ):
        raise ValueError(f"Unexpected or incomplete queue evidence for {job_id}")
    return {
        "job_id": job_id,
        "state": "done",
        "resource": resource,
        "started_at": snapshot["captured_at"],
        "log": _pin(queue, queue / "logs" / f"{name}.log"),
        "repro": _pin(queue, repro / "run.json"),
    }


def _controls(
    reference: TemporalReference, args: argparse.Namespace
) -> tuple[dict[str, dict[str, DetectionEvaluation]], dict[str, Any]]:
    _, records = legacy_evidence()
    scores = _read(args.baselines)
    if (
        scores["evaluation"]
        != {
            "id": EVALUATION_ID,
            "manifest_sha256": EVALUATION_SHA256,
        }
        or scores["scoring_images"] != EVALUATION_IMAGES
    ):
        raise ValueError("Unexpected archived baseline cohort")
    modes: dict[str, dict[str, DetectionEvaluation]] = {mode: {} for mode in MODES}
    for model, backend in (*BASELINE_CONDITIONS, *CODINO_CONDITIONS):
        name = f"{model}/{backend}"
        rows = open_baseline(
            model,
            backend,
            set(reference.frames),
            args.artifacts,
            codino=args.codino,
            legacy_records=records,
        )
        for mode, threshold in zip(MODES, (None, COMMON_SCORE), strict=True):
            result = evaluate_detections(
                reference, rows.predictions, min_score=threshold
            )
            previous = "published_rows" if threshold is None else mode
            expected = dict(scores["conditions"][name]["diagnostics"][previous])
            expected.pop("residuals_with_all_conditions_matched")
            if expected != json_value(result.report):
                raise ValueError(f"Baseline score replay differs for {name}/{mode}")
            modes[mode][name] = result
        _verify_published_score(
            rows.receipt, modes["official"][name], modes[MODES[1]][name]
        )
    return modes, scores["conditions"]


def _read_temporal(
    reference: TemporalReference,
    args: argparse.Namespace,
    jobs: Mapping[str, str],
    *,
    names: Sequence[str] = tuple(PT16),
    execution_head: str = EXECUTION_HEAD,
) -> tuple[dict[str, dict[str, DetectionEvaluation]], dict[str, Any]]:
    series = open_series(args.cohort, args.source)
    plans = {
        stride: media_plan(series, stride)
        for stride in {CONDITIONS[name].stride for name in names}
    }
    modes: dict[str, dict[str, DetectionEvaluation]] = {mode: {} for mode in MODES}
    evidence = {}
    for name in names:
        condition = CONDITIONS[name]
        root = args.production / "accuracy" / name
        job = _queue_job(
            args.queue, jobs[name], root, "half", execution_head=execution_head
        )
        archive = read_condition(
            root / "sequence", expected_frames=set(reference.frames)
        )
        _fixed_archive(archive)
        held = archive.receipt
        score_path = root / "accuracy.json"
        score = _read(score_path)
        sequence_pin = _pin(root, root / "sequence/receipt.json")
        usage = {
            key: float(value) if key == "wall_seconds" else int(value)
            for key, value in (
                line.split("=")
                for line in (root / "host-usage.txt").read_text().splitlines()
            )
        }
        if (
            score["condition"] != name
            or score["scoring_images"] != EVALUATION_IMAGES
            or score["evaluation"] != plans[condition.stride]["evaluation"]
            or score["temporal_policy"] != json_value(asdict(TEMPORAL_POLICY))
            or held["settings"]["condition"] != name
            or held["input"] != plans[condition.stride]
            or held["model_id"] != condition.model
            or held["backend"] != condition.backend
            or held["provenance"]["execution_head"] != execution_head
            or held["provenance"]["execution_tracked_changes"]
            or score["scoring_execution"]["execution_head"] != execution_head
            or score["scoring_execution"]["execution_tracked_changes"]
            or score["sequence_receipt_sha256"] != sequence_pin["sha256"]
            or usage["exit_code"] != 0
        ):
            raise ValueError(f"Unexpected production cohort or receipt for {name}")
        for stream in ("raw", "observed_tracks"):
            for mode in MODES:
                saved = score["diagnostics"][stream][mode]
                expected_score = (
                    COMMON_SCORE
                    if mode == MODES[1]
                    else score["official_thresholds"]["birth"]
                    if stream == "raw"
                    else None
                )
                if saved["score_floor_inclusive"] != expected_score:
                    raise ValueError(
                        f"Unexpected score floor for {name}/{stream}/{mode}"
                    )
                predictions, ids = _select(archive, stream, expected_score)
                result = evaluate_detections(reference, predictions, track_ids=ids)
                if json_value(result.report) != saved["temporal"]:
                    raise ValueError(
                        f"Temporal score replay differs for {name}/{stream}/{mode}"
                    )
                modes[mode][f"{name}/{stream}"] = result
        evidence[name] = {
            **job,
            "input_frames": held["input"]["images"],
            "input_stride": condition.stride,
            "series": len(held["series"]),
            "host_usage": usage,
            "detector": held["settings"]["detector"],
            "native_track_rows_by_origin": score["native_track_rows_by_origin"],
            "artifacts": {
                "scores": _pin(root, score_path),
                "sequence": sequence_pin,
                "host_usage": _pin(root, root / "host-usage.txt"),
                **{
                    key: _pin(root, root / "sequence" / entry["path"], entry["sha256"])
                    for key, entry in {
                        **held["outputs"],
                        "sidecar": held["rows"],
                    }.items()
                },
            },
        }
        if condition.backend == "trt16":
            evidence[name]["backend_assets"] = {
                key: held["provenance"][key]
                for key in ("engine_plan_sha256", "parity_receipt_sha256", "export")
            }
        print(f"Replayed {name} and verified its three archive hashes", flush=True)
    return modes, evidence


def _score_row(
    name: str, mode: str, result: DetectionEvaluation, baseline_names: set[str]
) -> dict[str, Any]:
    report = result.report
    strata = report["strata"]
    summary = report["temporal_by_start_or_end_stratum"]["overall"]
    misses = summary["miss_runs"]
    partial = summary["reference_state_recovery"]["partial_occlusion"]
    identity = report["identity"] or {}
    condition, stream = (
        (name, "detection") if name in baseline_names else name.rsplit("/", 1)
    )
    policy = (
        "公式出力（cutoffなし）"
        if mode == "official" and condition.startswith("codino-")
        else mode
    )
    return {
        "condition": condition,
        "stream": stream,
        "score_policy": policy,
        "status": "measured",
        "reference_boxes": strata["overall"]["references"],
        **{
            f"{group}_recall_{iou.replace('.', '_')}": strata[group]["recall"][iou]
            for group in (
                "overall",
                "small",
                "overlap",
                "likely_occlusion",
                "crossing",
                "motion_fast",
                "image_edge",
            )
            for iou in ("0.50", "0.75")
        },
        "completed_miss_runs": misses["completed"],
        "left_censored_miss_runs": misses["left_censored"],
        "right_censored_miss_runs": misses["right_censored"],
        "miss_run_scoring_points_p95": misses["missed_scoring_samples"]["p95"],
        "miss_to_hit_seconds_p95": misses["seconds_first_miss_to_next_hit"]["p95"],
        "partial_occlusion_recovery_opportunities": partial["opportunities"],
        "partial_occlusion_recovery_censored": partial["right_censored"],
        "partial_occlusion_recovery_seconds_p95": partial["seconds_to_hit"]["p95"],
        **report["crossing"],
        "duplicate_matches": report["duplicates"][
            "matched_players_with_duplicate_candidates"
        ],
        "center_residual_p95_bbox_heights": summary["residuals"][
            "center_displacement_error_in_heights"
        ]["p95"],
        "width_residual_p95_log_ratio": summary["residuals"][
            "absolute_delta_log_width_ratio"
        ]["p95"],
        "height_residual_p95_log_ratio": summary["residuals"][
            "absolute_delta_log_height_ratio"
        ]["p95"],
        **{
            key: identity.get(key)
            for key in (
                "switches",
                "adjacent_matched_transitions_with_id",
                "fragmentations",
                "between_match_intervals_with_id",
                "recapture_id_changes",
                "matched_observations_with_id",
                "id_consistency",
            )
        },
    }


def _compare(
    reference: TemporalReference,
    controls: Mapping[str, Mapping[str, DetectionEvaluation]],
    temporal: Mapping[str, Mapping[str, DetectionEvaluation]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    groups = tuple(group for group in reference.groups if group != "motion_unknown")
    bootstrap, rows = {}, []
    for mode in MODES:
        baseline = controls[mode]
        candidates = temporal[mode]
        all_cases = {**baseline, **candidates}
        comparison = compare_recall(
            reference,
            {name: value.hits for name, value in all_cases.items()},
            baseline.keys(),
            groups,
            BOOTSTRAP_POLICY,
        )
        sensitivities = {}
        for standard in STANDARD:
            model = PT16[standard].model
            for stream in ("raw", "observed_tracks"):
                views = {
                    name: candidates[f"{name}/{stream}"].hits
                    for name, case in PT16.items()
                    if case.model == model
                }
                sensitivities[f"{standard}/{stream}"] = compare_recall(
                    reference, views, [standard], groups, BOOTSTRAP_POLICY
                )
        best = comparison["strata"]["overall"]["recall_by_iou"]["0.50"]["baseline"]
        bootstrap[mode] = {
            "versus_best_single_frame": comparison,
            "within_model": sensitivities,
            "joint_residuals_with_best_overall_0_50": {
                "baseline": best,
                "conditions": {
                    name: {
                        "candidate": summarize_residuals(
                            reference,
                            value.matched_boxes,
                            common_hits=baseline[best].hits[:, 0] & value.hits[:, 0],
                        ),
                        "baseline": summarize_residuals(
                            reference,
                            baseline[best].matched_boxes,
                            common_hits=baseline[best].hits[:, 0] & value.hits[:, 0],
                        ),
                    }
                    for name, value in candidates.items()
                },
            },
        }
        rows.extend(
            _score_row(name, mode, value, set(baseline))
            for name, value in all_cases.items()
        )
    return bootstrap, rows


def _external_diagnostics() -> dict[str, Any]:
    payload = subprocess.check_output(
        ["git", "show", f"{CODINO_REPORT_HEAD}:{CODINO_REPORT_PATH}"]
    )
    if sha256(payload).hexdigest() != CODINO_REPORT_SHA256:
        raise ValueError(
            "Co-DINO diagnostic evidence differs from the pinned publication"
        )
    report = json.loads(payload)
    return {
        "codino_source": {
            "commit": CODINO_REPORT_HEAD,
            "path": CODINO_REPORT_PATH,
            "sha256": CODINO_REPORT_SHA256,
        },
        "conditions": {
            f"{name}/trt16": {
                "status": "parity不合格・診断点",
                "official_recall": row["accuracy"]["recall_by_iou"],
                "score_ge_0_50_recall": row["accuracy"]["recall_by_min_score"]["0.5"],
                "references": row["accuracy"]["references"],
                "official_small_recall": row["accuracy"]["small"]["recall_by_iou"],
                "predictions": row["predictions"],
                "fixed_96_image_p50_ms": row["speed"]["stage_wall_p50_ms"],
                "parity_iou_p05": row["full_cohort_parity"]["score_ge_0_50"]["metrics"][
                    "iou_p05"
                ],
            }
            for name, row in report["models"].items()
        }
        | {
            "dinov3-7b": {"status": "RTX 5060 Ti では実行不能（VRAM超過）"},
            "arudet": {"status": "公開資産なし・未実測"},
            "motiondetr": {"status": "公開資産なし・未実測"},
        },
    }


def _external_rows(conditions: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name, details in conditions.items():
        base = {"condition": name, "stream": "detection", "status": details["status"]}
        if "official_recall" not in details:
            rows.append({**base, "score_policy": None})
            continue
        for mode in ("公式出力（cutoffなし）", MODES[1]):
            key = "official_recall" if mode != MODES[1] else "score_ge_0_50_recall"
            rows.append(
                {
                    **base,
                    "score_policy": mode,
                    "reference_boxes": details["references"],
                    "overall_recall_0_50": details[key]["0.50"],
                    "overall_recall_0_75": details[key]["0.75"],
                    "small_recall_0_50": details["official_small_recall"]["0.50"]
                    if mode != MODES[1]
                    else None,
                    "small_recall_0_75": details["official_small_recall"]["0.75"]
                    if mode != MODES[1]
                    else None,
                }
            )
    return rows


def _paired(
    root: Path, queue: Path, job_id: str, scores: list[dict[str, Any]]
) -> dict[str, Any]:
    evidence = _queue_job(queue, job_id, root, "all")
    suite_path = root / "suite.json"
    suite = _read(suite_path)
    job, eligible, excluded = read_suite(suite_path, job_id.removesuffix(".job"))
    plan = suite["plan"]
    if plan["execution_head"] != EXECUTION_HEAD or plan["trt16"]:
        raise ValueError("Unexpected paired timing HEAD or additional temporal backend")
    score_by_case = {
        row["condition"]: row
        for row in scores
        if row["stream"] != "observed_tracks" and row["score_policy"] == MODES[1]
    }
    measurements, rows = {}, {}
    loads: list[float] = []
    commands: Counter[str] = Counter()
    for name in plan["conditions"]:
        selection = suite["conditions"][name]
        if selection["status"] != "ok" or selection["job_id"] != job:
            raise ValueError(f"Missing a same-job measurement for {name}")
        path = pinned_file(root, selection["receipt"])
        receipt = _read(path)
        stats = steady_metrics(receipt, name, plan)
        if stats != selection["stage_wall"]:
            raise ValueError(f"Selected timing changed for {name}")
        attempts = []
        for attempt_path in sorted((root / name).glob("attempt-*/attempt.json")):
            attempt = _read(attempt_path)
            if attempt["condition"] != name or attempt["job_id"] != job:
                raise ValueError(
                    f"Attempt belongs to a different case or job: {attempt_path}"
                )
            attempts.append(
                {
                    "attempt": attempt["attempt"],
                    "status": attempt["status"],
                    "load": attempt["load"],
                    "record": _pin(root, attempt_path),
                    "log": _pin(root, root / attempt["log"]),
                    "receipt": _pin(root, pinned_file(root, attempt["receipt"]))
                    if "receipt" in attempt
                    else None,
                }
            )
            for sample in attempt["cpu_samples"]:
                if "external_cpu_cores" in sample:
                    loads.append(sample["external_cpu_cores"])
                for process in sample.get("external_top", ()):
                    commands[process["command"]] += process["cpu_cores"]
        if len(attempts) not in (1, 2) or selection["attempt"] not in {
            a["attempt"] for a in attempts
        }:
            raise ValueError(f"Unexpected attempts for {name}")
        values = score_by_case[name]
        measured = {
            "recall_0_50": values["overall_recall_0_50"],
            "recall_0_75": values["overall_recall_0_75"],
            "small_recall_0_50": values["small_recall_0_50"],
            "ms_per_frame": stats["p50_ms_per_item"],
        }
        short = receipt["short"]
        measurements[name] = {
            **measured,
            "steady_wall_p95_ms": stats["p95_ms_per_item"],
            "nvml_sampled_peak_delta_bytes": short["nvml_sampled_peak_delta_bytes"],
            "torch_peak_reserved_bytes": short["torch_peak_reserved_bytes"],
            "lookahead_source_frames": receipt.get("boundary", {}).get(
                "lookahead_source_frames", 0
            ),
            "long_series": {
                key: receipt["long"][key]
                for key in (
                    "processed_frames",
                    "first_output_ms_from_reset_start",
                    "whole_window_ms",
                    "nvml_sampled_peak_delta_from_before_reset_bytes",
                    "memory_change_after_first_30_frames",
                )
            }
            if "long" in receipt
            else None,
            "load": selection["load"],
            "receipt": _pin(root, path, selection["receipt"]["sha256"]),
            "attempts": attempts,
        }
        if name in eligible:
            rows[name] = measured
    for name in score_by_case.keys() - measurements.keys():
        excluded[name] = "no_comparable_speed"
    return {
        "schema": "meiji_temporal_detection_pareto_v1",
        "status": "measured" if rows else "no_eligible_pairs",
        "queue": evidence,
        "speed_manifest_sha256": plan["manifest_sha256"],
        "suite": _pin(root, suite_path),
        "score_policy": "raw person score >= 0.50",
        "speed_statistic": "synchronized 300-sample steady wall p50 ms per frame",
        "load_policy": plan["load_policy"],
        "cpu_load_summary": {
            "samples": len(loads),
            "median_external_cores": float(np.median(loads)) if loads else None,
            "external_top_command_core_samples": commands.most_common(5),
        },
        "measurements": measurements,
        "conditions": rows,
        "excluded": excluded,
        "frontiers": {axis: frontier(rows, (axis,)) for axis in ACCURACY_AXES},
        "joint_frontier": frontier(rows, ACCURACY_AXES),
    }


def _plot_speed(report: Mapping[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    measures = report["measurements"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), layout="constrained")
    numbers = {name: i for i, name in enumerate(measures, 1)}
    labels = ("Overall Recall@0.50", "Overall Recall@0.75", "Small-player Recall@0.50")
    for ax, metric, label in zip(axes, ACCURACY_AXES, labels, strict=True):
        for name, row in measures.items():
            color = "#b54827" if name in STANDARD else "#356797"
            x, y = row["ms_per_frame"], 100 * row[metric]
            fill = color if name in report["conditions"] else "none"
            ax.scatter(x, y, facecolors=fill, edgecolors=color, s=35, zorder=3)
            offset = (0, -11) if numbers[name] % 2 else (0, 6)
            ax.annotate(
                str(numbers[name]),
                (x, y),
                xytext=offset,
                textcoords="offset points",
                ha="center",
                fontsize=7,
            )
        accepted = [measures[name] for name in report["frontiers"][metric]]
        if accepted:
            ax.plot(
                [row["ms_per_frame"] for row in accepted],
                [100 * row[metric] for row in accepted],
                color="#2a5934",
            )
        ax.set(
            xscale="log", xlabel="Paired steady P50 (ms/frame)", ylabel=f"{label} (%)"
        )
        ax.grid(alpha=0.22)
    fig.suptitle(
        "Meiji 4cam  ·  Common person score ≥0.50\n"
        + (
            "All timing points excluded for host CPU contention"
            if not report["conditions"]
            else "Filled points qualify for the frontier"
        )
    )
    handles = [
        plt.Line2D([], [], linestyle="", label=f"{i}. {name}")
        for name, i in numbers.items()
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, fontsize=8)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "cohort",
        "source",
        "artifacts",
        "codino",
        "baselines",
        "production",
        "queue",
        "jobs",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    jobs = _read(args.jobs)
    if jobs.keys() != {*PT16, "paired"} or any(
        not name.endswith(".job") for name in jobs.values()
    ):
        raise ValueError("Require the seven accuracy job IDs and one paired job ID")
    args.output.mkdir(parents=True, exist_ok=False)
    reference = open_reference(args.cohort)
    controls, control_evidence = _controls(reference, args)
    temporal, job_evidence = _read_temporal(reference, args, jobs)
    bootstrap, rows = _compare(reference, controls, temporal)
    speed_job = _paired(args.production / "paired", args.queue, jobs["paired"], rows)
    external = _external_diagnostics()
    speed_job["excluded"].update(
        {name: row["status"] for name, row in external["conditions"].items()}
    )
    rows.extend(_external_rows(external["conditions"]))
    for row in rows:
        name = row["condition"]
        timing = speed_job["measurements"].get(name, {})
        row.update(
            paired_steady_ms_p50=timing.get("ms_per_frame"),
            paired_steady_ms_p95=timing.get("steady_wall_p95_ms"),
            paired_nvml_peak_delta_bytes=timing.get("nvml_sampled_peak_delta_bytes"),
            lookahead_source_frames=timing.get(
                "lookahead_source_frames",
                job_evidence.get(name, {}).get("detector", {}).get("lookahead_frames"),
            ),
            timing_exclusion=speed_job["excluded"].get(name),
            external_fixed_96_image_ms_p50=external["conditions"]
            .get(name, {})
            .get("fixed_96_image_p50_ms"),
        )
    write_json_atomic(args.output / "bootstrap.json", bootstrap)
    with (args.output / "comparison.csv").open(
        "x", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json_atomic(args.output / "pareto.json", speed_job)
    _plot_speed(speed_job, args.output / "paired-speed-recall.png")
    write_json_atomic(
        args.output / "pt16-evidence.json",
        {
            "schema": "meiji_temporal_detection_pt16_evidence_v1",
            "execution_head": EXECUTION_HEAD,
            "analysis": execution(),
            "decision": DECISION,
            "evaluation": {"id": EVALUATION_ID, "manifest_sha256": EVALUATION_SHA256},
            "source_manifest_sha256": SOURCE_SHA256,
            "scoring_images": EVALUATION_IMAGES,
            "eligible_reference_boxes": EVALUATION_BOXES,
            "controls": {
                name: {key: row[key] for key in ("predictions", "accuracy")}
                for name, row in control_evidence.items()
            },
            "cases": job_evidence,
            "outputs": {
                path.name: _pin(args.output, path) for path in args.output.iterdir()
            },
            "external_diagnostics": external,
        },
    )


if __name__ == "__main__":
    main()
