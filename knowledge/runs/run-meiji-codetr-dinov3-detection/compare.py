"""Compare the saved Meiji detections on the fixed cohort without model inference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from importlib import import_module
from itertools import combinations
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from src.tennis_scene.evaluation.player_pose.bundle import (
    load_manifest,
    load_reference_frames,
    pinned_file,
)
from src.tennis_scene.evaluation.player_pose.reference import BoxQuality
from src.tennis_scene.evaluation.player_pose.scoring import FrameKey, Predictions
from src.utils.checksum import dual_sha256
from src.utils.geometry.bbox import pairwise_iou
from src.utils.inference_benchmark_inputs import PinnedBenchmarkInputs
from src.utils.inference_parity import DetectionOutput, compare_detections
from src.utils.io import json_value

RUN = Path(__file__).resolve().parent
BASELINE = RUN.with_name("run-meiji-player-model-comparison")
BASELINE_MODULE = "knowledge.runs.run-meiji-player-model-comparison"
BASELINE_TABLE_SHA256 = (
    "423434643bfc4fdcb548667bfb180b0cef0d77d7043fef904f95845cfaa346f6"
)
BASELINE_EVIDENCE_SHA256 = (
    "5151012936a7f561e19c90e1bc5d0166989f6b4942f8d9a60f5fa4a269a9fe7c"
)
TEMPORAL_COMMIT = "e32943fe9033e9a4b11445e5dc8c4374fa0f9f73"
TEMPORAL_SOURCE = "src/tennis_scene/evaluation/player_pose/temporal_detection.py"
TEMPORAL_SHA256 = "e9827f889a056c5996123fe1138e0edfd4c5742156cc8ec6f66c3a4175d952eb"
COHORT_SHA256 = "3dc496513380a39d4511ff7f8711f4192eababa5109f6a0506f88a60baa70580"
BASELINES = (
    ("dino-swin-l", "pt16"),
    ("dino-swin-l", "trt16"),
    ("rfdetr-l", "pt16"),
    ("rfdetr-l", "trt16"),
    ("ecdet-l-o365", "pt16"),
    ("ecdet-x-o365", "pt16"),
    ("rtdetrv4-l", "pt16"),
    ("rtdetrv4-x", "pt16"),
)
CODINO = ("codino-swin-l", "codino-vit-l")
DINO_V3 = "dinov3-vit7b16-de"
DINO_V3_MISSING = "RTX 5060 Ti VRAM capacity (option B, 2026-12-02)"
TRT_DIAGNOSTIC = "parity_failed_diagnostic"
TRT_JOB = "0-8203828407297690898_2026-12-02T00-33-12-702309101Z_730933_i2702-codino-trt16-full-diagnostic-b1"
TRT_EXECUTION_HEAD = "6dcc5406bbd611567545b7079d2951f98f3a938e"
ECDET = ("ecdet-l-o365", "pt16")
MODES = {"published_rows": None, "score_ge_0_50": 0.50}
DIAGNOSTIC_GROUPS = (
    "overall",
    "small",
    "medium",
    "large",
    "overlap",
    "likely_occlusion",
    "image_edge",
    "crossing",
)
TIMING_LANES = (
    "stage_p50_ms",
    "stage_p95_ms",
    "model_p50_ms",
    "model_p95_ms",
    "images_per_s",
    "nvml_peak_delta_mib",
    "torch_peak_allocated_mib",
)
ACCURACY_COLUMNS = (
    "recall_50",
    "recall_75",
    "small_recall_50",
    "recall_50_score_ge_0_5",
    "recall_75_score_ge_0_5",
)


def load_temporal() -> ModuleType:
    """Load the immutable #2707 evaluator without modifying either checkout."""
    module_name = "codino_pinned_temporal_detection"
    if module_name not in sys.modules:
        source = subprocess.check_output(
            ["git", "show", f"{TEMPORAL_COMMIT}:{TEMPORAL_SOURCE}"]
        )
        if hashlib.sha256(source).hexdigest() != TEMPORAL_SHA256:
            raise ValueError("Unexpected temporal evaluator SHA-256")
        module = ModuleType(module_name)
        sys.modules[module_name] = module
        try:
            exec(
                compile(source, f"{TEMPORAL_COMMIT}:{TEMPORAL_SOURCE}", "exec"),
                module.__dict__,
            )
        except BaseException:
            del sys.modules[module_name]
            raise
    return sys.modules[module_name]


def _write_json(file: Path, data: Any) -> None:
    file.write_text(
        json.dumps(json_value(data), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n"
    )


def _write_csv(file: Path, rows: list[dict[str, Any]]) -> None:
    fields = tuple(dict.fromkeys(key for row in rows for key in row))
    with file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _pin(path: Path, *, relative_to: Path | None = None) -> dict[str, Any]:
    return {
        "path": str(path.relative_to(relative_to))
        if relative_to is not None
        else path.name,
        "bytes": path.stat().st_size,
        "sha256": dual_sha256(path),
    }


def parse_baseline_table(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        expected = csv.DictReader(handle)
        result = []
        for row in expected:
            if row["workload"] != "detection":
                continue
            model, backend = row["model_id"], row["backend"]
            parity = row["common_parity_status"] or row["parity_status"]
            conversion = ""
            if backend.startswith("trt16"):
                conversion = row["pareto_exclusion_reason"]
                if not conversion:
                    conversion = (
                        "plan built"
                        if row["accuracy_status"] == "measured"
                        else row["accuracy_reason"]
                    )
            result.append(
                {
                    "model_id": model,
                    "backend": backend,
                    "workload": "detection",
                    "source": "#2487 conditions.csv",
                    "model_score_policy": (
                        ">=0.30"
                        if model == "dino-swin-l"
                        else ">=0.25"
                        if model == "rfdetr-l"
                        else "official postprocessing"
                    ),
                    "accuracy_status": row["accuracy_status"],
                    "speed_status": row["speed_status"],
                    "conversion": conversion,
                    "parity": parity,
                    "parity_scope": row["common_parity_scope"] or row["parity_reason"],
                    "pareto_exclusion_reason": row["pareto_exclusion_reason"],
                    **{
                        field: float(row[field]) if row.get(field) else None
                        for field in (*ACCURACY_COLUMNS, *TIMING_LANES)
                    },
                }
            )
        return result


def _codino_metrics(accuracy: dict[str, Any], timing: dict[str, Any]) -> dict[str, Any]:
    wall = timing["stage_summary"]["stage_wall"]
    model_gpu = timing["stage_summary"]["model_gpu"]
    common = accuracy["recall_by_min_score"]["0.5"]
    return {
        "recall_50": accuracy["recall_by_iou"]["0.50"],
        "recall_75": accuracy["recall_by_iou"]["0.75"],
        "small_recall_50": accuracy["small"]["recall_by_iou"]["0.50"],
        "recall_50_score_ge_0_5": common["0.50"],
        "recall_75_score_ge_0_5": common["0.75"],
        "stage_p50_ms": wall["p50_ms_per_item"],
        "stage_p95_ms": wall["p95_ms_per_item"],
        "model_p50_ms": model_gpu["p50_ms_per_item"],
        "model_p95_ms": model_gpu["p95_ms_per_item"],
        "images_per_s": wall["items_per_second"],
        "nvml_peak_delta_mib": timing["nvml_peak_minus_before_load_bytes"] / 2**20,
        "torch_peak_allocated_mib": timing["torch_peak_allocated_bytes"] / 2**20,
    }


def codi_rows(stage: dict[str, Any], trt: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for model in CODINO:
        case = stage["pt16"][model]
        rows.append(
            {
                "model_id": model,
                "backend": "pt16",
                "workload": "detection",
                "source": "stage1-evidence.json",
                "model_score_policy": "official postprocessing",
                "accuracy_status": "measured",
                "speed_status": "ok",
                **_codino_metrics(case["accuracy"], case["speed"]),
                "conversion": "",
                "parity": "failed"
                if model == CODINO[0]
                else "unmeasured (CUDA FP32 OOM)",
                "parity_scope": "96-image CUDA PT32/PT16 comparison",
                "pareto_exclusion_reason": "",
            }
        )
        case = trt["models"][model]
        rows.append(
            {
                "model_id": model,
                "backend": "trt16",
                "workload": "detection",
                "source": "comparison/trt16-full-cohort-evidence.json",
                "model_score_policy": "official postprocessing",
                "accuracy_status": "measured",
                "speed_status": "ok",
                "measurement_status": TRT_DIAGNOSTIC,
                **_codino_metrics(case["accuracy"], case["speed"]),
                "conversion": "plan built (4 GiB workspace)",
                "parity": "failed",
                "parity_scope": "4-image qualification and full-cohort PT16/TRT16",
                "pareto_exclusion_reason": "TensorRT parity failed (measured diagnostic point)",
            }
        )
    for backend in ("pt16", "trt16"):
        rows.append(
            {
                "model_id": DINO_V3,
                "backend": backend,
                "workload": "detection",
                "source": "DINOV3.md",
                "model_score_policy": "official postprocessing",
                "accuracy_status": "unmeasured",
                "speed_status": "unmeasured",
                "conversion": "not built (VRAM capacity)" if backend == "trt16" else "",
                "parity": "unmeasured",
                "pareto_exclusion_reason": DINO_V3_MISSING,
            }
        )
    return rows


def pareto_points(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row["accuracy_status"] == "measured"
        and row["speed_status"] == "ok"
        and row.get("measurement_status") != TRT_DIAGNOSTIC
        and not row.get("pareto_exclusion_reason")
        and (not row["backend"].startswith("trt16") or row["parity"] == "passed")
        and all(
            row.get(field) is not None
            for field in ("stage_p50_ms", "recall_50", "recall_75")
        )
    ]


def plot(output: Path, rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    prior = import_module(f"{BASELINE_MODULE}.compare_conditions")
    points = pareto_points(rows)
    diagnostics = [
        row for row in rows if row.get("measurement_status") == TRT_DIAGNOSTIC
    ]
    figure = Figure(figsize=(10.0, 4.6), layout="constrained")
    axes = figure.subplots(1, 2)
    labels = {
        "rfdetr-l/pt16": ("RF-DETR-L", (6, 5)),
        "ecdet-l-o365/pt16": ("ECDet-L O365", (7, 6)),
        "ecdet-x-o365/pt16": ("ECDet-X O365", (7, -13)),
        "dino-swin-l/pt16": ("DINO Swin-L", (6, 7)),
        "codino-swin-l/pt16": ("Swin-L", (-35, -18)),
        "codino-vit-l/pt16": ("ViT-L", (-5, 9)),
        "codino-swin-l/trt16": ("Swin-L TRT16", (-4, -31)),
        "codino-vit-l/trt16": ("ViT-L TRT16", (-6, 16)),
    }
    frontiers = {}
    for axis, metric, threshold in zip(
        axes, ("recall_50", "recall_75"), ("0.50", "0.75"), strict=True
    ):
        frontier = prior.frontiers(
            [{**row, "recall_50": row[metric]} for row in points]
        )["detection"]
        frontiers[metric] = frontier
        ordered = sorted(
            (row for row in points if prior.condition_id(row) in frontier),
            key=lambda row: row["stage_p50_ms"],
        )
        axis.plot(
            [row["stage_p50_ms"] for row in ordered],
            [100 * row[metric] for row in ordered],
            color="#177e89",
            linewidth=1.6,
            alpha=0.7,
            zorder=1,
        )
        for row in (*points, *diagnostics):
            latency, recall = row["stage_p50_ms"], 100 * row[metric]
            added = row["model_id"] in CODINO
            diagnostic = row.get("measurement_status") == TRT_DIAGNOSTIC
            if diagnostic:
                axis.scatter(
                    latency,
                    recall,
                    marker="^",
                    s=61,
                    facecolors="none",
                    edgecolors="#64417a",
                    linewidths=1.5,
                    zorder=3,
                )
            else:
                axis.scatter(
                    latency,
                    recall,
                    marker="D" if added else "o",
                    s=45 if added else 26,
                    color="#b44a26" if added else "#476479",
                    zorder=2,
                )
            case = prior.condition_id(row)
            if (diagnostic or case in frontier) and case in labels:
                short, offset = labels[case]
                style = (
                    {
                        "ha": "right",
                        "color": "#64417a",
                        "arrowprops": {
                            "arrowstyle": "-",
                            "color": "#64417a",
                            "linewidth": 0.8,
                        },
                    }
                    if diagnostic
                    else {}
                )
                axis.annotate(
                    short,
                    (latency, recall),
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=9,
                    **style,
                )
        axis.set(
            xscale="log",
            xlim=(
                min(row["stage_p50_ms"] for row in points) * 0.85,
                max(row["stage_p50_ms"] for row in (*points, *diagnostics)) * 1.35,
            ),
            xlabel="Stage wall P50 (ms/image, log scale)",
            ylabel=f"Recall at IoU {threshold} (%)",
        )
        axis.grid(alpha=0.25)
        axis.margins(y=0.13)
    axes[0].legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                color="#476479",
                label="Published baseline",
            ),
            Line2D(
                [],
                [],
                marker="D",
                linestyle="none",
                color="#b44a26",
                label="Co-DINO PT16",
            ),
            Line2D(
                [],
                [],
                marker="^",
                linestyle="none",
                markerfacecolor="none",
                markeredgecolor="#64417a",
                label="TRT16 failed parity (diagnostic)",
            ),
            Line2D([], [], color="#177e89", label="Pareto frontier"),
        ],
        loc="lower right",
        fontsize=8,
        frameon=False,
    )
    figure.suptitle(
        "Meiji 4-camera detector accuracy and latency", fontsize=14, fontweight="bold"
    )
    figure.savefig(output, dpi=145)
    return frontiers


def prepare_reference(temporal: ModuleType, cohort: Path, doc: dict[str, Any]) -> Any:
    frames = load_reference_frames(cohort, expected_sha256=COHORT_SHA256)
    context = {}
    for clip in doc["clips"]:
        sampled = np.asarray(clip["evaluation_frames"], dtype=np.intp)
        with np.load(
            pinned_file(cohort, clip["pseudo_ground_truth"]), allow_pickle=False
        ) as data:
            quality = data["box_reasons"][:, :, sampled]
            partial = data["likely_inter_player_occlusion"][:, :, sampled].any(axis=-1)
            outside = ~data["in_image"][:, :, sampled].any(axis=-1)
            depth = data["cheirality"][:, :, sampled].sum(axis=-1)
        for camera_index, camera in enumerate(clip["camera_ids"]):
            for index, frame in enumerate(sampled):
                state_by_player = {}
                for player_index, player in enumerate(clip["player_ids"]):
                    position = (player_index, camera_index, index)
                    code = quality[position]
                    if code == BoxQuality.ELIGIBLE and partial[position]:
                        state_by_player[player] = (
                            temporal.ReferenceState.PARTIAL_OCCLUSION
                        )
                    elif code == BoxQuality.LIKELY_OCCLUDED:
                        state_by_player[player] = temporal.ReferenceState.OCCLUDED
                    elif code == BoxQuality.INSUFFICIENT_IN_IMAGE:
                        if (
                            outside[position]
                            and depth[position]
                            >= doc["reference_policy"]["min_box_joints"]
                        ):
                            state_by_player[player] = (
                                temporal.ReferenceState.OUT_OF_VIEW
                            )
                        else:
                            state_by_player[player] = (
                                temporal.ReferenceState.INSUFFICIENT_IN_IMAGE
                            )
                context[FrameKey(clip["clip_id"], camera, int(frame))] = (
                    temporal.FrameContext(
                        float(frame * 1001 / 60000),
                        (clip["width"], clip["height"]),
                        state_by_player,
                    )
                )
    policy = temporal.TemporalPolicy(
        max_sample_step=2,
        motion_cutoffs=(0.296, 1.179),
        edge_distance_px=10,
        overlap_iou=0.10,
        crossing_center_height_fraction=0.10,
        duplicate_iou=0.50,
        merged_coverage=0.70,
        merged_envelope_iou=0.50,
    )
    return temporal.prepare_reference(frames, context, policy)


def _intersection(ref: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    return np.maximum(
        np.minimum(ref[:, None, 2:], boxes[None, :, 2:])
        - np.maximum(ref[:, None, :2], boxes[None, :, :2]),
        0,
    ).prod(axis=-1)


def _matched_iou_histogram(reference: Any, result: Any) -> dict:
    keep = result.hits[:, 0]
    ref, det = reference.boxes[keep], result.matched_boxes[keep]
    intersect = np.maximum(
        np.minimum(ref[:, 2:], det[:, 2:]) - np.maximum(ref[:, :2], det[:, :2]), 0
    ).prod(axis=1)
    union = (
        (ref[:, 2:] - ref[:, :2]).prod(axis=1)
        + (det[:, 2:] - det[:, :2]).prod(axis=1)
        - intersect
    )
    edges = np.linspace(0.50, 1.00, 11)
    counts, _ = np.histogram(intersect / union, bins=edges)
    if counts.sum() != keep.sum():
        raise ValueError(
            "The matched IoU histogram must include every matched reference"
        )
    return {
        "bin_edges": edges.tolist(),
        "counts": counts.tolist(),
        "missing": int((~keep).sum()),
    }


def split_suspicions(
    ref: np.ndarray, candidates: np.ndarray, matched: np.ndarray
) -> int:
    """Count missed references covered by two disjoint, individually partial boxes."""
    if len(candidates) < 2 or matched.all():
        return 0
    overlap = _intersection(ref, candidates)
    fractions = overlap / (ref[:, 2:] - ref[:, :2]).prod(axis=1)[:, None]
    within = overlap / (candidates[:, 2:] - candidates[:, :2]).prod(axis=1)
    claimed = pairwise_iou(ref, candidates) >= 0.50
    count = 0
    for index in np.flatnonzero(~matched):
        parts = np.flatnonzero(
            (within[index] >= 0.80)
            & (fractions[index] >= 0.15)
            & (fractions[index] < 0.50)
            & ~claimed.any(axis=0)
        )
        count += any(
            fractions[index, first] + fractions[index, second] >= 0.50
            and np.any(
                np.minimum(candidates[first, 2:], candidates[second, 2:])
                <= np.maximum(candidates[first, :2], candidates[second, :2])
            )
            for first, second in combinations(parts, 2)
        )
    return count


def spatial_diagnostics(
    temporal: ModuleType, reference: Any, predictions: dict, result: Any
) -> dict[str, Any]:
    counts = dict(
        overlap_pairs=0,
        distinct_matches=0,
        merged_suspicions=0,
        split_suspected_players=0,
    )
    for key, span in reference.rows_by_frame.items():
        ref = reference.boxes[span]
        candidate = predictions[key]
        boxes = candidate.boxes_xyxy[candidate.scores >= 0.50].astype(np.float64)
        hit = result.hits[span, 0]
        counts["split_suspected_players"] += split_suspicions(ref, boxes, hit)
        pairs = np.column_stack(
            np.triu(
                pairwise_iou(ref, ref) > reference.policy.overlap_iou, k=1
            ).nonzero()
        )
        for pair in pairs:
            counts["overlap_pairs"] += 1
            if hit[pair].all():
                counts["distinct_matches"] += 1
            elif len(boxes) and temporal._merged_count(
                ref[pair], boxes, reference.policy
            ):
                counts["merged_suspicions"] += 1
    return counts


def _trt_measurements(
    args: argparse.Namespace, stage: dict, baseline: dict
) -> dict[str, Any]:
    root = args.codino_artifacts
    qualification = RUN / "trt-4gib-qualification-evidence.json"
    built = _json(qualification)["models"]
    completion = args.queue_artifacts / f"control/completions/{TRT_JOB}.json"
    repro = args.queue_artifacts / f"repro/{TRT_JOB}/repro.sh"
    record = _json(completion)
    if (
        record["job"] != f"{TRT_JOB}.job"
        or record["state"] != "done"
        or f"target commit: {TRT_EXECUTION_HEAD} " not in repro.read_text()
        or (repro.parent / "uncommitted.patch").stat().st_size
    ):
        raise ValueError("Missing clean, successful TRT16 diagnostic job evidence")
    inputs = baseline["speed_input"]
    schedule = PinnedBenchmarkInputs(
        (args.baseline_artifacts / inputs["path"]).parent,
        RUN.parents[2] / inputs["timing_protocol"]["path"],
        manifest_sha256=inputs["sha256"],
        timing_sha256=inputs["timing_protocol"]["sha256"],
    ).schedule("frames", 1)
    if (
        len(schedule.batch_ids) != 96
        or schedule.timed_ids_sha256 != stage["timed_ids_sha256"]
        or schedule.protocol.warmup != 30
    ):
        raise ValueError("Unexpected TRT16 timing inputs or warmups")

    prior = import_module(f"{BASELINE_MODULE}.compare_conditions")
    models = {}
    for model in CODINO:
        path = root / model / "trt16-parity-failed-diagnostic"
        accuracy_path, speed_path = path / "accuracy.json", path / "speed-b1.json"
        accuracy, speed = _json(accuracy_path), _json(speed_path)
        parity = built[model]["parity_receipt"]
        saved_parity = _json(pinned_file(root, parity))
        measurement_probe = {
            **saved_parity,
            "measurement_status": TRT_DIAGNOSTIC,
            "sha256": parity["sha256"],
            "reference_backend": "PT16",
        }
        plan = built[model]["plan"]
        timing = prior.summarize_timing(
            speed,
            {"model_id": model, "backend": "trt16"},
            inputs["sha256"],
            inputs["timing_protocol"]["sha256"],
            schedule,
        )
        runtime, score = accuracy["runtime"], accuracy["score"]
        detection = score["overall"]["detection"]
        small = score["by_size"]["small"]["detection"]
        memory = accuracy["nvml_used_bytes"]
        if (
            saved_parity["status"] != "failed"
            or accuracy["parity_status"] != "failed"
            or accuracy["measurement_status"] != TRT_DIAGNOSTIC
            or speed["measurement_status"] != TRT_DIAGNOSTIC
            or accuracy["trt16_vs_pt16_probe"] != measurement_probe
            or speed["case"]["settings"]["trt16_vs_pt16_probe"] != measurement_probe
            or speed["engines"]["model"]["sha256"] != plan["sha256"]
            or accuracy["weight_sha256"] != saved_parity["weight_sha256"]
            or speed["weights"]["model"]["sha256"] != accuracy["weight_sha256"]
            or runtime["job_id"] != TRT_JOB
            or runtime["batch_size"] != 1
            or score["images"] != stage["accuracy_images"]
            or detection["references"] != stage["eligible_reference_boxes"]
            or memory["samples"] != score["images"] + 2
            or memory["peak_sampled"] >= 14 * 2**30
            or memory["peak_delta"] != memory["peak_sampled"] - memory["before_load"]
            or len(speed["samples"]) != 300
        ):
            raise ValueError(
                f"Bad TRT16 diagnostic receipt or plan identity for {model}"
            )
        predictions = path / "predictions.jsonl"
        models[model] = {
            "status": TRT_DIAGNOSTIC,
            "plan": plan,
            "parity_receipt": parity,
            "accuracy_receipt": _pin(accuracy_path, relative_to=root),
            "speed_receipt": _pin(speed_path, relative_to=root),
            "predictions": {
                "path": str(predictions.relative_to(root)),
                "bytes": predictions.stat().st_size,
                "sha256": accuracy["predictions_sha256"],
            },
            "accuracy": {
                **{
                    key: detection[key]
                    for key in (
                        "recall_by_iou",
                        "recall_by_min_score",
                        "references",
                        "matched_iou",
                    )
                },
                "small": {key: small[key] for key in ("recall_by_iou", "references")},
                "images": score["images"],
                "nvml_used_bytes": memory,
            },
            "speed": {
                **{
                    key: speed[key]
                    for key in (
                        "nvml_device_peak_sampled_bytes",
                        "nvml_peak_minus_before_load_bytes",
                        "torch_peak_allocated_bytes",
                        "torch_peak_reserved_bytes",
                        "protocol",
                    )
                },
                "stage_summary": speed["summary"],
                "timed_input_ids_sha256": schedule.timed_ids_sha256,
                "sample_count": len(speed["samples"]),
                "unique_images": len(schedule.batch_ids),
                "stage_wall_p50_ms": timing["stage_p50_ms"],
            },
        }
    return {
        "schema": "meiji_codino_trt16_diagnostics_v1",
        "gpu_execution_head": TRT_EXECUTION_HEAD,
        "queue_job": record["job"],
        "queue_state": record["state"],
        "queue_exit_code": 0,
        "queue_log": _pin(
            args.queue_artifacts / f"logs/{TRT_JOB}.log",
            relative_to=args.queue_artifacts,
        ),
        "completion": _pin(completion, relative_to=args.queue_artifacts),
        "repro": _pin(repro, relative_to=args.queue_artifacts),
        "qualification_evidence": _pin(qualification),
        "parity_reference_backend": "PT16",
        "parity_candidate_backend": "TRT16",
        "models": models,
    }


def full_cohort_parity(
    pt16: dict[FrameKey, Predictions],
    trt16: dict[FrameKey, Predictions],
) -> dict[str, Any]:
    def rows(
        predictions: dict[FrameKey, Predictions], cutoff: float | None
    ) -> dict[str, DetectionOutput]:
        result = {}
        for key, row in predictions.items():
            boxes, scores = row.boxes_xyxy, row.scores
            if cutoff is not None:
                keep = scores >= cutoff
                boxes, scores = boxes[keep], scores[keep]
            result[f"{key.clip_id}/{key.camera_id}/frame_{key.source_frame:06d}"] = (
                DetectionOutput(boxes, scores)
            )
        return result

    comparisons = {}
    for mode, cutoff in MODES.items():
        result = asdict(compare_detections(rows(pt16, cutoff), rows(trt16, cutoff)))
        result["criteria"]["reference"] = "same model PT16"
        if result["metrics"].get("invalid"):
            raise ValueError(f"Invalid full-cohort PT16/TRT16 parity data for {mode}")
        comparisons[mode] = result
    return comparisons


def _condition_paths(
    args: argparse.Namespace, stage: dict, baseline: dict, trt: dict
) -> dict:
    archived = {
        (row["model_id"], row["backend"]): row for row in baseline["conditions"]
    }
    return {
        **{
            case: (
                args.baseline_artifacts,
                archived[case]["predictions"],
                archived[case]["accuracy"],
            )
            for case in BASELINES
        },
        **{
            (model, "pt16"): (
                args.codino_artifacts,
                stage["pt16"][model]["predictions"],
                next(
                    row["receipt"]
                    for row in stage["queue_jobs"]
                    if row["model"] == model and row["stage"] == "pt16-accuracy"
                ),
            )
            for model in CODINO
        },
        **{
            (model, "trt16"): (
                args.codino_artifacts,
                model_run["predictions"],
                model_run["accuracy_receipt"],
            )
            for model, model_run in trt["models"].items()
        },
    }


def _evaluate(
    temporal: ModuleType, reference: Any, paths: dict, cohort_id: str
) -> tuple:
    predictions_io = import_module(f"{BASELINE_MODULE}.prediction_rows")
    diagnostics, by_condition, overlay_predictions, common_results, parity = (
        [],
        {},
        {},
        {},
        {},
    )
    for case, (base, prediction_pin, score_pin) in paths.items():
        model, backend = case
        file = pinned_file(base, prediction_pin)
        predictions = predictions_io.read_predictions(
            file,
            predictions_io.PredictionHeader(
                cohort_id, COHORT_SHA256, model, backend, False
            ),
            expected_frames=reference.frames,
        )
        receipt = _json(pinned_file(base, score_pin))
        if receipt["predictions_sha256"] != prediction_pin["sha256"]:
            raise ValueError(
                f"Accuracy receipt and prediction hash disagree for {case}"
            )
        if model in CODINO and backend == "trt16":
            parity[model] = full_cohort_parity(
                overlay_predictions[(model, "pt16")], predictions
            )
        old = receipt["score"]["overall"]["detection"]
        report_by_mode = {}
        for mode, cutoff in MODES.items():
            value = temporal.evaluate_detections(
                reference, predictions, min_score=cutoff
            )
            report = value.report
            strata = report["strata"]
            expected_recall = (
                old["recall_by_iou"]
                if cutoff is None
                else old["recall_by_min_score"]["0.5"]
            )
            if (
                strata["overall"]["recall"] != expected_recall
                or strata["overall"]["references"] != old["references"]
            ):
                raise ValueError(
                    f"Temporal recalculation differs from published recall for {case} {mode}"
                )
            for group, row in strata.items():
                if group not in DIAGNOSTIC_GROUPS and not group.startswith(
                    ("clip/", "camera/")
                ):
                    continue
                diagnostics.append(
                    {
                        "model_id": model,
                        "backend": backend,
                        "score_policy": mode,
                        "stratum": group,
                        "references": row["references"],
                        "matched_50": row["matches"]["0.50"],
                        "matched_75": row["matches"]["0.75"],
                        "recall_50": row["recall"]["0.50"],
                        "recall_75": row["recall"]["0.75"],
                        "miss_rate": row["miss_rate_at_0.50"],
                        **{
                            f"iou_{key}": metric
                            for key, metric in row["matched_iou_at_0.50"].items()
                        },
                    }
                )
            temporal_stats = report["temporal_by_start_or_end_stratum"]
            entry = {
                "recall": strata["overall"]["recall"],
                "matched_iou_histogram": _matched_iou_histogram(reference, value),
                "miss_runs_by_first_miss_stratum": {
                    group: temporal_stats[group]["miss_runs"]
                    for group in DIAGNOSTIC_GROUPS
                },
                "crossing": report["crossing"],
                "duplicates": report["duplicates"],
            }
            if cutoff is not None:
                entry["occlusion_recovery"] = temporal_stats["overall"][
                    "reference_state_recovery"
                ]
                entry["overlap_and_split"] = spatial_diagnostics(
                    temporal, reference, predictions, value
                )
                if case in {
                    ECDET,
                    ("dino-swin-l", "pt16"),
                    *((name, "pt16") for name in CODINO),
                }:
                    overlay_predictions[case], common_results[case] = predictions, value
            report_by_mode[mode] = entry
        by_condition[f"{model}/{backend}"] = {
            "prediction": prediction_pin,
            "accuracy": score_pin,
            "modes": report_by_mode,
        }
        print(f"Verified and diagnosed {model}/{backend}", flush=True)
    return diagnostics, by_condition, overlay_predictions, common_results, parity


def _stopped_clip_context(reference: Any, results: dict) -> list[dict]:
    records = []
    for key in (
        FrameKey("video_000/clip_004", "cam3", 282),
        FrameKey("video_000/clip_028", "cam3", 641),
    ):
        span = reference.rows_by_frame.get(key)
        row = {**key._asdict(), "in_scoring_grid": span is not None}
        if span is not None:
            row["eligible_cameraside_player_ids"] = reference.frames[
                key
            ].player_ids.tolist()
            row["common_score_match_by_condition"] = {
                "/".join(case): result.hits[span, 0].tolist()
                for case, result in results.items()
            }
        records.append(row)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "cohort",
        "media",
        "baseline-artifacts",
        "codino-artifacts",
        "queue-artifacts",
        "output",
    ):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    temporal = load_temporal()
    doc = load_manifest(args.cohort, expected_sha256=COHORT_SHA256)
    reference = prepare_reference(temporal, args.cohort, doc)
    if len(reference.frames) != 6844 or len(reference.boxes) != 26276:
        raise ValueError("Unexpected fixed evaluation denominators")
    if dual_sha256(BASELINE / "conditions.csv") != BASELINE_TABLE_SHA256:
        raise ValueError("Published comparison table differs from its pin")
    baseline = _json(
        pinned_file(
            BASELINE,
            {"path": "comparison-evidence.json", "sha256": BASELINE_EVIDENCE_SHA256},
        )
    )
    if baseline["evaluation"]["sha256"] != COHORT_SHA256:
        raise ValueError("Published comparison referenced a different cohort")
    stage = _json(RUN / "stage1-evidence.json")
    trt = _trt_measurements(args, stage, baseline)
    paths = _condition_paths(args, stage, baseline, trt)
    stats, by_condition, predictions, common, parity = _evaluate(
        temporal, reference, paths, doc["benchmark_id"]
    )
    for model in CODINO:
        trt["models"][model]["full_cohort_parity"] = parity[model]
        trt["models"][model]["pt16_predictions"] = stage["pt16"][model]["predictions"]
    _write_json(args.output / "trt16-full-cohort-evidence.json", trt)
    rows = parse_baseline_table(BASELINE / "conditions.csv") + codi_rows(stage, trt)
    points = pareto_points(rows)
    eligible = {(row["model_id"], row["backend"]) for row in points}
    for row in rows:
        case = (row["model_id"], row["backend"])
        row["pareto_eligible"] = case in eligible
        name = "/".join(case)
        if name in by_condition:
            row["recall_75_score_ge_0_5"] = by_condition[name]["modes"][
                "score_ge_0_50"
            ]["recall"]["0.75"]
    _write_csv(args.output / "conditions.csv", rows)
    _write_csv(args.output / "diagnostics.csv", stats)
    frontiers = plot(args.output / "pareto-detection.png", rows)

    from comparison_overlays import render_examples

    overlays = render_examples(
        args.media, args.output, doc, reference, predictions, common
    )
    pinned_outputs = [
        _pin(args.output / name)
        for name in (
            "conditions.csv",
            "diagnostics.csv",
            "pareto-detection.png",
            "trt16-full-cohort-evidence.json",
        )
    ]
    _write_json(
        args.output / "comparison-evidence.json",
        {
            "schema": "meiji_codino_comparison_v1",
            "cohort": {
                "manifest_sha256": COHORT_SHA256,
                "images": len(reference.frames),
                "eligible_player_boxes": len(reference.boxes),
            },
            "baseline_table_sha256": BASELINE_TABLE_SHA256,
            "baseline_evidence_sha256": BASELINE_EVIDENCE_SHA256,
            "temporal_evaluator": {
                "commit": TEMPORAL_COMMIT,
                "path": TEMPORAL_SOURCE,
                "sha256": TEMPORAL_SHA256,
                "policy": vars(reference.policy),
            },
            "generators": [
                _pin(RUN / name) for name in ("compare.py", "comparison_overlays.py")
            ],
            "outputs": pinned_outputs,
            "pareto_frontiers": frontiers,
            "diagnostics": by_condition,
            "overlays": overlays,
            "issue_2636_source_frames": _stopped_clip_context(reference, common),
        },
    )


if __name__ == "__main__":
    main()
