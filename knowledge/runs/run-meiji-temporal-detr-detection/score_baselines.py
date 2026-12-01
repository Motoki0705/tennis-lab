"""Apply the fixed temporal diagnostics to the eight published single-frame conditions."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from protocol import (
    BASELINE_CONDITIONS,
    BASELINE_RUN,
    BOOTSTRAP_POLICY,
    COMMON_SCORE,
    EVALUATION_BOXES,
    EVALUATION_ID,
    EVALUATION_IMAGES,
    EVALUATION_SHA256,
    FPS_DENOMINATOR,
    FPS_NUMERATOR,
    TEMPORAL_POLICY,
    prediction_rows,
)

from src.tennis_scene.evaluation.player_pose.bundle import (
    load_manifest,
    load_reference_frames,
    pinned_file,
)
from src.tennis_scene.evaluation.player_pose.detection_bootstrap import compare_recall
from src.tennis_scene.evaluation.player_pose.reference import BoxQuality
from src.tennis_scene.evaluation.player_pose.scoring import FrameKey
from src.tennis_scene.evaluation.player_pose.temporal_detection import (
    DetectionEvaluation,
    FrameContext,
    ReferenceState,
    TemporalReference,
    evaluate_detections,
    prepare_reference,
    summarize_residuals,
)
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic


def _frame_context(bundle: Path) -> dict[FrameKey, FrameContext]:
    manifest = load_manifest(bundle, expected_sha256=EVALUATION_SHA256)
    contexts = {}
    for clip in manifest["clips"]:
        frames = np.asarray(clip["evaluation_frames"], dtype=np.intp)
        with np.load(
            pinned_file(bundle, clip["pseudo_ground_truth"]), allow_pickle=False
        ) as data:
            quality = data["box_reasons"][:, :, frames]
            partial = data["likely_inter_player_occlusion"][:, :, frames].any(axis=-1)
            outside = ~data["in_image"][:, :, frames].any(axis=-1)
            depth = data["cheirality"][:, :, frames].sum(axis=-1)
        for cam_index, camera in enumerate(clip["camera_ids"]):
            for index, frame in enumerate(frames):
                states = {}
                for player_index, player in enumerate(clip["player_ids"]):
                    position = (player_index, cam_index, index)
                    quality_code = quality[position]
                    if quality_code == BoxQuality.ELIGIBLE and partial[position]:
                        states[player] = ReferenceState.PARTIAL_OCCLUSION
                    elif quality_code == BoxQuality.LIKELY_OCCLUDED:
                        states[player] = ReferenceState.OCCLUDED
                    elif quality_code == BoxQuality.INSUFFICIENT_IN_IMAGE:
                        states[player] = (
                            ReferenceState.OUT_OF_VIEW
                            if outside[position]
                            and depth[position]
                            >= manifest["reference_policy"]["min_box_joints"]
                            else ReferenceState.INSUFFICIENT_IN_IMAGE
                        )
                contexts[FrameKey(clip["clip_id"], camera, int(frame))] = FrameContext(
                    float(frame * FPS_DENOMINATOR / FPS_NUMERATOR),
                    (clip["width"], clip["height"]),
                    states,
                )
    return contexts


def open_reference(bundle: Path) -> TemporalReference:
    references = load_reference_frames(bundle, expected_sha256=EVALUATION_SHA256)
    if (
        len(references) != EVALUATION_IMAGES
        or sum(len(frame.player_ids) for frame in references.values())
        != EVALUATION_BOXES
    ):
        raise ValueError("Unexpected size of fixed player reference")
    return prepare_reference(references, _frame_context(bundle), TEMPORAL_POLICY)


def _verify_published_score(
    receipt: dict[str, Any],
    archived: DetectionEvaluation,
    common: DetectionEvaluation,
) -> None:
    old = receipt["score"]["overall"]["detection"]
    for report, original in (
        (archived, old["recall_by_iou"]),
        (common, old["recall_by_min_score"]["0.5"]),
    ):
        observed = report.report["strata"]["overall"]
        if (
            observed["references"] != old["references"]
            or observed["recall"] != original
        ):
            raise ValueError(
                "Temporal matching disagrees with the published overall score"
            )


def score_baselines(bundle: Path, artifacts: Path) -> dict[str, Any]:
    reference = open_reference(bundle)
    path = BASELINE_RUN / "comparison-evidence.json"
    evidence_sha256 = dual_sha256(path)
    evidence = json.loads(path.read_bytes())
    if (
        evidence["evaluation"]["id"] != EVALUATION_ID
        or evidence["evaluation"]["sha256"] != EVALUATION_SHA256
    ):
        raise ValueError("Baseline evidence uses a different scoring cohort")
    records = {(row["model_id"], row["backend"]): row for row in evidence["conditions"]}
    expected = set(reference.frames)
    conditions = {}
    modes: dict[str, dict[str, DetectionEvaluation]] = {
        "published_rows": {},
        "score_ge_0_50": {},
    }
    for model, backend in BASELINE_CONDITIONS:
        condition_id = f"{model}/{backend}"
        record = records[model, backend]
        pin = record["predictions"]
        predictions = prediction_rows.read_predictions(
            pinned_file(artifacts, pin),
            prediction_rows.PredictionHeader(
                EVALUATION_ID, EVALUATION_SHA256, model, backend, False
            ),
            expected_frames=expected,
        )
        receipt = json.loads(pinned_file(artifacts, record["accuracy"]).read_bytes())
        if receipt["predictions_sha256"] != pin["sha256"]:
            raise ValueError(
                f"Accuracy receipt and prediction hash disagree for {condition_id}"
            )
        archived = evaluate_detections(reference, predictions)
        common = evaluate_detections(reference, predictions, min_score=COMMON_SCORE)
        _verify_published_score(receipt, archived, common)
        modes["published_rows"][condition_id], modes["score_ge_0_50"][condition_id] = (
            archived,
            common,
        )
        conditions[condition_id] = {
            "predictions": pin,
            "accuracy": record["accuracy"],
            "diagnostics": {},
        }
        print(
            f"Verified and scored {condition_id} ({len(predictions)} scoring images)",
            flush=True,
        )

    comparisons = {}
    groups = tuple(name for name in reference.groups if name != "motion_unknown")
    for mode, evaluations in modes.items():
        common_hits = np.logical_and.reduce(
            [result.hits[:, 0] for result in evaluations.values()]
        )
        comparisons[mode] = compare_recall(
            reference,
            {name: result.hits for name, result in evaluations.items()},
            evaluations.keys(),
            groups,
            BOOTSTRAP_POLICY,
        )
        for name, result in evaluations.items():
            conditions[name]["diagnostics"][mode] = {
                **result.report,
                "residuals_with_all_conditions_matched": summarize_residuals(
                    reference,
                    result.matched_boxes,
                    common_hits=common_hits,
                ),
            }

    return {
        "schema": "meiji_temporal_detection_baselines_v1",
        "execution_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "execution_tracked_changes": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"]
            )
        ),
        "evaluation": {"id": EVALUATION_ID, "manifest_sha256": EVALUATION_SHA256},
        "comparison_evidence_sha256": evidence_sha256,
        "scoring_images": len(expected),
        "temporal_policy": asdict(TEMPORAL_POLICY),
        "limitations": {
            "native_frame_miss_runs": None,
            "native_frame_miss_runs_reason": "The reference has no three consecutive eligible source frames for a player and camera.",
            "physical_reappearance_delay": None,
            "physical_reappearance_delay_reason": "The scoring grid and reference masks leave physical reappearance times unknown.",
            "published_rows": "Candidate scores and extraction floors follow each published adapter.",
        },
        "conditions": conditions,
        "recall_comparisons": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json_atomic(args.output, score_baselines(args.cohort, args.artifacts))


if __name__ == "__main__":
    main()
