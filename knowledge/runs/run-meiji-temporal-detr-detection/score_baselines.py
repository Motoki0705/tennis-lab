"""Score the published single-frame controls on the fixed temporal cohort."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from baseline_inputs import CODINO_CONDITIONS, legacy_evidence, open_baseline
from protocol import (
    BASELINE_CONDITIONS,
    BOOTSTRAP_POLICY,
    COMMON_SCORE,
    EVALUATION_BOXES,
    EVALUATION_ID,
    EVALUATION_IMAGES,
    EVALUATION_SHA256,
    FPS_DENOMINATOR,
    FPS_NUMERATOR,
    TEMPORAL_POLICY,
)

from src.tennis_scene.evaluation.player_pose.bundle import (
    load_manifest,
    load_reference_frames,
    pinned_file,
)
from src.tennis_scene.evaluation.player_pose.detection_bootstrap import compare_recall
from src.tennis_scene.evaluation.player_pose.reference import BoxQuality
from src.tennis_scene.evaluation.player_pose.scoring import FrameKey, score_players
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


def score_baselines(
    bundle: Path, artifacts: Path, codino: Path | None = None
) -> dict[str, Any]:
    reference = open_reference(bundle)
    evidence_sha256, records = legacy_evidence()
    expected = set(reference.frames)
    conditions = {}
    modes: dict[str, dict[str, DetectionEvaluation]] = {
        "published_rows": {},
        "score_ge_0_50": {},
    }
    additions = () if codino is None else CODINO_CONDITIONS
    for model, backend in (*additions, *BASELINE_CONDITIONS):
        condition_id = f"{model}/{backend}"
        rows = open_baseline(
            model, backend, expected, artifacts, codino=codino, legacy_records=records
        )
        replay = {}
        if (model, backend) in CODINO_CONDITIONS:
            spatial = json.loads(
                json.dumps(score_players(reference.frames, rows.predictions))
            )
            if spatial != rows.receipt["score"]:
                actual = spatial["overall"]["detection"]["recall_by_iou"]
                raise ValueError(
                    f"Co-DINO spatial score differs for {condition_id}. "
                    f"Recall {actual}, published {rows.evidence['published_recall']}"
                )
            replay = {"entire_published_score_matches": True}
        archived = evaluate_detections(reference, rows.predictions)
        common = evaluate_detections(
            reference, rows.predictions, min_score=COMMON_SCORE
        )
        _verify_published_score(rows.receipt, archived, common)
        modes["published_rows"][condition_id], modes["score_ge_0_50"][condition_id] = (
            archived,
            common,
        )
        conditions[condition_id] = {
            "predictions": rows.evidence["predictions"],
            "accuracy": rows.evidence["accuracy"],
            **{
                key: rows.evidence[key]
                for key in (
                    "provenance",
                    "score_policy",
                    "soft_nms_min_decayed_score",
                    "added_score_cutoff",
                )
                if key in rows.evidence
            },
            **replay,
            "diagnostics": {},
        }
        print(
            f"Verified and scored {condition_id} ({len(rows.predictions)} scoring images)",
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
        "scoring_script_sha256": {
            name: dual_sha256(Path(__file__).with_name(name))
            for name in ("score_baselines.py", "baseline_inputs.py")
        },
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


def comparison_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name, entry in sorted(report["conditions"].items()):
        for mode, diagnostic in entry["diagnostics"].items():
            strata = diagnostic["strata"]
            temporal = diagnostic["temporal_by_start_or_end_stratum"]["overall"]
            misses = temporal["miss_runs"]
            rows.append(
                {
                    "condition": name,
                    "score_policy": mode,
                    "recall_iou_0_50": strata["overall"]["recall"]["0.50"],
                    "recall_iou_0_75": strata["overall"]["recall"]["0.75"],
                    "small_recall_iou_0_50": strata["small"]["recall"]["0.50"],
                    "miss_runs_completed": misses["completed"],
                    "miss_runs_all": misses["all_runs"],
                    "miss_run_p95_scoring_samples": misses["missed_scoring_samples"][
                        "p95"
                    ],
                    "miss_to_hit_p95_sec": misses["seconds_first_miss_to_next_hit"][
                        "p95"
                    ],
                    "occluded_recovery_p95_sec": temporal["reference_state_recovery"][
                        ReferenceState.OCCLUDED.value
                    ]["seconds_to_hit"]["p95"],
                    "crossing_independent_pairs": diagnostic["crossing"][
                        "independent_box_pair_samples"
                    ],
                    "crossing_pair_samples": diagnostic["crossing"]["pair_samples"],
                    "duplicate_matches": diagnostic["duplicates"][
                        "matched_players_with_duplicate_candidates"
                    ],
                    "paired_center_residual_p95_bbox_heights": diagnostic[
                        "residuals_with_all_conditions_matched"
                    ]["center_displacement_error_in_heights"]["p95"],
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument(
        "--codino", type=Path, help="Hash-verified Co-DINO stage 1 copy"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table", type=Path)
    args = parser.parse_args()
    for path in (args.output, args.table):
        if path is not None and path.exists():
            raise FileExistsError(path)
    if args.output == args.table:
        raise ValueError("Use different paths for JSON and CSV output")
    report = score_baselines(args.cohort, args.artifacts, args.codino)
    write_json_atomic(args.output, report)
    if args.table is not None:
        rows = comparison_rows(report)
        args.table.parent.mkdir(parents=True, exist_ok=True)
        with args.table.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
