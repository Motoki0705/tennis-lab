"""Replay the MeMOTR TRT16 cohort and compare it with the published PT16 results."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from compare_pt16 import (
    EXECUTION_HEAD as PT16_HEAD,
)
from compare_pt16 import (
    MODES,
    _controls,
    _pin,
    _queue_job,
    _read,
    _read_temporal,
    _score_row,
)
from paired_speed import MEMOTR_TRT, QUIET_SCHEMA
from protocol import BOOTSTRAP_POLICY, EVALUATION_BOXES, EVALUATION_IMAGES
from run_sequence import execution
from score_baselines import open_reference

from src.tennis_scene.evaluation.player_pose.detection_bootstrap import compare_recall
from src.tennis_scene.evaluation.player_pose.temporal_detection import (
    DetectionEvaluation,
    TemporalReference,
    summarize_residuals,
)
from src.utils.io import write_json_atomic

EXECUTION_HEAD = "bc1ca04bbf7678d91fee76ef695f2eb3ed1d2da7"
PT16 = "memotr-pt16-stride1"
STREAMS = ("raw", "observed_tracks")


def paired_differences(
    reference: TemporalReference,
    candidates: Mapping[str, DetectionEvaluation],
    baselines: Mapping[str, DetectionEvaluation],
    groups: tuple[str, ...],
) -> dict[str, Any]:
    return compare_recall(
        reference,
        {name: value.hits for name, value in {**baselines, **candidates}.items()},
        baselines.keys(),
        groups,
        BOOTSTRAP_POLICY,
    )


def compare_mode(
    reference: TemporalReference,
    controls: Mapping[str, DetectionEvaluation],
    pt16: Mapping[str, DetectionEvaluation],
    trt16: Mapping[str, DetectionEvaluation],
) -> dict[str, Any]:
    groups = tuple(group for group in reference.groups if group != "motion_unknown")
    baseline = paired_differences(reference, trt16, controls, groups)
    best = baseline["strata"]["overall"]["recall_by_iou"]["0.50"]["baseline"]
    return {
        "versus_best_single_frame": baseline,
        "versus_memotr_pt16": {
            stream: paired_differences(
                reference,
                {MEMOTR_TRT: trt16[f"{MEMOTR_TRT}/{stream}"]},
                {PT16: pt16[f"{PT16}/{stream}"]},
                groups,
            )
            for stream in STREAMS
        },
        "joint_residuals_with_best_overall_0_50": {
            "baseline": best,
            "conditions": {
                name: {
                    role: summarize_residuals(
                        reference,
                        value.matched_boxes,
                        common_hits=conditions.hits[:, 0] & controls[best].hits[:, 0],
                    )
                    for role, value in (
                        ("candidate", conditions),
                        ("baseline", controls[best]),
                    )
                }
                for name, conditions in trt16.items()
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "cohort",
        "source",
        "artifacts",
        "codino",
        "baselines",
        "production",
        "followup",
        "pt16-evidence",
        "queue",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    evidence_pt = _read(args.pt16_evidence)
    jobs = _read(args.followup / "jobs.json")
    if (
        set(jobs) != {"execution_head", MEMOTR_TRT, "paired"}
        or jobs["execution_head"] != EXECUTION_HEAD
        or evidence_pt["execution_head"] != PT16_HEAD
        or any(
            Path(jobs[name]).name != jobs[name] or not jobs[name].endswith(".job")
            for name in (MEMOTR_TRT, "paired")
        )
    ):
        raise ValueError(
            "Unexpected execution identities for the followup or archived PT16"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    reference = open_reference(args.cohort)
    pt16, pt_job = _read_temporal(
        reference,
        args,
        {PT16: evidence_pt["cases"][PT16]["job_id"]},
        names=(PT16,),
    )
    if pt_job[PT16] != evidence_pt["cases"][PT16]:
        raise ValueError("PT16 replay differs from the recorded comparison")
    followup_case = argparse.Namespace(**(vars(args) | {"production": args.followup}))
    trt16, trt_job = _read_temporal(
        reference,
        followup_case,
        jobs,
        names=(MEMOTR_TRT,),
        execution_head=EXECUTION_HEAD,
    )
    paired_path = args.followup / "paired/suite.json"
    paired_job = _queue_job(
        args.queue,
        jobs["paired"],
        paired_path.parent,
        "all",
        execution_head=EXECUTION_HEAD,
    )
    suite = _read(paired_path)
    prerequisite = suite["prerequisite"]
    trt16_case = trt_job[MEMOTR_TRT]
    if (
        suite["schema"] != QUIET_SCHEMA
        or suite["plan"]["execution_head"] != EXECUTION_HEAD
        or suite["job_id"] != jobs["paired"].removesuffix(".job")
        or prerequisite["job_id"] != jobs[MEMOTR_TRT]
        or prerequisite["sequence_receipt_sha256"]
        != trt16_case["artifacts"]["sequence"]["sha256"]
        or prerequisite["accuracy_sha256"]
        != trt16_case["artifacts"]["scores"]["sha256"]
        or prerequisite["engine_plan_sha256"]
        != trt16_case["backend_assets"]["engine_plan_sha256"]
    ):
        raise ValueError(
            "The speed repeat did not use the verified accuracy prerequisite"
        )
    controls, control_evidence = _controls(reference, args)
    controls_pins = {
        name: {key: row[key] for key in ("predictions", "accuracy")}
        for name, row in control_evidence.items()
    }
    if controls_pins != evidence_pt["controls"]:
        raise ValueError("The controls differ from the recorded PT16 comparison")
    bootstrap = {
        mode: compare_mode(reference, controls[mode], pt16[mode], trt16[mode])
        for mode in MODES
    }
    rows = [
        _score_row(name, mode, score, set())
        for mode in MODES
        for name, score in (pt16[mode] | trt16[mode]).items()
    ]
    write_json_atomic(args.output / "bootstrap.json", bootstrap)
    with (args.output / "comparison.csv").open(
        "x", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_json_atomic(
        args.output / "evidence.json",
        {
            "schema": "meiji_temporal_detection_trt16_followup_v1",
            "evaluation": evidence_pt["evaluation"],
            "source_manifest_sha256": evidence_pt["source_manifest_sha256"],
            "execution_head": EXECUTION_HEAD,
            "pt16_execution_head": PT16_HEAD,
            "analysis": execution(),
            "scoring_images": EVALUATION_IMAGES,
            "eligible_reference_boxes": EVALUATION_BOXES,
            "controls": controls_pins,
            "cases": pt_job | trt_job,
            "paired": {
                **paired_job,
                "suite": _pin(paired_path.parent, paired_path),
                "plan": _pin(paired_path.parent, paired_path.with_name("plan.json")),
                "prerequisite": prerequisite,
            },
            "outputs": {
                path.name: _pin(args.output, path) for path in args.output.iterdir()
            },
        },
    )
    print(
        f"Verified MeMOTR PT16 and TRT16, the fixed controls and the speed gate: {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
