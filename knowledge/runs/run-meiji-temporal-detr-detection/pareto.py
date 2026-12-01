"""Compute continuous-input speed and recall frontiers at the common score cutoff."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from math import isfinite
from pathlib import Path
from typing import Any

from paired_speed import SCHEMA, steady_metrics
from protocol import EVALUATION_ID, EVALUATION_IMAGES, EVALUATION_SHA256

from src.tennis_scene.evaluation.player_pose.bundle import pinned_file
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic

ACCURACY_AXES = ("recall_0_50", "recall_0_75", "small_recall_0_50")


def frontier(rows: Mapping[str, Mapping[str, float]], axes: Sequence[str]) -> list[str]:
    def dominates(first: Mapping[str, float], second: Mapping[str, float]) -> bool:
        return (
            first["ms_per_frame"] <= second["ms_per_frame"]
            and all(first[axis] >= second[axis] for axis in axes)
            and (
                first["ms_per_frame"] < second["ms_per_frame"]
                or any(first[axis] > second[axis] for axis in axes)
            )
        )

    return sorted(
        (
            name
            for name, row in rows.items()
            if not any(dominates(other, row) for other in rows.values())
        ),
        key=lambda name: (rows[name]["ms_per_frame"], name),
    )


def _cohort(report: Mapping[str, Any], schema: str) -> None:
    if (
        report["schema"] != schema
        or report["evaluation"]
        != {"id": EVALUATION_ID, "manifest_sha256": EVALUATION_SHA256}
        or report["scoring_images"] != EVALUATION_IMAGES
    ):
        raise ValueError("Scores must use the exact fixed evaluation cohort")


def _accuracy(strata: Mapping[str, Any]) -> dict[str, float]:
    values = {
        "recall_0_50": strata["overall"]["recall"]["0.50"],
        "recall_0_75": strata["overall"]["recall"]["0.75"],
        "small_recall_0_50": strata["small"]["recall"]["0.50"],
    }
    if any(value is None or not 0 <= value <= 1 for value in values.values()):
        raise ValueError("Recall values for all three objectives must be available")
    return values


def read_accuracy(
    baselines: Path, temporal: Sequence[Path]
) -> dict[str, dict[str, float]]:
    ours = json.loads(baselines.read_bytes())
    _cohort(ours, "meiji_temporal_detection_baselines_v1")
    result = {
        name: _accuracy(row["diagnostics"]["score_ge_0_50"]["strata"])
        for name, row in ours["conditions"].items()
    }
    for path in temporal:
        score = json.loads(path.read_bytes())
        _cohort(score, "meiji_temporal_detection_scores_v1")
        name = score["condition"]
        if name in result:
            raise ValueError(f"Duplicate accuracy condition {name}")
        result[name] = _accuracy(
            score["diagnostics"]["raw"]["score_ge_0_50"]["temporal"]["strata"]
        )
    return result


def read_suite(
    path: Path, job_id: str | None
) -> tuple[str, dict[str, float], dict[str, str]]:
    suite = json.loads(path.read_bytes())
    if suite["schema"] != SCHEMA:
        raise ValueError("Rankings require the paired continuous-input suite")
    entries = suite["conditions"]
    jobs = {row["job_id"] for row in entries.values() if row["status"] == "ok"}
    if job_id is None:
        if len(jobs) != 1:
            raise ValueError(
                "Select one job ID when the suite has multiple or no successful jobs"
            )
        (job_id,) = jobs
    if job_id not in jobs:
        raise ValueError(f"No successful measurements for {job_id}")
    speed, excluded = {}, {}
    plan = suite["plan"]
    for name in plan["conditions"]:
        row = entries.get(name)
        if row is None:
            excluded[name] = "unmeasured"
        elif row["status"] != "ok":
            excluded[name] = "failed"
        elif row["job_id"] != job_id:
            excluded[name] = "different_job"
        elif row["load"]["status"] != "clean":
            excluded[name] = row["load"]["status"]
        else:
            receipt = json.loads(pinned_file(path.parent, row["receipt"]).read_bytes())
            stats = steady_metrics(receipt, name, plan)
            if stats != row["stage_wall"]:
                raise ValueError(
                    f"Suite timing differs from the case receipt for {name}"
                )
            speed[name] = stats["p50_ms_per_item"]
    return job_id, speed, excluded


def _legacy_smoke(path: Path) -> tuple[str, dict[str, float], dict[str, str]]:
    report = json.loads(path.read_bytes())
    if report["schema"] != "meiji_temporal_detection_baseline_speed_evidence_v1":
        raise ValueError(
            "The smoke requires the saved continuous-input control receipt"
        )
    times = {}
    for name, row in report["conditions"].items():
        if row["status"] != "ok" or row["inputs"]["steady_wall_samples"] != 300:
            raise ValueError(f"Control timing did not complete for {name}")
        times[name] = row["timing"]["steady_stage_wall"]["p50_ms_per_item"]
    return report["queue"]["job_id"], times, {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--paired-suite", type=Path)
    source.add_argument("--legacy-continuous-smoke", type=Path)
    parser.add_argument("--job-id")
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--temporal", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    accuracy = read_accuracy(args.baselines, args.temporal)
    smoke_only = args.legacy_continuous_smoke is not None
    if smoke_only:
        if args.temporal or args.job_id is not None:
            parser.error("Legacy continuous smoke accepts baseline scores only")
        timing = args.legacy_continuous_smoke
        job, speed, excluded = _legacy_smoke(timing)
    else:
        timing = args.paired_suite
        job, speed, excluded = read_suite(timing, args.job_id)
    rows = {}
    for name, latency in speed.items():
        if not isfinite(latency) or latency <= 0:
            raise ValueError(f"Invalid steady-frame latency for {name}")
        if name in accuracy:
            rows[name] = {**accuracy[name], "ms_per_frame": latency}
        else:
            excluded[name] = "missing_accuracy"
    for name in accuracy.keys() - rows.keys():
        excluded.setdefault(name, "no_comparable_speed")
    if not rows:
        raise ValueError("No eligible accuracy and speed pairs in the chosen job")
    write_json_atomic(
        args.output,
        {
            "schema": "meiji_temporal_detection_pareto_v1",
            "job_id": job,
            "smoke_only": smoke_only,
            "score_policy": "raw person score >= 0.50",
            "speed_statistic": "synchronized 300-sample steady wall p50 ms per frame",
            "timing_sha256": dual_sha256(timing),
            "baselines_sha256": dual_sha256(args.baselines),
            "temporal_score_sha256": {
                str(path): dual_sha256(path) for path in args.temporal
            },
            "conditions": rows,
            "excluded": excluded,
            "frontiers": {axis: frontier(rows, (axis,)) for axis in ACCURACY_AXES},
            "joint_frontier": frontier(rows, ACCURACY_AXES),
        },
    )


if __name__ == "__main__":
    main()
