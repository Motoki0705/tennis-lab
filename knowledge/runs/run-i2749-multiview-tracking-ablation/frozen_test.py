"""Freeze a dev decision and execute the reserved factorial once."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from subprocess import check_output
from time import perf_counter
from typing import Any

from ablation import (
    POOLING,
    TERMS,
    aggregate,
    baseline_deltas,
    make_case,
    run_cases,
)
from benchmark import (
    CHECKSUMS_SHA,
    DEV,
    MANIFEST_SHA,
    TEST,
    file_sha256,
    input_options,
    inputs_from_args,
    read_json,
    require_sha256,
    split_evidence,
    write_json,
)

from src.tennis_scene.multiview_tracking.appearance import Calibration
from src.tennis_scene.multiview_tracking.schema import TrackingConfig
from src.tennis_scene.pipeline.artifacts import json_value
from src.tennis_scene.pipeline.source_identity import source_digests

# Read only dev outcome evidence here. The one retained axis is O. The
# locked T0 arm is its leave-one-out condition.
ADOPTED = "T2"
REMOVED_TERM = {"overlap_reassignment": "T0"}


def implementation() -> dict[str, dict[str, str]]:
    return {
        "tracking": source_digests(Path("src/tennis_scene/multiview_tracking")),
        "experiment": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in (
                "ablation.py",
                "benchmark.py",
                "cache_audit.py",
                "evaluate.py",
                "frozen_test.py",
                "missing_causes.py",
                "replay.py",
                "review.py",
            )
        },
    }


def freeze(args: argparse.Namespace) -> None:
    if args.frozen.exists() or args.output.exists():
        raise FileExistsError("Frozen decision or test run already exists")
    dev = read_json(args.dev)
    if (
        dev["manifest_sha256"] != MANIFEST_SHA
        or dev["checksums_sha256"] != CHECKSUMS_SHA
        or set(dev["ground_truth_sha256"]) != set(DEV)
        or dev["pooling"] != asdict(POOLING)
    ):
        raise ValueError("Frozen evaluation requires the fixed v5 dev trial")
    require_sha256(args.appearance_audit, dev["appearance_audit_sha256"])
    for clip, digest in dev["ground_truth_sha256"].items():
        require_sha256(args.ground_truth / f"{clip}.json", digest)
    results = dev["totals"]
    adopted = results[ADOPTED]
    if (
        adopted["new_correct_frames"] <= 0
        or adopted["new_wrong_frames"] > 0
        or adopted["wrong_player_rate"] > results["T0"]["wrong_player_rate"]
        or len(set(adopted["solver_status"]) - {"optimal"}) > 0
        or any(
            row["T2"]["metrics"]["confirmed_correct_frames"]
            != row["T3"]["metrics"]["confirmed_correct_frames"]
            or row["T2"]["metrics"]["idtp"] != row["T3"]["metrics"]["idtp"]
            for row in dev["clips"].values()
        )
    ):
        raise ValueError("Dev outcome does not support the recorded adoption decision")
    split = split_evidence(inputs_from_args(args).clips(verify_media=False))
    document = {
        "version": 1,
        "git_head": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "implementation": implementation(),
        "manifest_sha256": MANIFEST_SHA,
        "checksums_sha256": CHECKSUMS_SHA,
        "split": split,
        "dev_receipt_sha256": file_sha256(args.dev),
        "appearance_audit_sha256": dev["appearance_audit_sha256"],
        # Hash the blind annotations. Their labels are first loaded by run().
        "test_gt_sha256": {
            name: file_sha256(args.ground_truth / f"{name}.json") for name in TEST
        },
        "settings": {
            "tracking": json_value(TrackingConfig(2)),
            "pooling": asdict(POOLING),
            "calibration": dev["chosen_calibration"],
            "terms_A_O": json_value(TERMS),
        },
        "adopted": ADOPTED,
        "leave_one_out": REMOVED_TERM,
        "additional_axes": {
            "S": "No verified temporal identity mixture in dev T3; zero switches.",
            "C": "No anchor conflict or proven wrong core assignment in dev T3.",
            "P": "CLIP-ReID moved no verified decisions. Proven remaining mixed "
            "source rows are upstream of the fixed-candidate comparison.",
        },
        "dev_residual_people": adopted["missing_people_causes"],
    }
    write_json(args.frozen, document)
    print("Frozen decision", args.frozen, file_sha256(args.frozen), flush=True)


def verify_freeze(args: argparse.Namespace) -> dict[str, Any]:
    verified: dict[str, Any] = read_json(args.frozen)
    if (
        verified["version"] != 1
        or verified["manifest_sha256"] != MANIFEST_SHA
        or verified["checksums_sha256"] != CHECKSUMS_SHA
        or verified["implementation"] != implementation()
        or verified["settings"]["tracking"] != json_value(TrackingConfig(2))
        or verified["settings"]["pooling"] != asdict(POOLING)
        or verified["settings"]["terms_A_O"] != json_value(TERMS)
        or verified["adopted"] != ADOPTED
        or verified["leave_one_out"] != REMOVED_TERM
        or set(verified["test_gt_sha256"]) != set(TEST)
    ):
        raise ValueError("Frozen test settings, code or split changed")
    require_sha256(args.dev, verified["dev_receipt_sha256"])
    require_sha256(args.appearance_audit, verified["appearance_audit_sha256"])
    for clip, digest in verified["test_gt_sha256"].items():
        require_sha256(args.ground_truth / f"{clip}.json", digest)
    return verified


def run(args: argparse.Namespace) -> None:
    frozen = verify_freeze(args)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(
        args.output / "started.json",
        {"status": "started", "frozen_sha256": file_sha256(args.frozen)},
    )
    start = perf_counter()
    settings = frozen["settings"]["calibration"]
    calibration = Calibration(
        tuple(settings["same_camera"]),
        tuple(settings["different_camera"]),
        settings["weight"],
        settings["max_log_likelihood_ratio"],
    )
    variants = {name: (a, o, calibration) for name, (a, o) in TERMS.items()}
    audit = read_json(args.appearance_audit)
    results = {}
    for clip in inputs_from_args(args).clips(names=TEST):
        case = make_case(clip, args.ground_truth, audit)
        results[clip.name] = run_cases(case, variants, args.output)
    baseline_deltas(results)
    totals = {name: aggregate(results, name) for name in TERMS}
    write_json(
        args.output / "test.json",
        {
            "status": "complete",
            "frozen_sha256": file_sha256(args.frozen),
            "gt_sha256": frozen["test_gt_sha256"],
            "clips": results,
            "totals": totals,
            "adopted": ADOPTED,
            "leave_one_out": {
                term: {
                    "without": condition,
                    "correct_four_delta": totals[ADOPTED]["frames"]["correct_four"]
                    - totals[condition]["frames"]["correct_four"],
                    "idf1_delta": totals[ADOPTED]["idf1"] - totals[condition]["idf1"],
                }
                for term, condition in REMOVED_TERM.items()
            },
            "peak_process_kib": getrusage(RUSAGE_SELF).ru_maxrss,
            "wall_seconds": perf_counter() - start,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_options(parser)
    parser.add_argument("mode", choices=("freeze", "run"))
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--appearance-audit", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
