"""Replay the fixed train evaluation with selectable flight and contact evidence."""

from __future__ import annotations

import argparse
import json
import os
import pickle
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import partial
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Any
from unittest.mock import patch

from src.tennis_scene.analytics.point_outcome.contact_timing import (
    CALIBRATED_CONTACT_RADIUS,
    MAX_VERTICAL_DECELERATION_MPS2,
)
from src.tennis_scene.analytics.point_outcome.flight_bounds import (
    SOFT_TENNIS_RESIDUAL_ACCELERATION_MPS2,
)
from src.tennis_scene.analytics.point_outcome.rules import DETAILED_SERVICE_LINE_ERROR_M
from src.tennis_scene.analytics.point_outcome.sequence import (
    confirmation_metrics,
    perturbations,
)
from src.tennis_scene.analytics.point_outcome.sequence import (
    evaluate_confirmation as evaluation,
)
from src.tennis_scene.analytics.point_outcome.sequence.confirmation import (
    __main__ as confirmation_cli,
)
from src.tennis_scene.analytics.point_outcome.sequence.confirmation_metrics import (
    winner_retention,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import TERMINAL_MODES
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    V6_MANIFEST,
    MeijiObservations,
)
from src.tennis_scene.pipeline.provenance.source_identity import source_commit

# E002/E006 V6 train: upper bootstrap limit of the 99th-percentile flight residual,
# 0.11494 m, rounded up to the next centimetre.
MEIJI_TRAIN_FLIGHT_ERROR_M = 0.12
_B5_STRESS = tuple(
    perturbations.Condition("B5", 0.01, seed) for seed in perturbations.SEEDS
)
_E4_STRESS = tuple(
    perturbations.Condition("E4", frames, seed)
    for frames in (3, 4)
    for seed in perturbations.SEEDS
)
_B5 = (*(case for case in perturbations.DEGRADED if case.axis == "B5"), *_B5_STRESS)
Row = dict[str, Any]


@dataclass(frozen=True, slots=True)
class ReplayEvidence:
    flight_error_m: float | None
    contact_timing: bool
    detailed_service_line: bool


@contextmanager
def _anonymous_handoff(*, prefix: str) -> Iterator[str]:
    """Keep whole-match intermediate graphs in anonymous RAM across processes."""
    with TemporaryDirectory(prefix=prefix) as directory, ExitStack() as stack:
        for mode in TERMINAL_MODES:
            for case in evaluation.CONDITIONS:
                spool = stack.enter_context(TemporaryFile(dir="/dev/shm"))
                target = f"/proc/{os.getpid()}/fd/{spool.fileno()}"
                (Path(directory) / f"{mode}-{case.label}.pickle").symlink_to(target)
        yield directory


def _infer_with_bounds(
    settings: ReplayEvidence,
    conditions: tuple[perturbations.Condition, ...] | None,
    root: Path,
    original: MeijiObservations,
    *args: Any,
) -> None:
    match = replace(
        original.match,
        contact_time_radius=original.match.contact_time_radius
        if settings.contact_timing
        else None,
        detailed_service_line=settings.detailed_service_line,
    )
    with ExitStack() as stack:
        if conditions is not None:
            stack.enter_context(patch.object(perturbations, "CONDITIONS", conditions))
        if settings.flight_error_m is not None:
            stack.enter_context(
                patch.object(
                    evaluation,
                    "build_graph",
                    partial(
                        evaluation.build_graph, flight_error_m=settings.flight_error_m
                    ),
                )
            )
        evaluation._infer_condition(root, replace(original, match=match), *args)


def _score_with_point_status(path: Path, *args: Any) -> None:
    """Keep the original scorer's point statuses for the reviewed train reference."""
    evaluate_joint = confirmation_metrics.evaluate_joint
    statuses: list[Row] | None = None

    def capture(*values: Any, **kwargs: Any) -> Row:
        nonlocal statuses
        report: Row = evaluate_joint(*values, **kwargs)
        if statuses is None:
            if any(row["split"] != "train" for row in report["rows"]):
                raise ValueError("Point status capture requires train rows")
            statuses = [
                {
                    key: row[key]
                    for key in ("clip_id", "correct_facts", "wrong_facts", "holds")
                }
                for row in report["rows"]
            ]
        return report

    with patch.object(confirmation_metrics, "evaluate_joint", capture):
        evaluation._score_condition(path, *args)
    if statuses is None:
        raise ValueError("Point status capture requires a scored report")
    with path.open("rb") as stream:
        receipt = pickle.load(stream)
    receipt["train_point_status"] = statuses
    with path.open("wb") as destination:
        pickle.dump(receipt, destination, protocol=pickle.HIGHEST_PROTOCOL)


def _retention_summary(
    conditions: Mapping[str, Row],
    splits: Sequence[str],
    *,
    cases: tuple[perturbations.Condition, ...],
    key: str,
) -> Row:
    return {
        split: {
            key: {
                case.label: {
                    field: winner_retention(
                        conditions[case.control]["splits"][split]["confirmed_winners"][
                            field
                        ],
                        conditions[case.label]["splits"][split]["confirmed_winners"][
                            field
                        ],
                    )
                    for field in ("winner_team", "winner_side")
                }
                for case in cases
            }
        }
        for split in splits
    }


def replay() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    margin = parser.add_mutually_exclusive_group()
    margin.add_argument("--calibration", type=Path)
    margin.add_argument(
        "--meiji-train-flight-bounds",
        action="store_true",
        help="use the published Meiji V6 train allowance for missing ball positions",
    )
    parser.add_argument("--error-scale", type=float, default=1.0)
    parser.add_argument("--no-contact-timing", action="store_true")
    parser.add_argument("--no-detailed-service-line", action="store_true")
    parser.add_argument("--point-status", action="store_true")
    conditions = parser.add_mutually_exclusive_group()
    conditions.add_argument("--stress", action="store_true")
    conditions.add_argument("--b5-only", action="store_true")
    conditions.add_argument("--combined-stress", action="store_true")
    parser.add_argument("evaluation", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    argv = args.evaluation
    splits = [option for option in argv if option.startswith("--split")]
    if (
        argv[:1] != ["evaluate"]
        or splits != ["--split"]
        or argv[argv.index("--split") + 1 : argv.index("--split") + 2] != ["train"]
    ):
        parser.error("Expected evaluate with exactly --split train")
    if not isfinite(args.error_scale) or args.error_scale <= 0:
        parser.error("The error scale must be finite and positive")
    measurement_error_m = (
        MEIJI_TRAIN_FLIGHT_ERROR_M if args.meiji_train_flight_bounds else None
    )
    if args.calibration is not None:
        calibration = json.loads(args.calibration.read_text())
        if (
            calibration["commit"] != source_commit()
            or calibration["manifest_sha256"] != V6_MANIFEST
            or calibration["split"] != "train"
        ):
            parser.error("Calibration must match the checked-out commit and V6 train")
        measurement_error_m = float(calibration["measurement_error_m"])
    error_m = None
    if measurement_error_m is not None:
        error_m = measurement_error_m * args.error_scale
        if not isfinite(error_m) or error_m < 0:
            parser.error("Expected a finite, non-negative calibrated measurement error")
    elif args.error_scale != 1:
        parser.error("An error scale requires a calibrated measurement allowance")
    settings = ReplayEvidence(
        error_m, not args.no_contact_timing, not args.no_detailed_service_line
    )
    cases = None
    panel = None
    summary_key = "B5"
    if args.combined_stress:
        cases = (*_B5_STRESS, *_E4_STRESS)
        panel = (perturbations.CONTROL, perturbations.E_CONTROL, *cases)
        summary_key = "stress_retention"
    elif args.stress or args.b5_only:
        cases = _B5_STRESS if args.stress else _B5
        panel = (perturbations.CONTROL, *cases)
        summary_key = "B5_stress" if args.stress else "B5"
    run_isolated: Callable[..., float] = evaluation._run_isolated
    run_evaluation: Callable[..., Row] = confirmation_cli.run_evaluation

    def _run_case(target: Callable[..., None], label: str, *values: Any) -> float:
        if target is evaluation._infer_condition:
            return run_isolated(_infer_with_bounds, label, settings, panel, *values)
        if args.point_status and target is evaluation._score_condition:
            return run_isolated(_score_with_point_status, label, *values)
        return run_isolated(target, label, *values)

    def _evaluate_with_settings(**kwargs: Any) -> Row:
        report = run_evaluation(**kwargs)
        report["experimental_settings"] = {
            "flight_measurement_error_m": error_m,
            "flight_residual_acceleration_mps2": (
                SOFT_TENNIS_RESIDUAL_ACCELERATION_MPS2 if error_m is not None else None
            ),
            "detailed_service_line_error_m": (
                DETAILED_SERVICE_LINE_ERROR_M
                if settings.detailed_service_line
                else None
            ),
            "contact_time_radius_frames": CALIBRATED_CONTACT_RADIUS
            if settings.contact_timing
            else None,
            "post_bounce_max_vertical_deceleration_mps2": (
                MAX_VERTICAL_DECELERATION_MPS2 if settings.contact_timing else None
            ),
        }
        return report

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(evaluation, "TemporaryDirectory", _anonymous_handoff)
        )
        stack.enter_context(patch.object(evaluation, "_run_isolated", _run_case))
        stack.enter_context(
            patch.object(confirmation_cli, "run_evaluation", _evaluate_with_settings)
        )
        if cases is not None:
            stack.enter_context(patch.object(evaluation, "CONDITIONS", panel))
            summary = partial(_retention_summary, cases=cases, key=summary_key)
            stack.enter_context(patch.object(evaluation, "summarize", summary))
        return int(confirmation_cli.main(argv))


if __name__ == "__main__":
    raise SystemExit(replay())
