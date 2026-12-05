"""Run the fixed confirmation evaluation on train with optional flight bounds."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from functools import partial
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Any
from unittest.mock import patch

from src.tennis_scene.analytics.point_outcome.rules import DETAILED_SERVICE_LINE_ERROR_M
from src.tennis_scene.analytics.point_outcome.sequence import (
    evaluate_confirmation as evaluation,
)
from src.tennis_scene.analytics.point_outcome.sequence import perturbations
from src.tennis_scene.analytics.point_outcome.sequence.confirmation import (
    __main__ as confirmation_cli,
)
from src.tennis_scene.analytics.point_outcome.sequence.confirmation_metrics import (
    winner_retention,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import TERMINAL_MODES
from src.tennis_scene.analytics.point_outcome.sequence.meiji import V6_MANIFEST
from src.tennis_scene.pipeline.provenance.source_identity import source_commit

# E002/E006 V6 train: upper bootstrap limit of the 99th-percentile flight residual,
# 0.11494 m, rounded up to the next centimetre.
MEIJI_TRAIN_FLIGHT_ERROR_M = 0.12
_STRESS = tuple(
    perturbations.Condition("B5", 0.01, seed) for seed in perturbations.SEEDS
)
_B5 = (*(case for case in perturbations.DEGRADED if case.axis == "B5"), *_STRESS)
Row = dict[str, Any]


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
    measurement_error_m: float | None,
    cases: tuple[perturbations.Condition, ...] | None,
    *args: Any,
) -> None:
    with ExitStack() as stack:
        if cases is not None:
            stack.enter_context(
                patch.object(
                    perturbations, "CONDITIONS", (perturbations.CONTROL, *cases)
                )
            )
        if measurement_error_m is not None:
            stack.enter_context(
                patch.object(
                    evaluation,
                    "build_graph",
                    partial(evaluation.build_graph, flight_error_m=measurement_error_m),
                )
            )
        evaluation._infer_condition(*args)


def _b5_summary(
    conditions: Mapping[str, Row],
    splits: Sequence[str],
    *,
    cases: tuple[perturbations.Condition, ...],
    key: str,
) -> Row:
    control = conditions[perturbations.CONTROL.label]["splits"]
    return {
        split: {
            key: {
                case.label: {
                    field: winner_retention(
                        control[split]["confirmed_winners"][field],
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
    conditions = parser.add_mutually_exclusive_group()
    conditions.add_argument("--stress", action="store_true")
    conditions.add_argument("--b5-only", action="store_true")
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
    cases = _STRESS if args.stress else _B5 if args.b5_only else None
    run_isolated: Callable[..., float] = evaluation._run_isolated
    run_evaluation: Callable[..., Row] = confirmation_cli.run_evaluation

    def _run_case(target: Callable[..., None], label: str, *values: Any) -> float:
        if target is evaluation._infer_condition:
            return run_isolated(_infer_with_bounds, label, error_m, cases, *values)
        return run_isolated(target, label, *values)

    def _evaluate_with_settings(**kwargs: Any) -> Row:
        report = run_evaluation(**kwargs)
        report["experimental_settings"] = {
            "flight_measurement_error_m": error_m,
            "detailed_service_line_error_m": DETAILED_SERVICE_LINE_ERROR_M,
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
            stack.enter_context(
                patch.object(evaluation, "CONDITIONS", (perturbations.CONTROL, *cases))
            )
            summary = partial(
                _b5_summary, cases=cases, key="B5_stress" if args.stress else "B5"
            )
            stack.enter_context(patch.object(evaluation, "summarize", summary))
        return int(confirmation_cli.main(argv))


if __name__ == "__main__":
    raise SystemExit(replay())
