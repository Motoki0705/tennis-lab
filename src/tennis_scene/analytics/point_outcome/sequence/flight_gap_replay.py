"""Run the fixed confirmation evaluation for E002 on train, optionally with B5 1%."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Any
from unittest.mock import patch

from src.tennis_scene.analytics.point_outcome.sequence import (
    evaluate_confirmation as evaluation,
)
from src.tennis_scene.analytics.point_outcome.sequence import perturbations
from src.tennis_scene.analytics.point_outcome.sequence.confirmation.__main__ import main
from src.tennis_scene.analytics.point_outcome.sequence.confirmation_metrics import (
    winner_retention,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import TERMINAL_MODES
from src.tennis_scene.analytics.point_outcome.sequence.meiji import V6_MANIFEST
from src.tennis_scene.pipeline.provenance.source_identity import source_commit

_STRESS = tuple(
    perturbations.Condition("B5", 0.01, seed) for seed in perturbations.SEEDS
)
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
    stress: bool,
    *args: Any,
) -> None:
    with ExitStack() as stack:
        if stress:
            stack.enter_context(
                patch.object(
                    perturbations, "CONDITIONS", (perturbations.CONTROL, *_STRESS)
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


def _stress_summary(conditions: Mapping[str, Row], splits: Sequence[str]) -> Row:
    control = conditions[perturbations.CONTROL.label]["splits"]
    return {
        split: {
            "B5_stress": {
                case.label: {
                    field: winner_retention(
                        control[split]["confirmed_winners"][field],
                        conditions[case.label]["splits"][split]["confirmed_winners"][
                            field
                        ],
                    )
                    for field in ("winner_team", "winner_side")
                }
                for case in _STRESS
            }
        }
        for split in splits
    }


def replay() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--stress", action="store_true")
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
    error_m = None
    if args.calibration is not None:
        calibration = json.loads(args.calibration.read_text())
        if (
            calibration["commit"] != source_commit()
            or calibration["manifest_sha256"] != V6_MANIFEST
            or calibration["split"] != "train"
        ):
            parser.error("Calibration must match the checked-out commit and V6 train")
        error_m = float(calibration["measurement_error_m"])
    run_isolated = evaluation._run_isolated

    def _run_case(target: Callable[..., None], label: str, *values: Any) -> None:
        if target is evaluation._infer_condition:
            run_isolated(_infer_with_bounds, label, error_m, args.stress, *values)
        else:
            run_isolated(target, label, *values)

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(evaluation, "TemporaryDirectory", _anonymous_handoff)
        )
        stack.enter_context(patch.object(evaluation, "_run_isolated", _run_case))
        if args.stress:
            stack.enter_context(
                patch.object(
                    evaluation, "CONDITIONS", (perturbations.CONTROL, *_STRESS)
                )
            )
            stack.enter_context(patch.object(evaluation, "summarize", _stress_summary))
        return int(main(argv))


if __name__ == "__main__":
    raise SystemExit(replay())
