"""Verify the saved features, measure a short trial, or train the decoder.

    python -m src.tasks.ball_detection.scripts.train --stage vjepa <command> --help
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, fields
from pathlib import Path

import torch

from src.tasks.ball_detection.checkpoints.provenance import git_commit
from src.tasks.ball_detection.evaluation.top_point.cases import (
    MATCH_001,
    Pins,
    load_cases,
)
from src.tasks.ball_detection.vjepa.command_paths import (
    declared_paths,
    new_output,
)
from src.tasks.ball_detection.vjepa.decoder import UPSCALE
from src.tasks.ball_detection.vjepa.features import (
    M001_VJEPA,
    FeaturePins,
    open_features,
    verify_split,
)
from src.tasks.ball_detection.vjepa.targets import pair_targets
from src.tasks.ball_detection.vjepa.training import TrainingConfig, train_decoder
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathRole,
)
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

PATH_BOUNDARY = NonHydraPathBoundary(
    name="ball_detection.train_vjepa_decoder",
    fields=(
        BoundaryPathField("features", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True),
        BoundaryPathField("verification", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.FILE,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("dataset", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("timeline", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.ANY),
    ),
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="Hash the training features once (CPU, reads about 125 GB)")
    trial = commands.add_parser("trial", help="Time the first updates of the recipe; saves no weights")
    fit = commands.add_parser("fit", help="Train for the fixed number of updates and save the last weights")
    for command in (verify, trial, fit):
        command.add_argument("--features", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    for command in (trial, fit):
        for name in ("verification", "dataset", "timeline"):
            command.add_argument(f"--{name}", type=Path, required=True)
        command.add_argument("--device", choices=("cpu", "cuda"), required=True)
        command.add_argument("--seed", type=int, required=True)
        for field in fields(TrainingConfig):
            if field.name != "seed":
                command.add_argument("--" + field.name.replace("_", "-"), type=type(field.default),
                                     default=field.default, help="default: %(default)s")
    trial.add_argument("--stop-after-update", type=int, required=True)
    return parser


def _provenance(dataset: Pins) -> dict[str, object]:
    status = subprocess.check_output(
        ["git", "-C", str(PROJECT_ROOT), "status", "--porcelain", "--", "src"], text=True
    )
    return dict(
        dataset_digest=dataset.dataset_digest, timeline_sha256=dataset.timeline_sha256,
        commit=git_commit(), uncommitted_source=bool(status), run_id=os.environ.get("TENNIS_RUN_ID"),
    )


def main(
    arguments: Sequence[str] | None = None, *, pins: Pins = MATCH_001,
    feature_pins: FeaturePins = M001_VJEPA,
) -> None:
    args = _parser().parse_args(arguments)
    declared, resolver = declared_paths(PATH_BOUNDARY, args)
    paths = new_output(
        PATH_BOUNDARY.validate(declared, resolver=resolver, independent_artifact_inputs=True)
    )
    if args.command == "verify":
        record = verify_split(
            paths["features"], "train", pins=feature_pins,
            progress=lambda done, total: print(f"verified {done}/{total}", flush=True),
        )
        write_json_atomic(paths["output"], record)
        print(f"Wrote {paths['output']}")
        return
    config = TrainingConfig(**{field.name: getattr(args, field.name) for field in fields(TrainingConfig)})
    cases = load_cases(paths["dataset"], paths["timeline"], "train", pins=pins)
    files = open_features(
        paths["features"], cases, "train", pins=feature_pins, verification=paths["verification"]
    )
    heatmap = (files[0].shape[1] * UPSCALE, files[0].shape[2] * UPSCALE)
    result = train_decoder(
        files, [pair_targets(case, heatmap) for case in cases], config, pins=feature_pins,
        output=paths["output"], device=torch.device(args.device),
        provenance=dict(_provenance(pins), inputs={k: str(v) for k, v in paths.items() if k != "output"}),
        stop_after_update=args.stop_after_update if args.command == "trial" else None,
    )
    print(json.dumps(dict(result, config=asdict(config))), flush=True)
