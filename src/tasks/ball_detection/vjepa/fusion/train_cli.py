"""Verify the training images, measure a trial, or train both arms.

    python -m src.tasks.ball_detection.scripts.train --stage vjepa_fusion <command> --help

The V-JEPA features are verified by ``--stage vjepa verify``.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import MISSING, asdict, fields
from pathlib import Path

import torch

from src.tasks.ball_detection.evaluation.top_point.cases import (
    MATCH_001,
    Pins,
    load_cases,
)
from src.tasks.ball_detection.training.runtime.compilation import COMPILE_MODES
from src.tasks.ball_detection.vjepa.command_paths import (
    declared_paths,
    new_output,
    run_provenance,
)
from src.tasks.ball_detection.vjepa.features import (
    M001_VJEPA,
    FeaturePins,
    open_features,
)
from src.tasks.ball_detection.vjepa.fusion.cnn import FrozenCNN
from src.tasks.ball_detection.vjepa.fusion.data import training_views, verify_images
from src.tasks.ball_detection.vjepa.fusion.training import (
    Budget,
    FusionConfig,
    train_arms,
)
from src.tennis_scene.analytics.ingest.input_files import FileRef, sha256_value
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathRole,
)
from src.utils.io import write_json_atomic

PATH_BOUNDARY = NonHydraPathBoundary(
    name="ball_detection.train_vjepa_fusion",
    fields=(
        BoundaryPathField("windows", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.FILE,
                          must_exist=True, allow_role_root=True),
        BoundaryPathField("image_verification", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.FILE,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("features", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("verification", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.FILE,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("dataset", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("timeline", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("cnn", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.FILE,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.ANY),
    ),
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify-images", help="Hash the training images once (CPU, reads about 17 GB)")
    trial = commands.add_parser("trial", help="Measure the first updates and apply the budget; saves no weights")
    fit = commands.add_parser("fit", help="Train both arms for the fixed number of updates")
    for command in (verify, trial, fit):
        command.add_argument("--windows", type=Path, required=True, help="train_T32.json of the detector")
        command.add_argument("--output", type=Path, required=True)
    for command in (trial, fit):
        for path in PATH_BOUNDARY.fields:
            if not path.required:  # not used by verify-images
                command.add_argument("--" + path.name.replace("_", "-"), type=Path, required=True)
        command.add_argument("--cnn-sha256", required=True)
        command.add_argument("--device", choices=("cpu", "cuda"), required=True)
        command.add_argument("--compile-mode", choices=COMPILE_MODES, required=True, help="CUDA only, except off")
        command.add_argument("--seed", type=int, required=True)
        for field in fields(FusionConfig):
            if field.default is not MISSING:
                command.add_argument("--" + field.name.replace("_", "-"), type=type(field.default),
                                     default=field.default, help="default: %(default)s")
    fit.add_argument("--updates", type=int, required=True, help="updates_by_rule of the trial")
    trial.add_argument("--stop-after-update", type=int, required=True)
    trial.add_argument("--uses-per-point", type=float, default=10.0, help="default: %(default)s")
    trial.add_argument("--run-seconds", type=float, default=4700.0, help="of one seed; default: %(default)s")
    return parser


def main(
    arguments: Sequence[str] | None = None, *, pins: Pins = MATCH_001,
    feature_pins: FeaturePins = M001_VJEPA,
) -> None:
    args = _parser().parse_args(arguments)
    declared, resolver = declared_paths(PATH_BOUNDARY, args)
    paths = new_output(
        PATH_BOUNDARY.validate(declared, resolver=resolver, independent_artifact_inputs=True)
    )
    if args.command == "verify-images":
        record = verify_images(
            paths["windows"], progress=lambda done, total: print(f"verified {done}/{total}", flush=True)
        )
        write_json_atomic(paths["output"], record)
        print(f"Wrote {paths['output']}")
        return
    cases = load_cases(paths["dataset"], paths["timeline"], "train", pins=pins)
    files = open_features(
        paths["features"], cases, "train", pins=feature_pins, verification=paths["verification"]
    )
    cnn = FrozenCNN(
        FileRef(paths["cnn"], sha256_value(args.cnn_sha256, "cnn")), device=torch.device(args.device),
        compile_mode=args.compile_mode,
    )
    views = training_views(paths["windows"], paths["image_verification"], cases, cnn.frames)
    trial = None
    if args.command == "trial":
        trial = args.stop_after_update, Budget(args.uses_per_point, args.run_seconds)
        points = sum(int(view.targets.valid.sum()) for view in views)
        args.updates = math.ceil(args.uses_per_point * points / args.batch_frames)
    config = FusionConfig(**{field.name: getattr(args, field.name) for field in fields(FusionConfig)})
    result = train_arms(
        cnn, files, views, config, pins=feature_pins, output=paths["output"],
        compile_mode=args.compile_mode, trial=trial,
        provenance=dict(run_provenance(pins), inputs={k: str(v) for k, v in paths.items() if k != "output"}),
    )
    print(json.dumps(dict(result, config=asdict(config))), flush=True)
