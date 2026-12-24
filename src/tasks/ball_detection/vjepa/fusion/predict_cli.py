"""Write the val predictions of both arms and of the control in the shared one-point format.

    python -m src.tasks.ball_detection.scripts.evaluate --mode vjepa_fusion --help

The output directory gets one prediction directory for each of them. Score them
with ``--mode top_point score`` and ``compare``.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from src.tasks.ball_detection.evaluation.top_point.cases import (
    MATCH_001,
    Pins,
    load_cases,
)
from src.tasks.ball_detection.evaluation.top_point.predictions import write_predictions
from src.tasks.ball_detection.evaluation.top_point.scene_detector import (
    CONFIG,
    scene_configuration,
)
from src.tasks.ball_detection.training.runtime.compilation import COMPILE_MODES
from src.tasks.ball_detection.vjepa.command_paths import declared_paths, new_output
from src.tasks.ball_detection.vjepa.features import (
    M001_VJEPA,
    FeaturePins,
    open_features,
)
from src.tasks.ball_detection.vjepa.fusion.cnn import FrozenCNN
from src.tasks.ball_detection.vjepa.fusion.decoder import CNN, FUSION, load_arms
from src.tasks.ball_detection.vjepa.fusion.inference import OTHER_CLIP, predict_views
from src.tennis_scene.analytics.ingest.input_files import FileRef, sha256_value
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathRole,
)

PATH_BOUNDARY = NonHydraPathBoundary(
    name="ball_detection.predict_vjepa_fusion",
    fields=(
        BoundaryPathField("features", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True),
        BoundaryPathField("dataset", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True),
        BoundaryPathField("timeline", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True),
        BoundaryPathField("videos", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True),
        BoundaryPathField("cnn", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.FILE,
                          must_exist=True, allow_role_root=True),
        BoundaryPathField("checkpoint", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.FILE,
                          must_exist=True, allow_role_root=True),
        BoundaryPathField("output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.DIRECTORY),
    ),
)
VJEPA_INPUT = {CNN: None, FUSION: "same view", OTHER_CLIP: "next clip of the same camera"}


def main(
    arguments: Sequence[str] | None = None, *, pins: Pins = MATCH_001,
    feature_pins: FeaturePins = M001_VJEPA,
) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for field in PATH_BOUNDARY.fields:
        parser.add_argument(f"--{field.name}", type=Path, required=True)
    parser.add_argument("--cnn-sha256", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--model", required=True, help="Start of the names recorded in the manifests")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--compile-mode", choices=COMPILE_MODES, required=True, help="Of the CNN; CUDA only, except off")
    args = parser.parse_args(arguments)
    declared, resolver = declared_paths(PATH_BOUNDARY, args)
    paths = new_output(
        PATH_BOUNDARY.validate(declared, resolver=resolver, independent_artifact_inputs=True)
    )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    reference = FileRef(paths["cnn"], sha256_value(args.cnn_sha256, "cnn"))
    checkpoint = dict(path=str(paths["checkpoint"]), sha256=sha256_value(args.checkpoint_sha256, "checkpoint"))
    cases = load_cases(paths["dataset"], paths["timeline"], "val", pins=pins)
    files = open_features(paths["features"], cases, "val", pins=feature_pins)
    detector, _ = scene_configuration(reference)
    cnn = FrozenCNN(reference, device=torch.device(args.device), compile_mode=args.compile_mode)
    arms, training = load_arms(FileRef(paths["checkpoint"], checkpoint["sha256"]), cnn, feature_pins)
    recipe = dict(training["recipe"]["config"])
    seed = recipe.pop("seed")
    settings = dict(
        source="vjepa_fusion", training=recipe,
        # Only the windows, the candidates and the subpixel step of this configuration are used.
        scene_config=CONFIG, window_frames=cnn.frames, window_stride=detector.window_stride,
        overlap_aggregation=detector.overlap_aggregation, candidates=asdict(detector.candidates),
        subpixel_refine=detector.subpixel_refine, image_size=list(cnn.image_size),
        device=args.device, precision="bf16" if args.device == "cuda" else "fp32",
        compile_mode=args.compile_mode, score_threshold_applied=False, trajectory_gate_applied=False,
        # Each seed has its own CNN: it belongs to what the scorer lets differ between seeds.
        seed=dict(number=seed, cnn=dict(path=str(reference.path), sha256=reference.sha256)),
    )
    for name, points in predict_views(cnn, arms, detector, paths["videos"], cases, files).items():
        used = VJEPA_INPUT[name] is not None
        write_predictions(
            paths["output"] / name, points, model=f"{args.model}-{name}-s{seed}", checkpoint=checkpoint,
            pins=pins, settings=dict(
                settings, output=name, vjepa_input=VJEPA_INPUT[name],
                features=feature_pins.version if used else None,
                features_manifest_sha256=feature_pins.manifest_sha256 if used else None,
            ),
        )
        print(f"Wrote {paths['output'] / name}", flush=True)
