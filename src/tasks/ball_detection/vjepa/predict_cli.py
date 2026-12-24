"""Write the decoder's val predictions in the shared one-point format.

    python -m src.tasks.ball_detection.scripts.evaluate --mode vjepa --help

Score them with ``--mode top_point score`` and ``compare``.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch

from src.tasks.ball_detection.evaluation.top_point.cases import (
    MATCH_001,
    Case,
    Pins,
    load_cases,
)
from src.tasks.ball_detection.evaluation.top_point.predictions import (
    TopPoints,
    write_predictions,
)
from src.tasks.ball_detection.vjepa.command_paths import (
    declared_paths,
    new_output,
)
from src.tasks.ball_detection.vjepa.decoder import VJEPABallDecoder, load_decoder
from src.tasks.ball_detection.vjepa.features import (
    M001_VJEPA,
    FeatureFile,
    FeaturePins,
    open_features,
)
from src.tasks.ball_detection.vjepa.inference import predict_points
from src.tennis_scene.analytics.ingest.input_files import sha256_value
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathRole,
)

LOGGER = logging.getLogger(__name__)
PATH_BOUNDARY = NonHydraPathBoundary(
    name="ball_detection.predict_vjepa_decoder",
    fields=(
        BoundaryPathField("features", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True),
        BoundaryPathField("dataset", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True),
        BoundaryPathField("timeline", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True),
        BoundaryPathField("checkpoint", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.FILE,
                          must_exist=True, allow_role_root=True),
        BoundaryPathField("output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.DIRECTORY),
    ),
)


def predict(
    model: VJEPABallDecoder, cases: Sequence[Case], files: Sequence[FeatureFile], *,
    device: torch.device, batch: int,
) -> Iterator[tuple[Case, TopPoints]]:
    for number, (case, file) in enumerate(zip(cases, files, strict=True), 1):
        started = time.perf_counter()
        features = file.read_verified()
        read = time.perf_counter()
        xy, score = predict_points(model, features, len(case.frame), device=device, batch=batch)
        yield case, TopPoints(case.frame, xy, score, np.ones(len(xy), bool))
        LOGGER.info("%d/%d %s/%s: %d frames, read %.1f s, decode %.1f s", number, len(cases),
                    *case.key, len(xy), read - started, time.perf_counter() - read)


def main(
    arguments: Sequence[str] | None = None, *, pins: Pins = MATCH_001,
    feature_pins: FeaturePins = M001_VJEPA,
) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("features", "dataset", "timeline", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--model", required=True, help="Name recorded in the manifest")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--batch-pairs", type=int, default=64)
    args = parser.parse_args(arguments)
    declared, resolver = declared_paths(PATH_BOUNDARY, args)
    paths = new_output(
        PATH_BOUNDARY.validate(declared, resolver=resolver, independent_artifact_inputs=True)
    )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    device = torch.device(args.device)
    checkpoint = dict(path=str(paths["checkpoint"]), sha256=sha256_value(args.checkpoint_sha256, "checkpoint"))
    model = load_decoder(paths["checkpoint"], checkpoint["sha256"], feature_pins).to(device)
    cases = load_cases(paths["dataset"], paths["timeline"], "val", pins=pins)
    files = open_features(paths["features"], cases, "val", pins=feature_pins)
    write_predictions(
        paths["output"], predict(model, cases, files, device=device, batch=args.batch_pairs),
        model=args.model, checkpoint=checkpoint, pins=pins,
        settings=dict(
            source="vjepa_decoder", features=feature_pins.version,
            features_manifest_sha256=feature_pins.manifest_sha256, device=args.device,
            precision="bf16" if device.type == "cuda" else "fp32", batch_pairs=args.batch_pairs,
            peak="argmax_log_parabolic", score_threshold_applied=False,
        ),
    )
    print(f"Wrote {paths['output']}")
