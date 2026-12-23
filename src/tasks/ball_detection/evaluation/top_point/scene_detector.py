"""Run the X3D/CSN + DPT detector exactly as the standard scene pipeline does.

The component, its windows and its preprocessing come from the pipeline's
``pipeline_x3d_dpt`` configuration: original 1080p video at the native frame
rate, T=32, stride 16. Only the 30 Hz frames are kept. Neither the score
threshold nor the trajectory gate is applied to the retained candidates.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, cast

from hydra import compose, initialize_config_dir

from src.tasks.ball_detection.evaluation.top_point.cases import SOURCE_SIZE, Case
from src.tasks.ball_detection.evaluation.top_point.predictions import (
    TopPoints,
    top_candidates,
)
from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.tennis_scene.configuration.pipeline import (
    build_ball_detection_config,
    pipeline_asset_configuration,
)
from src.tennis_scene.pipeline.components.ball.ball_detection import (
    BallDetectionConfig,
    BallDetectionInput,
    BallDetectionModule,
)
from src.tennis_scene.pipeline.contracts import SourceVideo
from src.tennis_scene.pipeline.runtime.inference_runtime import InferenceRuntime
from src.utils.io import json_value
from src.utils.paths import PROJECT_ROOT

CONFIG = "pipeline_x3d_dpt"
LOGGER = logging.getLogger(__name__)


def scene_configuration(checkpoint: FileRef) -> tuple[BallDetectionConfig, dict[str, Any]]:
    """The pipeline's own detector settings, bound to one explicit checkpoint."""
    path = checkpoint.verify()
    directory = PROJECT_ROOT / "src/tennis_scene/configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(directory)):
        config = compose(CONFIG, overrides=[
            f"paths.checkpoint_root={path.parent}", f"ball_detection.checkpoint={path.name}",
        ])
    values, _, resolver = pipeline_asset_configuration(config, bind_event_detection=False)
    ball = cast(Mapping[str, object], values["ball_detection"])
    detector = build_ball_detection_config(ball, resolver, device=cast(str, values["device"]))
    settings = dict(
        source="scene_pipeline", config=CONFIG, device=detector.device,
        ball_detection=json_value(ball), score_threshold_applied=False,
        trajectory_gate_applied=False,
    )
    return detector, settings


def predict(
    detector: BallDetectionConfig, videos: Path, cases: tuple[Case, ...]
) -> Iterator[tuple[Case, TopPoints]]:
    """``videos`` holds ``<clip>/media/<camera>.mp4``. Each file is hashed first."""
    module = BallDetectionModule(detector)
    declarations = {case.key: module.model_specs() for case in cases}
    with InferenceRuntime(declarations) as runtime:
        for number, case in enumerate(cases, 1):
            started = time.perf_counter()
            path = FileRef(videos / case.clip / "media" / f"{case.camera}.mp4", case.media_sha256).verify()
            video = SourceVideo(
                case.camera, path, case.media_sha256, case.num_frames, case.fps, *SOURCE_SIZE
            )
            with runtime.node(case.key) as models:
                output = module.process_with_models(BallDetectionInput(video), models)
            evidence = output.evidence
            if evidence is None or evidence.source_size_wh != SOURCE_SIZE:
                raise ValueError(f"{case.key}: the detector returned no source-pixel candidates")
            yield case, top_candidates(
                evidence.candidate_uv_px, evidence.candidate_scores,
                evidence.candidate_valid, case.frame,
            )
            LOGGER.info("%d/%d %s/%s: %d frames in %.1f s", number, len(cases), *case.key,
                        case.num_frames, time.perf_counter() - started)
