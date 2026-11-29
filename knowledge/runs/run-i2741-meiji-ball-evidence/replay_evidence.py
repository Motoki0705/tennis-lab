"""Replay the two standard ball nodes on a read-only Meiji-4cam source."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from hydra import compose, initialize_config_dir

from src.tennis_scene.configuration.pipeline import (
    build_ball_detection_config,
    pipeline_asset_configuration,
)
from src.tennis_scene.pipeline.components.ball.ball_detection import BallDetectionModule
from src.tennis_scene.pipeline.components.ball.ball_points import BallPointsModule
from src.tennis_scene.pipeline.contracts import AssemblyContext, ClipSource
from src.tennis_scene.pipeline.input_assembly.ball_points import (
    BallPointsInputAssembler,
)
from src.tennis_scene.pipeline.input_assembly.preprocessing import (
    BallDetectionInputAssembler,
)
from src.tennis_scene.pipeline.orchestration.clip_inputs import prepare_video_inputs
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import (
    compatible_source_digests,
    source_digests,
)
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ComponentNode,
    ExecutionPlan,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import model_identities
from src.tennis_scene.pipeline.runtime.model_assets import file_identity
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.utils.checksum import dual_sha256
from src.utils.configuration import PathRole
from src.utils.geometry.temporal_smoothing import TemporalSmoothingConfig
from src.utils.inference_recording import InferenceRecorder, span
from src.utils.io import json_value, load_json, write_json_atomic
from src.utils.paths import PROJECT_ROOT

CAMERAS = ("cam0", "cam1", "cam2", "cam3")
VIDEO = "video_000"
CLIPS = tuple(f"{VIDEO}/clip_{index:03}" for index in range(69))
CHECKPOINT = "ball_detection/i935-mixed-ft-s42-epoch09.ckpt"
CHECKPOINT_SHA256 = "37f4c59aead00062829280ad591b3874886978891104a290f704a2c33c3c1b36"
PIPELINE_YAML_SHA256 = "da2e9a4be757e2bad6f2d7430fe4ef3495b299b6844867ee0875a8defa53804d"
LOGGER = logging.getLogger(__name__)


def ball_nodes(
    source: ClipSource, detector: BallDetectionModule, points: BallPointsModule,
    detector_settings: Mapping[str, Any], code_identity: str,
) -> tuple[ComponentNode, ...]:
    # Keep these declarations aligned with the two ball nodes in standard_definition.
    # The rest of that definition binds assets for Court, DINO, and body models.
    nodes = []
    for camera in source.camera_ids:
        context = AssemblyContext(source, camera)
        detector_name = f"ball_detection/{camera}"
        nodes.append(ComponentNode(
            detector_name, detector, detector.io, BallDetectionInputAssembler(), {},
            context, detector_settings, code_identity,
        ))
        nodes.append(ComponentNode(
            f"ball_points/{camera}", points, points.io, BallPointsInputAssembler(),
            {"detections": detector_name}, context,
            json_value({"point": "motion_consensus_loess_observed_only", "smoothing": points.config}),
            code_identity,
        ))
    return tuple(nodes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true", help="Bind clip_000 and print settings without CUDA or writes.")
    args = parser.parse_args()
    if not all(path.is_absolute() for path in (args.dataset, args.checkpoint_root, args.output)):
        parser.error("Provide absolute dataset, checkpoint root and output paths.")
    dataset, output = args.dataset.resolve(), args.output.resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config_dir = PROJECT_ROOT / "src/tennis_scene/configs"
    if dual_sha256(config_dir / "pipeline.yaml") != PIPELINE_YAML_SHA256:
        raise ValueError("pipeline.yaml differs from the preregistered production revision.")
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        config = compose(config_name="pipeline", overrides=[f"paths.checkpoint_root={args.checkpoint_root}"])
    settings, roots, resolver = pipeline_asset_configuration(config, bind_event_detection=False)
    resolver.validate(PathRole.OUTPUT, output)
    resolver.validate(PathRole.DATA, dataset)
    ball = cast(Mapping[str, object], settings["ball_detection"])
    smoothing = cast(dict[str, Any], settings["ball_smoothing"])
    if (ball["method"], ball["enabled"], ball["checkpoint"]) != ("model", True, CHECKPOINT):
        raise ValueError("Expected the default i935 model detector.")
    detector = BallDetectionModule(build_ball_detection_config(ball, resolver, device=cast(str, settings["device"])))
    points = BallPointsModule(TemporalSmoothingConfig(**smoothing))
    checkpoint = file_identity(detector.config.checkpoint)
    if checkpoint["sha256"] != CHECKPOINT_SHA256:
        raise ValueError(f"Unexpected i935 checkpoint SHA-256: {checkpoint['sha256']}.")
    detector_settings = json_value({
        "config": ball, "checkpoint": checkpoint, "models": model_identities(detector.model_specs(), file_identity),
    })
    code_identity = document_digest(compatible_source_digests(
        source_digests(roots.project_root / "src"), ball_court_side=True, standard_recipe=True, standard_people=True,
    ))
    input_config = json_value({
        "pipeline_yaml_sha256": PIPELINE_YAML_SHA256,
        "implementation": code_identity,
        "device": detector.config.device,
        "checkpoint": checkpoint,
        "ball_detection": ball,
        "ball_smoothing": smoothing,
    })
    dataset_sha = dual_sha256(dataset / "dataset.json")
    if args.preflight:
        _, (clip,) = prepare_video_inputs(dataset, VIDEO, CLIPS[:1])
        nodes = ball_nodes(clip.media.source, detector, points, detector_settings, code_identity)
        plan = [(node.name, node.io.output_schema, node.io.version) for node in nodes]
        print(json.dumps({"config": input_config, "plan": plan}, allow_nan=False))
        return

    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / "replay-inputs.json"
    run_id = os.environ["TENNIS_RUN_ID"]
    attempt = output / "attempts" / run_id
    attempt.mkdir(parents=True, exist_ok=False)
    (Path(os.environ["TENNIS_REPRO_DIR"]) / "output_dir.txt").write_text(f"{output}\n")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    recorder = InferenceRecorder(
        attempt / "recording.json", metadata={"git_head": head, **input_config},
        devices=(detector.config.device,), synchronize_cuda=False,
    )
    progress: dict[str, Any] = {"status": "running", "clips": {}, "git_head": head}
    progress_path = attempt / "progress.json"
    write_json_atomic(progress_path, progress)
    try:
        with recorder:
            with span("preprocess", operation="prepare_video_inputs"):
                dataset_id, prepared = prepare_video_inputs(dataset, VIDEO)
            if dataset_id != "meiji_4cam" or tuple(clip.inputs.record.clip_id for clip in prepared) != CLIPS:
                raise ValueError("Expected exactly Meiji-4cam video_000/clip_000 through clip_068.")
            if any(clip.media.source.camera_ids != CAMERAS for clip in prepared):
                raise ValueError("Every clip must have exactly cam0 through cam3 in order.")
            if dual_sha256(dataset / "dataset.json") != dataset_sha:
                raise ValueError("Dataset index changed during preflight.")
            inputs = json_value({
                "dataset_id": dataset_id, "dataset": dataset, "dataset_sha256": dataset_sha,
                "config": input_config,
                "clips": {clip.inputs.record.clip_id: {
                    "source": clip.media.source, "clip_json_sha256": clip.inputs.manifest_sha256,
                } for clip in prepared},
            })
            if receipt_path.exists():
                if load_json(receipt_path) != inputs:
                    raise ValueError("Existing replay store is bound to different inputs.")
            else:
                write_json_atomic(receipt_path, inputs)

            clips = [
                ClipExecution(clip.inputs.record.clip_id,
                    ball_nodes(clip.media.source, detector, points, detector_settings, code_identity),
                    ClipStore(output / "store" / clip.inputs.record.clip_id, json_value(clip.media.source), memory_entries=0))
                for clip in prepared
            ]
            plan = ExecutionPlan(clips)
            prepared_by_id = {clip.inputs.record.clip_id: clip for clip in prepared}

            def completed(clip_id: str) -> None:
                prepared_by_id[clip_id].inputs.snapshot.assert_unchanged()
                progress["clips"][clip_id] = {
                    name: {"status": plan.statuses[(clip_id, name)], "seconds": plan.seconds.get((clip_id, name)),
                           "reference": json_value(plan.references[(clip_id, name)])}
                    for key_clip, name in plan.order if key_clip == clip_id
                }
                write_json_atomic(progress_path, progress)
                LOGGER.info("Completed %s (%d/%d)", clip_id, len(progress["clips"]), len(CLIPS))
                recorder.checkpoint_events()

            PlanExecutor(plan, select_ready=lambda ready: ready[0]).run(on_clip_complete=completed)
            if file_identity(detector.config.checkpoint) != checkpoint or dual_sha256(dataset / "dataset.json") != dataset_sha:
                raise ValueError("The checkpoint or dataset index changed during execution.")
            if len(progress["clips"]) != len(CLIPS):
                raise RuntimeError("The execution plan did not complete every clip.")
        progress["status"] = "complete"
    except BaseException as error:
        progress.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        write_json_atomic(progress_path, progress)


if __name__ == "__main__":
    main()
