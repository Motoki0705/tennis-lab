"""Run the standard ball nodes over every chunk clip of an unsegmented video.

The nodes are taken from ``standard_definition`` under the ball-enabled
benchmark overrides, so their components, settings and code identity are those
of the standard recipe. Only ``ball_detection/<camera>`` and
``ball_points/<camera>`` run; the people, court and scene nodes are dropped.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir

from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.pipeline.orchestration.clip_inputs import prepare_video_inputs
from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator
from src.tennis_scene.pipeline.recipes.standard import standard_definition
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ExecutionPlan,
)
from src.tennis_scene.pipeline.runtime.model_assets import file_identity
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.utils.checksum import dual_sha256
from src.utils.inference_recording import InferenceRecorder, span
from src.utils.io import json_value, load_json, write_json_atomic
from src.utils.paths import PROJECT_ROOT

CAMERAS = ("cam0", "cam1", "cam2", "cam3")
VIDEO = "video_000"
CHECKPOINT_SHA256 = "37f4c59aead00062829280ad591b3874886978891104a290f704a2c33c3c1b36"
# The #2741 replay of the same detector on the 69 clips (node 112).
REFERENCE_INPUTS = (
    PROJECT_ROOT / "knowledge/runs/run-i2741-meiji-ball-evidence/replay-inputs.json"
)
OVERRIDES = (
    "event_detection.method=rule",
    "court_kp.mode=clip",
    "court_side.mode=clip",
    "court_side.evidence=player",
    "ball_detection.enabled=true",
    "ball_reconstruction.enabled=true",
    "player_association.players_per_side=2",
)
STAGES = ("ball_detection", "ball_points")
LOGGER = logging.getLogger(__name__)


def runtime_config(checkpoint_root: Path, device: str) -> PipelineRuntimeConfig:
    config_dir = PROJECT_ROOT / "src/tennis_scene/configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        config = compose(
            config_name="pipeline",
            overrides=[
                f"paths.checkpoint_root={checkpoint_root}",
                f"device={device}",
                *OVERRIDES,
            ],
        )
    return PipelineRuntimeConfig.from_config(config)


def require_reference_detector(cfg: PipelineRuntimeConfig) -> dict[str, Any]:
    """Stop unless the detector and smoothing match the 69-clip replay."""
    reference = load_json(REFERENCE_INPUTS)["config"]
    settings = json_value(cfg.processing_settings)
    detector = settings["ball_detection"]
    smoothing = settings["ball_smoothing"]
    if (
        detector != reference["ball_detection"]
        or smoothing != reference["ball_smoothing"]
    ):
        raise ValueError("Ball detector or smoothing differs from the node 112 replay")
    return {
        "ball_detection": detector,
        "ball_smoothing": smoothing,
        "ball_points": settings["ball_points"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", help="cpu only for a smoke run.")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Bind the first chunk and print the plan without CUDA or writes.",
    )
    args = parser.parse_args()
    if not all(
        p.is_absolute() for p in (args.dataset, args.checkpoint_root, args.output)
    ):
        parser.error("Provide absolute dataset, checkpoint root and output paths.")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    dataset, output = args.dataset.resolve(), args.output.resolve()
    cfg = runtime_config(args.checkpoint_root, args.device)
    ball_settings = require_reference_detector(cfg)
    orchestrator = TennisSceneOrchestrator(cfg)
    checkpoint = file_identity(cfg.ball_detection.checkpoint)
    if checkpoint["sha256"] != CHECKPOINT_SHA256:
        raise ValueError(f"Unexpected i935 checkpoint SHA-256: {checkpoint['sha256']}")
    dataset_sha = dual_sha256(dataset / "dataset.json")

    def ball_nodes(source: Any) -> tuple[Any, ...]:
        nodes = standard_definition(
            cfg, source, code_identity=orchestrator.code_identity
        )
        kept = tuple(node for node in nodes if node.name.split("/")[0] in STAGES)
        if sorted(node.name for node in kept) != sorted(
            f"{stage}/{camera}" for stage in STAGES for camera in CAMERAS
        ):
            raise ValueError("Unexpected ball nodes in the standard definition")
        return kept

    if args.preflight:
        _, prepared = prepare_video_inputs(dataset, VIDEO)
        nodes = ball_nodes(prepared[0].media.source)
        print(
            json.dumps(
                {
                    "clips": [clip.inputs.record.clip_id for clip in prepared],
                    "code_identity": orchestrator.code_identity,
                    "plan": [
                        (
                            n.name,
                            n.io.output_schema,
                            n.io.version,
                            sorted(n.bindings.items()),
                        )
                        for n in nodes
                    ],
                    "settings": ball_settings,
                },
                allow_nan=False,
            )
        )
        return

    run_id = os.environ["TENNIS_RUN_ID"]
    attempt = output / "attempts" / run_id
    attempt.mkdir(parents=True, exist_ok=False)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    metadata = json_value(
        {
            "git_head": head,
            "code_identity": orchestrator.code_identity,
            "checkpoint": checkpoint,
            "settings": ball_settings,
            "dataset": dataset,
            "dataset_sha256": dataset_sha,
        }
    )
    device = cfg.ball_detection.device
    recorder = InferenceRecorder(
        attempt / "recording.json",
        metadata=metadata,
        devices=(device,) if device.startswith("cuda") else (),
        synchronize_cuda=False,
    )
    progress: dict[str, Any] = {"status": "running", "clips": {}, **metadata}
    progress_path = attempt / "progress.json"
    write_json_atomic(progress_path, progress)
    try:
        with recorder:
            with span("preprocess", operation="prepare_video_inputs"):
                dataset_id, prepared = prepare_video_inputs(dataset, VIDEO)
            if dataset_id != "meiji_4cam" or any(
                clip.media.source.camera_ids != CAMERAS for clip in prepared
            ):
                raise ValueError("Expected Meiji-4cam chunks with cam0 through cam3.")
            clips = [
                ClipExecution(
                    clip.inputs.record.clip_id,
                    ball_nodes(clip.media.source),
                    ClipStore(
                        output / "store" / clip.inputs.record.clip_id,
                        json_value(clip.media.source),
                        memory_entries=0,
                    ),
                )
                for clip in prepared
            ]
            plan = ExecutionPlan(clips)
            by_id = {clip.inputs.record.clip_id: clip for clip in prepared}

            def completed(clip_id: str) -> None:
                by_id[clip_id].inputs.snapshot.assert_unchanged()
                progress["clips"][clip_id] = {
                    name: {
                        "status": plan.statuses[(clip_id, name)],
                        "seconds": plan.seconds.get((clip_id, name)),
                        "reference": json_value(plan.references[(clip_id, name)]),
                    }
                    for key, name in plan.order
                    if key == clip_id
                }
                write_json_atomic(progress_path, progress)
                LOGGER.info(
                    "Completed %s (%d/%d)",
                    clip_id,
                    len(progress["clips"]),
                    len(prepared),
                )
                recorder.checkpoint_events()

            PlanExecutor(plan, select_ready=lambda ready: ready[0]).run(
                on_clip_complete=completed
            )
            if (
                file_identity(cfg.ball_detection.checkpoint) != checkpoint
                or dual_sha256(dataset / "dataset.json") != dataset_sha
            ):
                raise ValueError(
                    "The checkpoint or dataset index changed during execution."
                )
            if len(progress["clips"]) != len(prepared):
                raise RuntimeError("The execution plan did not complete every chunk.")
        progress["status"] = "complete"
    except BaseException as error:
        progress.update(
            status="failed", error_type=type(error).__name__, error=str(error)
        )
        raise
    finally:
        write_json_atomic(progress_path, progress)


if __name__ == "__main__":
    main()
