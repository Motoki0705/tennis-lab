"""Execute a subset of the standard recipe using per-clip component stores."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

from hydra import compose, initialize_config_dir

from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.pipeline.orchestration.clip_inputs import (
    PreparedDatasetClip,
    prepare_video_inputs,
)
from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator
from src.tennis_scene.pipeline.provenance.video_artifact import store_lock
from src.tennis_scene.pipeline.recipes.standard import standard_definition
from src.tennis_scene.pipeline.runtime.batching import BatchConfig
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ExecutionPlan,
)
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.video_court.store import VideoCourtArtifact
from src.tennis_scene.pipeline.video_court_side.artifact import VideoCourtSideArtifact
from src.tennis_scene.unsegmented.ball import (
    COMPONENT_RECEIPT_SCHEMA,
    read_ball_receipt,
)
from src.tennis_scene.unsegmented.media import (
    MEDIA_BINDING,
    chunk_frame_spans,
    media_inputs_digest,
    read_media_binding,
)
from src.utils.checksum import dual_sha256
from src.utils.io import json_value, load_json, write_json_atomic
from src.utils.paths import PROJECT_ROOT

BALL_STAGES = frozenset({"ball_detection", "ball_points"})


def runtime_config(
    checkpoint_root: Path, device: str, overrides: Sequence[str] = ()
) -> PipelineRuntimeConfig:
    with initialize_config_dir(
        version_base="1.3", config_dir=str(PROJECT_ROOT / "src/tennis_scene/configs")
    ):
        config = compose(
            config_name="pipeline",
            overrides=[
                f"paths.checkpoint_root={checkpoint_root.resolve()}",
                f"device={device}",
                "court_side.evidence=player",
                *overrides,
            ],
        )
    return PipelineRuntimeConfig.from_config(
        config, bind_inputs=False, bind_event_detection=False
    )


def execute_components(
    dataset: Path,
    video_id: str,
    output: Path,
    receipt: Path,
    cfg: PipelineRuntimeConfig,
    targets: frozenset[str],
    *,
    keep: frozenset[str] | None = None,
    court: VideoCourtArtifact | None = None,
    side: VideoCourtSideArtifact | None = None,
    batching: BatchConfig | None = None,
    detector_receipt: Path | None = None,
    upstream_sha256: str | None = None,
) -> dict[str, Any]:
    """Complete the named node families, reusing compatible artifacts on retry."""
    began = perf_counter()
    dataset = dataset.resolve()
    output = output.resolve()
    if output.is_relative_to(dataset) or dataset.is_relative_to(output):
        raise ValueError("Component output and media dataset must be separate")
    index = dataset / "dataset.json"
    dataset_sha = dual_sha256(index)
    binding_path = dataset / MEDIA_BINDING
    dataset_id, prepared = prepare_video_inputs(dataset, video_id)
    binding, binding_pin = read_media_binding(
        dataset, dataset_id, video_id, "chunk" if targets == BALL_STAGES else "window"
    )
    inputs_pin = media_inputs_digest(dataset_sha, binding_pin, prepared)
    if targets == BALL_STAGES:
        chunk_frame_spans(
            [load_json(clip.inputs.manifest_path) for clip in prepared], binding
        )
    orchestrator = TennisSceneOrchestrator(cfg)
    by_id = {clip.inputs.record.clip_id: clip for clip in prepared}
    replay = None
    detector_pin = None
    if detector_receipt is not None:
        if (
            keep != BALL_STAGES
            or targets != BALL_STAGES
            or detector_receipt.resolve() == receipt.resolve()
        ):
            raise ValueError("Ball detector replay requires a separate result receipt")
        detector_pin = dual_sha256(detector_receipt)
        replay = read_ball_receipt(
            detector_receipt, video_id=video_id, inputs_sha256=inputs_pin
        )
        if replay["clips"].keys() != by_id.keys():
            raise ValueError("Detector receipt and chunk inventories differ")
    progress: dict[str, Any] = {
        "schema": COMPONENT_RECEIPT_SCHEMA,
        "status": "running",
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "code_identity": orchestrator.code_identity,
        "dataset_id": dataset_id,
        "video_id": video_id,
        "dataset_sha256": dataset_sha,
        "inputs_sha256": inputs_pin,
        "upstream_sha256": upstream_sha256,
        "targets": sorted(targets),
        "clips": {},
    }
    if detector_pin is not None:
        progress["detector_receipt_sha256"] = detector_pin
    with store_lock(output, ".unsegmented-components.lock"):
        write_json_atomic(receipt, progress)
        try:
            plan = ExecutionPlan(
                [
                    _clip_execution(
                        clip,
                        output,
                        cfg,
                        orchestrator.code_identity,
                        targets,
                        keep,
                        court,
                        side,
                        replay,
                    )
                    for clip in prepared
                ]
            )

            def completed(clip_id: str) -> None:
                clip = by_id[clip_id]
                clip.inputs.snapshot.assert_unchanged()
                progress["clips"][clip_id] = {
                    name: {
                        "status": plan.statuses[(clip_id, name)],
                        "seconds": plan.seconds.get((clip_id, name)),
                        "reference": json_value(plan.references[(clip_id, name)]),
                    }
                    for key, name in plan.order
                    if key == clip_id and (key, name) in plan.required
                }
                write_json_atomic(receipt, progress)
                print(
                    f"Completed {clip_id} ({len(progress['clips'])}/{len(prepared)})",
                    flush=True,
                )

            PlanExecutor(
                plan, select_ready=lambda ready: ready[0], batching=batching
            ).run(on_clip_complete=completed)
            if (
                dual_sha256(index) != dataset_sha
                or dual_sha256(binding_path) != binding_pin
                or progress["clips"].keys() != by_id.keys()
                or detector_receipt is not None
                and dual_sha256(detector_receipt) != detector_pin
            ):
                raise ValueError(
                    "Dataset inventory changed or the plan did not complete every clip"
                )
            progress["status"] = "complete"
        except BaseException as error:
            progress.update(
                status="failed", error_type=type(error).__name__, error=str(error)
            )
            raise
        finally:
            progress["wall_seconds"] = perf_counter() - began
            write_json_atomic(receipt, progress)
    return progress


def _clip_execution(
    clip: PreparedDatasetClip,
    output: Path,
    cfg: PipelineRuntimeConfig,
    code_identity: str,
    targets: frozenset[str],
    keep: frozenset[str] | None,
    court: VideoCourtArtifact | None,
    side: VideoCourtSideArtifact | None,
    replay: dict[str, Any] | None,
) -> ClipExecution:
    source = clip.media.source
    nodes = standard_definition(
        cfg,
        source,
        code_identity=code_identity,
        video_court=court,
        video_court_side=side,
        ball_prefix_only=keep == BALL_STAGES,
    )
    if keep is not None:
        nodes = tuple(node for node in nodes if node.name.split("/")[0] in keep)
    nodes = tuple(
        replace(node, component_origin_only=True)
        if node.name.split("/")[0] in BALL_STAGES
        else node
        for node in nodes
    )
    names = tuple(node.name for node in nodes if node.name.split("/")[0] in targets)
    if {name.split("/")[0] for name in names} != targets:
        raise ValueError(
            f"{source.clip_id}: standard recipe lacks requested stages {sorted(targets)}"
        )
    store = ClipStore(output / source.clip_id, json_value(source), memory_entries=0)
    if replay is not None:
        refs = replay["clips"][source.clip_id]
        for name in names:
            if (
                name.startswith("ball_detection/")
                and json_value(store.active(name)) != refs[name]["reference"]
            ):
                raise ValueError(
                    f"{source.clip_id}: saved detector reference changed for {name}"
                )
        nodes = tuple(
            replace(
                node,
                source="load",
                implementation=replay["code_identity"],
            )
            if node.name.startswith("ball_detection/")
            else node
            for node in nodes
        )
    return ClipExecution(source.clip_id, nodes, store, targets=names)
