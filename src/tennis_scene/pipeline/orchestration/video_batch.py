"""Execute a frozen video's clips in one dependency plan and model runtime."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from time import process_time
from typing import Any, Literal
from uuid import uuid4

from src.tennis_scene.generate_dataset.manifest import (
    load_dataset_manifest,
    validate_id_component,
)
from src.tennis_scene.pipeline.orchestration.clip_inputs import (
    PreparedDatasetClip,
    prepare_video_inputs,
)
from src.tennis_scene.pipeline.orchestration.dataset_publication import (
    annotation_root,
    completed_annotation,
    has_linked_annotation,
    publish_annotation,
    record_annotation_failure,
)
from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.recipes.registry import recipe_directory
from src.tennis_scene.pipeline.recipes.standard import (
    standard_definition,
    standard_scene_node,
)
from src.tennis_scene.pipeline.runtime.batching import BatchConfig, SourceMemory
from src.tennis_scene.pipeline.runtime.cpu_processes import finish_interrupt_cleanup
from src.tennis_scene.pipeline.runtime.errors import (
    ReconstructionUnavailable,
    is_clip_failure,
)
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ExecutionPlan,
    NodeKey,
)
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import (
    ClipStore,
    ClipStoreCache,
    clip_store_lock,
)
from src.tennis_scene.schema import SceneResult
from src.utils.configuration import PathRole
from src.utils.inference_recording import (
    DEFAULT_SAMPLE_INTERVAL,
    InferenceRecorder,
    measured,
    recording_context,
    span,
)
from src.utils.io import json_value, utc_now_iso, write_json_atomic

_MODEL_ALIASES = {
    "DINO": "dino", "ViTPose": "vitpose", "HMR2": "hmr2", "CLIP-ReID": "clip",
    "GVHMR": "gvhmr", "GVHMR-network": "gvhmr",
}


@dataclass(frozen=True)
class VideoClipOutcome:
    clip_id: str
    status: Literal["generated", "skipped", "failed", "blocked"]
    annotation_path: Path | None = None
    error: str | None = None


@dataclass(frozen=True)
class VideoBatchResult:
    outcomes: tuple[VideoClipOutcome, ...]
    progress_path: Path
    plan: ExecutionPlan

    @property
    def exit_code(self) -> int:
        return int(any(outcome.status in {"failed", "blocked"} for outcome in self.outcomes))


class VideoBatchProgress:
    """An atomic progress receipt, with the C1 recording kept beside it."""

    def __init__(self, directory: Path, video_id: str, pipeline_yaml: str,
                 *, overwrite: bool, continue_on_error: bool, recording_devices: Sequence[str],
                 batching: BatchConfig, recording_sample_interval: float, synchronize_cuda: bool,
                 record_preflight_failure: bool) -> None:
        self.path = directory / uuid4().hex / "progress.json"
        cross_source = batching.enabled and any(batching.sizes.for_model(name) > 1 for name in batching.sizes.__slots__)
        self.recorder = InferenceRecorder(self.path.with_name("recording.json") if record_preflight_failure else None,
            devices=recording_devices, sample_interval=recording_sample_interval, synchronize_cuda=synchronize_cuda,
            model_aliases=_MODEL_ALIASES, on_worker_event=self._collect_event,
            metadata={"video_id": video_id, "batching": json_value(batching),
                      "condition": "model_reuse_and_batching" if cross_source else "model_reuse_only"})
        self.plan: ExecutionPlan | None = None
        self.outcomes: dict[str, VideoClipOutcome] = {}
        self.cursor = 0
        self.document: dict[str, Any] = {
            "schema": "tennis_scene_video_batch_v1", "dataset_id": None, "video_id": video_id,
            "status": "running", "started_at": utc_now_iso(), "active_node": None,
            "active_cpu_nodes": [],
            "pipeline_config_yaml": pipeline_yaml, "publication_identity": {},
            "overwrite": overwrite, "continue_on_error": continue_on_error,
            "batching": json_value(batching), "passes": [],
            "targets": [], "clips": {},
            "nodes": {}, "models": [], "batch_shapes": {}, "recording": "recording.json",
        }

    def bind_inputs(self, dataset_id: str, prepared: Sequence[PreparedDatasetClip]) -> None:
        self.recorder.destination = self.path.with_name("recording.json")
        self.recorder.metadata["dataset_id"] = dataset_id
        self.document["dataset_id"] = dataset_id
        self.document["targets"] = [{"record": clip.inputs.record.to_dict(), "manifest_sha256": clip.inputs.manifest_sha256,
                                     "media_sha256": dict(clip.inputs.media_sha256)} for clip in prepared]
        self.document["clips"] = {clip.inputs.record.clip_id: {"status": "pending"} for clip in prepared}
        self.flush()

    def _collect_events(self) -> None:
        events = self.recorder.events[self.cursor:]
        self.cursor += len(events)
        for event in events:
            self._collect_event(event)

    def _collect_event(self, event: dict[str, Any]) -> None:
        # Record actual inputs, including tail batches and flip-test crops.
        attributes = event["attributes"]
        if event["stage"] in {"model_load", "model_unload"}:
            self.document["models"].append(event)
        if event["stage"] == "inference" and "batch_shape" in attributes:
            name = str(attributes.get("model", attributes.get("node", "unknown")))
            shape = json.dumps(attributes["batch_shape"])
            counts = self.document["batch_shapes"].setdefault(name, {})
            count = counts.setdefault(shape, {"succeeded": 0, "failed": 0, "items": attributes["batch_items"]})
            count["succeeded" if event["status"] == "ok" else "failed"] += 1

    @measured("progress_write")
    def flush(self) -> None:
        self._collect_events()
        if self.plan is not None:
            nodes: dict[str, dict[str, Any]] = {clip_id: {} for clip_id in self.plan.clips}
            for clip_id, name in self.plan.order:
                key = clip_id, name
                nodes[clip_id][name] = {"status": self.plan.statuses.get(key, "pending"), "seconds": self.plan.seconds.get(key)}
            self.document["nodes"] = nodes
            self.document["active_cpu_nodes"] = [list(key) for key in sorted(self.plan.in_flight)]
        write_json_atomic(self.path, self.document)

    @contextmanager
    def node_event(self, key: NodeKey) -> Iterator[None]:
        self.document["active_node"] = list(key)
        self.flush()
        try:
            yield
        finally:
            self.document["active_node"] = None
            self.flush()
            if self.recorder.checkpoint_events(consume_pending=self._collect_events):
                self.cursor = 0

    def outcome(self, outcome: VideoClipOutcome) -> None:
        self.outcomes[outcome.clip_id] = outcome
        self.document["clips"][outcome.clip_id] = json_value(outcome)
        self.flush()


def _require_full_video(dataset_directory: Path, video_id: str, clip_ids: Sequence[str] | None, *, operation: str) -> None:
    if clip_ids is not None:
        dataset = load_dataset_manifest(dataset_directory)
        all_ids = {key for key, record in dataset.clips.items() if record.video_id == video_id}
        if set(clip_ids) != all_ids:
            raise ValueError(f"{operation} requires every registered clip of the video")


def run_video_batch(dataset_directory: Path, video_id: str, orchestrator: TennisSceneOrchestrator, *,
                    pipeline_config_yaml: str, clip_ids: Sequence[str] | None = None,
                    overwrite: bool = False, continue_on_error: bool = True,
                    progress_directory: Path | None = None,
                    recording_devices: Sequence[str] = (), batching: BatchConfig | None = None,
                    recording_sample_interval: float = DEFAULT_SAMPLE_INTERVAL,
                    synchronize_cuda: bool = True) -> VideoBatchResult:
    """Preflight the fixed inputs, then drain the plan using explicit batch limits."""
    cfg = orchestrator.config
    linking = cfg.player_identity_linking
    batching = BatchConfig() if batching is None else batching
    if batching.enabled and (cfg.people.uses_tensorrt or cfg.people.uses_alternative_models):
        runtime = cfg.people.runtime
        detector = cfg.people.detector_runtime
        pose = cfg.people.pose_runtime
        sizes = {
            name: size
            for name, size, engines in (
                ("dino", detector.batch_size, detector.engines or cfg.people.detector == "rfdetr-l"),
                ("vitpose", pose.batch_size, pose.engines or cfg.people.pose == "rtmpose-x"),
                ("clip", runtime.clip_reid.batch_size, runtime.clip_reid.backend.engines),
                ("hmr2", runtime.hmr2.batch_size, runtime.hmr2.backend.engines),
            )
            if engines
        }
        batching = replace(batching, sizes=replace(batching.sizes, **sizes))
    store_cache = ClipStoreCache(batching.store_cache_bytes)
    if cfg.max_frames is not None or cfg.direct_annotation is not None:
        raise ValueError("Video batches require complete clips and the model pipeline")
    if linking is not None and not (cfg.enabled["person_observations"] and cfg.enabled["player_reconstruction"]):
        raise ValueError("player_identity_linking requires person observations and player reconstruction")
    cfg.resolver.validate(PathRole.DATA, dataset_directory)
    validate_id_component(video_id, field_name="video_id")
    video_root = recipe_directory(dataset_directory / "videos" / video_id / "annotations" / "tennis_scene", cfg.recipe,
                                  people_models=cfg.people.selection)
    publication_directory = video_root / "player_identity"
    directory = video_root / "batch" if progress_directory is None else progress_directory
    progress = VideoBatchProgress(directory, video_id, pipeline_config_yaml,
        overwrite=overwrite, continue_on_error=continue_on_error, recording_devices=recording_devices, batching=batching,
        recording_sample_interval=recording_sample_interval, synchronize_cuda=synchronize_cuda,
        record_preflight_failure=progress_directory is not None)
    bound: dict[str, PreparedDatasetClip] = {}
    clips = []
    link_state: dict[str, Any] = {}
    if linking is not None:
        progress.document["player_identity_linking"] = link_state
        link_state.update(status="pending", settings=json_value(linking), clips={})

    def failed(clip_id: str, error: Exception) -> None:
        clip = bound[clip_id]
        message = record_annotation_failure(clip.inputs.clip_dir, clip_id, error, publication_identity=identity)
        progress.outcome(VideoClipOutcome(clip_id, "failed", error=message))
        if linking is not None:
            link_state["clips"][clip_id] = {"status": "failed", "error": message}
        if isinstance(error, ReconstructionUnavailable):
            progress.document["clips"][clip_id].update(reason=error.reason, diagnostics=json_value(error.diagnostics))
            progress.flush()

    try:
        with progress.recorder, ExitStack() as locks:
            progress.document["active_stage"] = "prepare_video_inputs"
            with span("preprocess", operation="prepare_video_inputs"):
                if linking is not None:
                    _require_full_video(dataset_directory, video_id, clip_ids, operation="player_identity_linking")
                dataset_id, prepared = prepare_video_inputs(dataset_directory, video_id, clip_ids)
                for clip in prepared:
                    for video in clip.media.source.videos:
                        cfg.resolver.validate(PathRole.DATA, video.path)
            locks.enter_context(clip_store_lock(video_root))
            bound = {clip.inputs.record.clip_id: clip for clip in prepared}
            progress.bind_inputs(dataset_id, prepared)
            scope = f"{dataset_id}/{video_id}"
            starts: dict[str, float] = {}
            external = None
            if linking is not None:
                from src.tennis_scene.player_identity.gallery import (
                    load_identity_gallery,
                )
                from src.tennis_scene.player_identity.linking_config import (
                    EXPLICIT_CLIP,
                )
                from src.utils.inference_benchmark_inputs import read_pinned_json

                for key, clip in bound.items():
                    manifest = read_pinned_json(clip.inputs.manifest_path, clip.inputs.manifest_sha256)
                    start = manifest["global_start_sec"]
                    if type(start) not in (int, float) or not math.isfinite(start) or start < 0:
                        raise ValueError(f"{key}: player_identity_linking requires a finite nonnegative global_start_sec")
                    starts[key] = float(start)
                if linking.init_mode == EXPLICIT_CLIP and linking.clip_id not in bound:
                    raise ValueError(f"Explicit identity anchor clip does not belong to this video: {linking.clip_id}")
                if linking.external_registry is not None:
                    assert linking.external_registry_sha256 is not None
                    external = load_identity_gallery(linking.external_registry, linking.external_registry_sha256,
                                                     identity_scope=scope, encoder=linking.encoder)
                link_state.update(identity_scope=scope, clips={key: {"status": "pending"} for key in bound})
            progress.document["active_stage"] = "prepare_video_court"
            with span("preprocess", operation="prepare_video_court"):
                if cfg.video_court is not None and (cfg.video_court.dataset_id, cfg.video_court.video_id) != (dataset_id, video_id):
                    raise ValueError("Shared court configuration belongs to another dataset/video")
                video_court = orchestrator.prepare_video_court()
                if video_court is not None:
                    for clip in prepared:
                        video_court.bind(clip.media.source)
                    progress.document["video_court"] = {
                        "artifact_digest": video_court.digest, "cameras": video_court.manifest["cameras"],
                        "unobservable_policy": cfg.video_court_unobservable_policy,
                        "drift_digest": None if cfg.video_court_drift is None else cfg.video_court_drift.digest,
                    }
            progress.document["active_stage"] = "prepare_video_court_side"
            progress.flush()
            with span("preprocess", operation="prepare_video_court_side"):
                if cfg.video_court_side is not None and (cfg.video_court_side.dataset_id, cfg.video_court_side.video_id) != (dataset_id, video_id):
                    raise ValueError("Shared court side configuration belongs to another dataset/video")
                video_court_side = orchestrator.prepare_video_court_side(video_court)
                if video_court_side is not None:
                    progress.document["video_court_side"] = {
                        "evidence": video_court_side.decision.evidence,
                        "artifact_digest": video_court_side.digest,
                        "diagnostics_digest": video_court_side.decision.diagnostics_digest,
                        "unobservable_policy": cfg.court_side_unobservable_policy,
                        "clips": {clip.inputs.record.clip_id: video_court_side.clip_report(
                            clip.inputs.record.clip_id, cfg.court_side_unobservable_policy) for clip in prepared},
                    }
            with span("measurement", operation="publication_identity"):
                identity = orchestrator.publication_identity()
            roots = {key: annotation_root(clip.inputs.clip_dir, identity) for key, clip in bound.items()}
            replace_linked = False
            if publication_directory.is_dir():
                from src.tennis_scene.pipeline.orchestration.identity_publication import (
                    recover_video_publication,
                )

                recover_video_publication(publication_directory, roots)
                replace_linked = linking is None and any(has_linked_annotation(root) for root in roots.values())
                if replace_linked:
                    _require_full_video(dataset_directory, video_id, clip_ids, operation="Replacing a linked publication")
            defer_publication = linking is not None or replace_linked
            if linking is not None:
                link_state["publication_identity_sha256"] = document_digest(identity)
            progress.document.update(publication_identity=json_value(identity), active_stage=None)
            progress.flush()
            for clip in prepared:
                inputs, source = clip.inputs, clip.media.source
                key = inputs.record.clip_id
                try:
                    if linking is None:
                        marker = completed_annotation(inputs, identity, overwrite=overwrite, replace_linked_video=replace_linked)
                        if marker is not None and not defer_publication:
                            progress.outcome(VideoClipOutcome(key, "skipped", marker))
                            continue
                    reference = cfg.camera_geometry.reference_camera
                    if reference is not None and reference not in source.camera_ids:
                        raise ValueError("Reference camera is not a source camera")
                    nodes = standard_definition(cfg, source, code_identity=orchestrator.code_identity,
                                                overrides=orchestrator.components, video_court=video_court,
                                                video_court_side=video_court_side)
                    orchestrator.validate_plan_assets(nodes)
                    store = ClipStore(roots[key], json_value(source), memory_entries=0, shared_cache=store_cache,
                                      defer_adoption=defer_publication)
                    spec = ClipExecution(
                        key, nodes, store, overwrite=cfg.cache_overwrite, scene_node=standard_scene_node(cfg),
                    )
                    if defer_publication:
                        spec.preflight_load_artifacts()
                    clips.append(spec)
                except Exception as error:
                    failed(key, error)
                    if not continue_on_error or not is_clip_failure(error):
                        raise
            with span("planning", operation="build_execution_plan"):
                plan = ExecutionPlan(clips)
            progress.plan = plan
            executor = PlanExecutor(plan, model_event=orchestrator.model_event, node_event=progress.node_event, batching=batching)

            def verify_for_export(clip_id: str) -> None:
                clip = bound[clip_id]
                clip.inputs.snapshot.assert_unchanged()
                orchestrator.verify_clip_inputs(clip.media.snapshot, video_court=video_court, video_court_side=video_court_side)

            def finalize(clip_id: str) -> tuple[SceneResult, Path]:
                memory = SourceMemory(executor.working_memory) if batching.enabled else None
                try:
                    return executor.finalize_clip(clip_id, memory=memory)
                finally:
                    if memory is not None:
                        memory.close()

            def publish(clip_id: str) -> None:
                scene, archive = finalize(clip_id)
                marker = publish_annotation(bound[clip_id].inputs, scene, pipeline_config_yaml=pipeline_config_yaml,
                                            publication_identity=identity, expected_scene=archive)
                progress.outcome(VideoClipOutcome(clip_id, "generated", marker))

            runnable = [] if defer_publication and progress.outcomes else clips
            pass_size = batching.clips_per_pass or max(1, len(runnable))
            progress.recorder.metadata["passes"] = progress.document["passes"]
            try:
                for offset in range(0, len(runnable), pass_size):
                    clip_group = {spec.clip_id for spec in runnable[offset:offset + pass_size]}
                    pass_index = len(progress.document["passes"])
                    progress.document["passes"].append({"index": pass_index, "clips": [key for key in bound if key in clip_group]})
                    targets = [key for key in plan.order if key in plan.required and key[0] in clip_group]
                    with recording_context(video_pass=pass_index), span("video_pass", clip_count=len(clip_group)):
                        executor.run(targets=targets, on_clip_complete=None if defer_publication else publish,
                                     continue_on_error=continue_on_error, on_clip_error=failed,
                                     before_export=None if defer_publication else verify_for_export)
            finally:
                budget = {"working_peak_bytes": executor.working_memory.peak, "store_cache_peak_bytes": store_cache.peak_bytes}
                progress.recorder.metadata["budget"] = progress.document["budget"] = budget
            if defer_publication and progress.outcomes:
                message = "At least one clip failed before video scene publication"
                if linking is not None:
                    link_state.update(status="blocked", error=message)
                for key in bound.keys() - progress.outcomes.keys():
                    if linking is not None:
                        link_state["clips"][key] = {"status": "blocked"}
                    progress.outcome(VideoClipOutcome(key, "blocked", error=message))
            elif linking is not None:
                progress.document["active_stage"] = "player_identity_linking"
                from src.tennis_scene.pipeline.components.people.player_identity_features import (
                    IDENTITY_FEATURES_NODE,
                )
                from src.tennis_scene.pipeline.orchestration.identity_publication import (
                    publish_linked_video,
                )
                from src.tennis_scene.player_identity.linking import (
                    ClipDescriptors,
                    link_players,
                )

                progress.flush()
                descriptors = []
                for key, clip in bound.items():
                    if not plan.clip_complete(key):
                        raise ValueError(f"Cannot link an incomplete clip: {key}")
                    orchestrator.verify_clip_inputs(clip.media.snapshot, video_court=video_court, video_court_side=video_court_side)
                    features = executor.output((key, IDENTITY_FEATURES_NODE))
                    descriptors.append(ClipDescriptors(key, starts[key], features))
                start_cpu = process_time()
                with span("postprocess", operation="player_identity_linking"):
                    linked = link_players(descriptors, linking, identity_scope=scope, external=external)
                link_state["solver_cpu_ms"] = (process_time() - start_cpu) * 1000.0
                link_state.update(publish_linked_video(
                    publication_directory, executor, bound, linked, linking, identity=identity, pipeline_yaml=pipeline_config_yaml,
                ))
                for key, record in link_state["clips"].items():
                    progress.outcome(VideoClipOutcome(key, "skipped" if record["status"] == "reused" else "generated",
                                                      Path(record["annotation_path"])))
                progress.document["active_stage"] = None
            elif replace_linked:
                from src.tennis_scene.pipeline.orchestration.identity_publication import (
                    publish_unlinked_video,
                )

                progress.document["active_stage"] = "replace_linked_publication"
                progress.flush()
                completed = {}
                for key in bound:
                    verify_for_export(key)
                    completed[key] = finalize(key)
                markers = publish_unlinked_video(
                    publication_directory, executor, bound, completed,
                    identity=identity, pipeline_yaml=pipeline_config_yaml,
                )
                for key, marker_path in markers.items():
                    progress.outcome(VideoClipOutcome(key, "generated", marker_path))
                progress.document["active_stage"] = None
            progress.recorder.metadata["outcomes"] = json_value(progress.outcomes)
    except BaseException as error:
        with finish_interrupt_cleanup():
            progress.document.update(status="interrupted" if not isinstance(error, Exception) else "failed",
                                     error=str(error), error_type=type(error).__name__)
            if linking is not None:
                link_state.update(status="failed", error=str(error))
            if progress.plan is not None:
                for clip_id in progress.plan.clips:
                    if clip_id not in progress.outcomes:
                        progress.plan.block_clip(clip_id)
            for clip_id in bound:
                if clip_id not in progress.outcomes:
                    if linking is not None and clip_id in link_state["clips"]:
                        link_state["clips"][clip_id] = {"status": "blocked"}
                    progress.outcome(VideoClipOutcome(clip_id, "blocked", error=str(error)))
        raise
    else:
        progress.document["status"] = "failed" if any(o.status == "failed" for o in progress.outcomes.values()) else "complete"
    finally:
        if progress.recorder.destination is not None:
            with finish_interrupt_cleanup():
                progress.document["finished_at"] = utc_now_iso()
                progress.flush()
    return VideoBatchResult(tuple(progress.outcomes[key] for key in bound), progress.path, plan)
