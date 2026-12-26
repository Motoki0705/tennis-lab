"""Generate a match reconstruction from raw videos and saved human edits."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from src.tasks.base.annotation.reproducibility import checkout_identity
from src.tasks.base.annotation.worker_decision import load_worker_decision
from src.tasks.base.annotation.workers.isolation import (
    python_runtime_paths,
    require_private_paths,
)
from src.tennis_scene.analytics.input_policy import SEQUENCE_MODES
from src.tennis_scene.analytics.match_build.build import (
    PolicyChoice,
    build_match_analytics,
)
from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE
from src.tennis_scene.camera_clock import CameraClock
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.human_annotation.export import ExportSettings
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.multiview_tracking.schema import (
    PlayersPerSide,
    players_document,
    side_players,
)
from src.tennis_scene.pipeline.imports.external_ball_geometry import (
    PinnedBallCourt,
    read_prepared_geometry,
)
from src.tennis_scene.pipeline.orchestration.clip_inputs import (
    PreparedDatasetClip,
    prepare_video_inputs,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import source_digests
from src.tennis_scene.pipeline.provenance.video_artifact import store_lock
from src.tennis_scene.pipeline.runtime.cpu_workers import _require_no_cuda
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef
from src.tennis_scene.point_outcome_review.server import (
    DEFAULT_REVIEW_PORT,
    add_review_port_argument,
)
from src.utils.checksum import dual_sha256
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.configuration.output_layout import register_output_resolvers
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

from .ai_annotation import (
    ANNOTATION_MODELS,
    DEFAULT_ANNOTATION_MODEL,
    annotate_beside,
    materialize_events,
)
from .annotation_import import ImportedAnnotations
from .carry_over import CarriedMatch
from .clip_encoder import ENCODERS, clip_encoder
from .clip_stages import ClipStages
from .deadline import (
    WORKER_FD,
    announce_stage,
    stage_timeout_seconds,
    supervise,
)
from .geometry import (
    bind_court,
    build_camera_clock,
    build_court,
    build_court_side,
    match_model_identity,
    prepare_geometry,
)
from .gpu_job import MatchGPUJob, allocated_job, require_shared_gpu
from .gpu_queue import (
    CALLER_CUDA_DEVICES,
    GPU_WORKER_FLAG,
    GPUStage,
    GPUStageTimeout,
    MatchGPUQueue,
)
from .inputs import (
    export_media,
    input_snapshot,
    media_plans,
    missing_human_inputs,
    missing_project_edits,
    prepare_inputs,
    require_sampled_lengths,
)
from .progress import MatchProgress
from .publication import publish_match, resume_published_match
from .reconstruction import (
    adopt_tracked_scene,
    candidates_and_tracks,
    link_identities,
    longest_first,
    publish_events,
    record_court_sides,
    scene_working_bytes,
    triangulate,
)

LOG = logging.getLogger(__name__)
PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.match_pipeline",
    fields=(
        BoundaryPathField(
            "match_directory",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
        ),
        BoundaryPathField(
            "output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.DIRECTORY
        ),
        BoundaryPathField(
            "annotations",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
        ),
        BoundaryPathField(
            "external_assets",
            PathRole.EXTERNAL_ASSET,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
        ),
        BoundaryPathField(
            "statistics_output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            required=False,
        ),
        BoundaryPathField(
            "fact_policy",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
        ),
    ),
)


def pipeline_config(
    parent: Path,
    workspace: Path,
    *,
    external_assets: Path | None = None,
    person_detector: str | None = None,
    person_pose: str | None = None,
    max_sampled_frames: int | None = None,
) -> DictConfig:
    if not OmegaConf.has_resolver("tennis_output"):
        register_output_resolvers()
    configs = PROJECT_ROOT / "src" / "tennis_scene" / "configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(configs)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "event_detection.method=rule",
                "ball_detection.enabled=false",
                "ball_detection.checkpoint=null",
                "ball_reconstruction.enabled=false",
                *(
                    f"people_models.{name}={value}"
                    for name, value in (
                        ("detector", person_detector),
                        ("pose", person_pose),
                    )
                    if value is not None
                ),
            ],
        )
    cfg.paths.data_root = str(parent)
    cfg.paths.artifact_root = str(parent)
    cfg.paths.output_root = str(workspace)
    if external_assets is not None:
        cfg.paths.external_asset_root = str(external_assets.resolve(strict=True))
    if max_sampled_frames is not None:
        standard = cfg.frame_sampling.max_frames
        if max_sampled_frames <= standard:
            raise ValueError(
                f"--max-sampled-frames must exceed the standard limit of {standard}"
            )
        cfg.frame_sampling.max_frames = max_sampled_frames
        # The standard TensorRT engine ends at the standard limit. PyTorch has no such limit.
        gvhmr = cfg.people_models.runtime.gvhmr
        gvhmr.backend, gvhmr.precision, gvhmr.engines = "pytorch", "fp32", []
    cfg.output_directory = "scene"
    return cfg


def _workspace(source: MatchLayout, destination: MatchLayout) -> Path:
    if source.match_id != destination.match_id or (
        destination.root.is_relative_to(source.root)
        or source.root.is_relative_to(destination.root)
    ):
        raise ValueError("Output must be a separate directory with the same match ID")
    workspace: Path = destination.root.with_name(f".{destination.match_id}-build")
    if (
        workspace.is_symlink()
        or workspace.is_relative_to(source.root)
        or source.root.is_relative_to(workspace)
    ):
        raise ValueError("Match build workspace must be separate from the source")
    return workspace


def players_argument(value: str) -> PlayersPerSide:
    """``2``, or ``1:2`` for one player at y < 0 and two at y > 0."""
    counts = [int(part) for part in value.split(":")]
    players: PlayersPerSide = counts[0] if len(counts) == 1 else counts
    side_players(players)
    return players


def clip_players_argument(value: str) -> tuple[str, PlayersPerSide]:
    name, separator, players = value.partition("=")
    if not name or not separator:
        raise ValueError(f"Expected CLIP_NAME=PLAYERS, not {value!r}")
    return name, players_argument(players)


def players_of_clips(
    names: Sequence[str],
    players_per_side: PlayersPerSide,
    clip_players: Sequence[tuple[str, PlayersPerSide]],
) -> dict[str, PlayersPerSide]:
    """The number of players in every clip: the match's, or the clip's own."""
    own = dict(clip_players)
    if len(own) != len(clip_players) or not own.keys() <= set(names):
        raise ValueError(
            f"--clip-players must name selected clips once: {[name for name, _ in clip_players]}"
        )
    return {name: own.get(name, players_per_side) for name in names}


def _run(
    args: argparse.Namespace,
    *,
    source: MatchLayout,
    destination: MatchLayout,
    annotations: Path | None,
    external_assets: Path | None,
    cuda_devices: str | None,
) -> dict:
    workspace = _workspace(source, destination)
    announce_stage("preflight", workspace)
    output = MatchLayout(workspace / "working" / destination.match_id)
    settings = ExportSettings(
        output.root,
        args.export_fps,
        args.export_width,
        args.export_height,
        args.export_crf,
        False,
    )
    code = checkout_identity(PROJECT_ROOT)
    runs_codex = not args.rebuild and annotations is None
    if runs_codex:
        worker = load_worker_decision().model_copy(
            update={"agent_model": args.annotation_model}
        )
        binary = shutil.which(args.codex_binary)
        if binary is None:
            raise ValueError("Codex binary is unavailable")
        binary = str(Path(binary).resolve())
        if shutil.which("ffmpeg") is None:
            raise ValueError("ffmpeg is required to prepare synchronized clip media")
    cfg = pipeline_config(
        output.root.parent,
        workspace,
        external_assets=external_assets,
        person_detector=args.person_detector,
        person_pose=args.person_pose,
        max_sampled_frames=args.max_sampled_frames,
    )
    runtime = PipelineRuntimeConfig.from_config(
        cfg, bind_inputs=False, bind_ball_detection=False
    )
    extension_path = None
    # A rebuild never runs the detector.
    if (
        not args.rebuild
        and runtime.people.detector == "dino"
        and not runtime.people.detector_runtime.engines
    ):
        extension = os.environ.get("TENNIS_LAB_DINO_EXTENSION")
        if not extension or not Path(extension).is_file():
            raise ValueError(
                "Select the installed DINO CUDA binary with TENNIS_LAB_DINO_EXTENSION"
            )
        extension_path = Path(extension)
    if runs_codex:
        require_private_paths(
            (
                PROJECT_ROOT,
                source.root,
                workspace,
                runtime.roots.checkpoint_root,
                runtime.roots.external_asset_root,
            ),
            additional_runtime=python_runtime_paths(),
        )
    implementation = document_digest(source_digests(PROJECT_ROOT / "src"))
    reconstruction_identity: dict[str, Any] = {
        "models": match_model_identity(runtime),
        "players_per_side": players_document(args.players_per_side),
    }
    if args.clip_players:
        reconstruction_identity["clip_players"] = {
            name: players_document(players) for name, players in args.clip_players
        }
    if args.max_sampled_frames is not None:
        reconstruction_identity["max_sampled_frames"] = args.max_sampled_frames
    if extension_path is not None:
        reconstruction_identity["dino_extension_sha256"] = dual_sha256(extension_path)

    with store_lock(workspace, ".build.lock"):
        announce_stage("input_validation", workspace)
        project, fingerprints = input_snapshot(source, args.clip)
        if args.statistics_output is not None:
            reason = missing_project_edits(project, None)
            if reason is not None:
                return _record_human_input_wait(workspace, reason)
        if (
            not (workspace / "progress.json").is_file()
            and destination.root.exists()
            and any(destination.root.iterdir())
        ):
            raise ValueError(
                "Output already contains files without a match build receipt"
            )
        names = [clip.clip_key for clip in project.clips]
        players = players_of_clips(names, args.players_per_side, args.clip_players)
        # What these edits would export into the source match, to check its clips.
        published = replace(settings, output_dir=source.root)
        require_sampled_lengths(
            [plan for plan in media_plans(source, published) if plan.clip_name in names],
            runtime.sampling_max_frames,
        )
        carried = (
            CarriedMatch.open(source, fingerprints, names) if args.rebuild else None
        )
        imported = (
            None
            if annotations is None
            else ImportedAnnotations.open(annotations, source, names)
        )
        identity: dict[str, Any] = {
            "match_id": source.match_id,
            "inputs": fingerprints,
            "clips": names,
            "code": list(code),
            "reconstruction": document_digest(reconstruction_identity),
            "export": {
                "fps": settings.fps,
                "width": settings.width,
                "height": settings.height,
                "crf": settings.crf,
            },
        }
        if carried is not None:
            identity["carried_over"] = carried.identity()
        elif imported is not None:
            identity["annotation"] = imported.identity()
        else:
            identity["export"]["encoder"] = args.export_encoder
            identity["annotation"] = {
                "model": worker.agent_model,
                "effort": worker.agent_effort,
                "codex_sha256": dual_sha256(Path(binary)),
            }
        state = MatchProgress(
            workspace / "progress.json", destination.root.parent, identity
        )
        publication = partial(publish_match, output, destination, workspace)
        receipt = state.completed_stage("manifest")
        if receipt is not None:
            announce_stage("manifest", workspace)
            verified: dict[str, Any] = resume_published_match(
                destination,
                receipt,
                state.root,
                register_review=args.statistics_output is not None,
            )
            print("manifest: reused", flush=True)
            return verified
        output.root.mkdir(parents=True, exist_ok=True)
        if carried is not None:
            state.run("carry_over/labels", partial(carried.labels, output))
        state.run(
            "match_inputs",
            lambda: prepare_inputs(source, output, project, fingerprints),
        )
        annotation_dir = workspace / "ai_annotation"
        court_work = workspace / "court"
        court_work.mkdir(exist_ok=True)
        gpu = (MatchGPUJob if args.gpu_stages == "job" else MatchGPUQueue)(
            workspace, extension_path, cuda_devices, args.gpu_processes
        )

        def run_gpu(
            stage: GPUStage, clips: tuple[PreparedDatasetClip, ...], **inputs: Any
        ) -> None:
            payload = {
                "match_id": output.match_id,
                "clips": clips,
                "config": OmegaConf.to_yaml(cfg, resolve=True),
                "code": code,
                "implementation": implementation,
                **inputs,
            }
            state.run(stage.value, lambda: gpu.run(stage, payload))

        announce_stage("media_plan", workspace)
        if carried is None:
            exported = {}
            annotations_of_clips: AbstractContextManager[
                Callable[[PreparedDatasetClip], object]
            ]
            if imported is None:
                annotations_of_clips = annotate_beside(
                    output,
                    annotation_dir,
                    state,
                    binary=binary,
                    worker=worker,
                    players_per_side=args.players_per_side,
                    parallel=args.annotation_parallel,
                )
                encode = clip_encoder(args.export_encoder, cuda_devices)
                media = {
                    plan.clip_name: partial(
                        export_media, plan, settings, workspace, encode
                    )
                    for plan in media_plans(output, settings)
                }
            else:
                annotation_dir.mkdir(exist_ok=True)
                annotations_of_clips = nullcontext(
                    lambda clip: state.run(
                        f"ai_annotation/{clip.inputs.record.clip_name}",
                        lambda: imported.annotation(
                            output,
                            clip,
                            annotation_dir,
                            players_per_side=players[clip.inputs.record.clip_name],
                        ),
                    )
                )
                media = {
                    plan.clip_name: partial(imported.media, output, plan, published)
                    for plan in media_plans(source, published)
                    if plan.clip_name in names
                }
            with annotations_of_clips as annotate:
                for name, provide_media in media.items():
                    state.run(f"media/{name}", provide_media)
                    (exported[name],) = prepare_video_inputs(
                        output.root, [output.clip_id(name)]
                    )
                    annotate(exported[name])
                clips = tuple(exported[name] for name in output.clip_names())
                run_gpu(GPUStage.COURT_SEEDS, clips)
                court_pins = state.run(
                    "shared_court",
                    lambda: build_court(
                        output, clips, runtime, court_work, implementation
                    ),
                )
                court, runtime = bind_court(output, runtime, court_pins)
                run_gpu(GPUStage.OBSERVATIONS, clips, court_pins=court_pins)
        else:
            for plan in media_plans(source, published):
                state.run(
                    f"carry_over/media/{plan.clip_name}",
                    partial(carried.media, output, plan, published),
                )
            announce_stage("clip_inputs", workspace)
            clips = prepare_video_inputs(output.root)
            for clip in clips:
                state.run(
                    f"carry_over/annotation/{clip.inputs.record.clip_name}",
                    partial(carried.annotation, output, clip),
                )
            court_pins = state.run("carry_over/court", partial(carried.court, output))
            court, runtime = bind_court(output, runtime, court_pins)
            state.run(
                "carry_over/observations",
                partial(
                    carried.observations,
                    output,
                    clips,
                    runtime,
                    court,
                    implementation,
                    accepted=args.accept_observations,
                    report=workspace / "observation-differences.json",
                ),
            )
        side_pins = state.run(
            "court_side",
            lambda: build_court_side(output, clips, runtime, court, implementation),
        )
        if carried is not None:
            carried.require_orientation(
                [clip.inputs.record.clip_id for clip in clips], side_pins
            )
        pinned = PinnedBallCourt.load(
            output.court_side_store,
            side_pins["side"],
            output.court_store,
            output.court_drift_store,
        )
        by_name = {clip.inputs.record.clip_name: clip for clip in longest_first(clips)}
        with ClipStages(state, args.clip_workers) as clip_stages:
            prepared = clip_stages.run(
                "prepare_geometry",
                prepare_geometry,
                {
                    name: (clip, pinned, implementation, output.ball_positions_json(name))
                    for name, clip in by_name.items()
                },
            )
            geometry_refs = {name: saved["geometry"] for name, saved in prepared.items()}
            geometry = {
                name: read_prepared_geometry(clip, ArtifactRef(**geometry_refs[name]))
                for name, clip in by_name.items()
            }
            state.run(
                "camera_clock", lambda: build_camera_clock(output, clips, geometry)
            )
            match_clock = CameraClock.from_document(
                json.loads(output.camera_clock_json.read_text())
            )
            clocks = {
                name: match_clock.for_clip(
                    json.loads(clip.inputs.manifest_path.read_text())
                )
                for name, clip in by_name.items()
            }
            clip_stages.run(
                "tracking",
                candidates_and_tracks,
                {
                    name: (clip, pinned, clocks[name], players[name])
                    for name, clip in by_name.items()
                },
            )
            if carried is None:
                scores = {clip.clip_key: clip.score for clip in project.clips}
                clip_stages.run(
                    "annotation_events",
                    materialize_events,
                    {
                        name: (output, clip, annotation_dir, scores[name], geometry[name])
                        for name, clip in by_name.items()
                    },
                )
            clip_stages.run(
                "ball_3d",
                triangulate,
                {
                    name: (output, clip, geometry[name], clocks[name], implementation)
                    for name, clip in by_name.items()
                },
            )

        tracked = workspace / "tracked"
        run_gpu(
            GPUStage.TRACKED_SCENES,
            clips,
            geometry=geometry_refs,
            players_per_side={
                name: players_document(players[name]) for name in by_name
            },
            max_working_bytes=scene_working_bytes(
                clips, players, long_clips=args.max_sampled_frames is not None
            ),
        )
        with ClipStages(state, args.clip_workers) as clip_stages:
            clip_stages.run(
                "adopt_scenes",
                adopt_tracked_scene,
                {name: (output, clip, tracked) for name, clip in by_name.items()},
            )
            court_sides = clip_stages.run(
                "scene_events",
                publish_events,
                {
                    name: (output, clip, implementation, code[0])
                    for name, clip in by_name.items()
                },
            )
            state.run(
                "court_side_summary",
                lambda: record_court_sides(output, clips, court_sides),
            )
            state.run(
                "player_identity",
                lambda: link_identities(
                    output, clips, runtime, implementation, clip_stages
                ),
            )
        if carried is not None:
            state.run("carry_over/identities", partial(carried.identities, output))
            state.run(
                "carry_over_record",
                lambda: carried.record(output, state.document["stages"]),
            )
        summary: dict = state.run("manifest", publication)
        return summary


def _record_human_input_wait(workspace: Path, reason: str) -> dict[str, Any]:
    result = {
        "stage": "human-inputs",
        "status": "waiting_for_input",
        "reason": reason,
        "resume": "Save the missing inputs in Human Annotation and rerun the same command",
    }
    write_json_atomic(workspace / "human-inputs.json", result)
    return result


def _statistics_preflight(
    args: argparse.Namespace,
    source: MatchLayout,
    destination: MatchLayout,
    output: Path,
) -> dict[str, Any] | None:
    workspace = _workspace(source, destination)
    if any(
        output.is_relative_to(path)
        for path in (source.root, destination.root, workspace)
    ):
        raise ValueError(
            "Keep statistics output outside the input, published match and build workspace"
        )
    with store_lock(workspace, ".build.lock"):
        receipt = workspace / "human-inputs.json"
        reason = missing_human_inputs(source, args.clip)
        if reason is None:
            if receipt.exists():
                write_json_atomic(
                    receipt, {"stage": "human-inputs", "status": "complete"}
                )
            return None
        return _record_human_input_wait(workspace, reason)


def _statistics_choice(
    args: argparse.Namespace, fact_policy: Path | None
) -> PolicyChoice | None:
    if args.strict:
        return PolicyChoice("strict")
    if args.derive_fact_policy:
        return PolicyChoice("derive")
    return None if fact_policy is None else PolicyChoice("file", fact_policy)


def _review_wait(waiting: bool) -> None:
    if waiting:
        announce_stage("point-outcome-review", timeout_factor=None)
    else:
        announce_stage("analytics")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match_directory", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New match directory with the same match ID",
    )
    parser.add_argument(
        "--players-per-side",
        type=players_argument,
        metavar="N|N:M",
        required=True,
        help="1 for singles, 2 for doubles. N:M for a drill with N players on the "
        "side of the reference camera and M on the other side (needs --annotations)",
    )
    parser.add_argument(
        "--clip-players",
        type=clip_players_argument,
        action="append",
        default=[],
        metavar="CLIP_NAME=N|N:M",
        help="The players per side of one clip that differs from the match",
    )
    parser.add_argument(
        "--clip",
        action="append",
        metavar="CLIP_NAME",
        help="Select clips for a separate output match (shared court fitting requires at least three)",
    )
    parser.add_argument("--export-fps", type=float)
    parser.add_argument("--export-width", type=int)
    parser.add_argument("--export-height", type=int)
    parser.add_argument(
        "--export-crf", type=int, default=17, choices=range(52), metavar="0–51"
    )
    parser.add_argument(
        "--export-encoder",
        choices=ENCODERS,
        default="gpu",
        help="Encode the clip videos on the GPU (default) or on the CPU, "
        "which takes longer and shows moving things less sharply",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Carry clip media, annotations, the shared court and person observations "
        "over from MATCH_DIRECTORY, a published match, and rebuild the rest",
    )
    parser.add_argument(
        "--accept-observations",
        metavar="DIGEST",
        help="Use saved observations despite exactly the differences with this digest",
    )
    parser.add_argument("--person-detector", choices=("rfdetr-l", "dino"))
    parser.add_argument("--person-pose", choices=("rtmpose-x", "vitpose-h"))
    parser.add_argument(
        "--max-sampled-frames",
        type=int,
        metavar="N",
        help="Allow clips of up to N frames at ~30 fps, more than the standard limit. "
        "GVHMR then runs in PyTorch FP32 for every clip of the match",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        metavar="DIRECTORY",
        help="Take finished annotations, one CLIP_NAME.json per clip, instead of "
        "running Codex. The clips come from MATCH_DIRECTORY/clips",
    )
    parser.add_argument("--codex-binary", default="codex")
    parser.add_argument(
        "--external-assets",
        type=Path,
        help="Root containing the pinned model implementations",
    )
    parser.add_argument(
        "--gpu-stages",
        choices=("queue", "job"),
        default="queue",
        help="Send the GPU stages to the shared training queue (default), or run "
        "them here when this command is itself a GPU job of scripts/meiji_ia.py",
    )
    parser.add_argument("--annotation-parallel", type=int, default=10)
    parser.add_argument(
        "--clip-workers",
        type=int,
        default=max(1, (os.cpu_count() or 1) // 2),
        help="Processes for the CPU stages of single clips "
        "(default: half the CPU threads). The results do not depend on it",
    )
    parser.add_argument(
        "--gpu-processes",
        type=int,
        default=3,
        help="Processes that share the GPU in the stages of people and bodies "
        "(default: 3). The results do not depend on it",
    )
    parser.add_argument(
        "--annotation-model",
        choices=ANNOTATION_MODELS,
        default=DEFAULT_ANNOTATION_MODEL,
        help=f"Codex model for match annotation (default: {DEFAULT_ANNOTATION_MODEL})",
    )
    parser.add_argument(
        "--statistics-output",
        type=Path,
        help="Directory for analytics receipts and statistics",
    )
    parser.add_argument(
        "--statistics-mode",
        choices=SEQUENCE_MODES,
        help="Statistics mode (default reviewed_sequence)",
    )
    parser.add_argument("--statistics-database", choices=("cleanup", "keep"))
    add_review_port_argument(parser)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument(
        "--strict", action="store_true", help="Use the strict statistics reading"
    )
    policy.add_argument("--fact-policy", type=Path, help="Audited statistics policy")
    policy.add_argument(
        "--derive-fact-policy",
        action="store_true",
        help="Audit and derive a statistics policy",
    )
    args = parser.parse_args(argv)
    if min(args.annotation_parallel, args.clip_workers, args.gpu_processes) < 1:
        parser.error(
            "--annotation-parallel, --clip-workers and --gpu-processes must be positive"
        )
    if (
        args.annotations is None
        and not args.rebuild
        and (args.clip_players or not isinstance(args.players_per_side, int))
    ):
        parser.error("Different players per side or clip require --annotations")
    if args.rebuild and args.annotations is not None:
        parser.error("--rebuild already keeps the annotations of the published match")
    for option, saved in (
        ("--rebuild", args.rebuild),
        ("--annotations", args.annotations is not None),
    ):
        if saved and args.annotation_model != DEFAULT_ANNOTATION_MODEL:
            parser.error(f"{option} uses saved annotations and starts no model")
        if saved and args.export_encoder != parser.get_default("export_encoder"):
            parser.error(f"{option} keeps the exported clips and encodes nothing")
    if args.gpu_stages == "job":
        try:
            allocated_job()
            require_shared_gpu(args.gpu_processes)
        except ValueError as error:
            parser.error(str(error))
    if args.accept_observations is not None and not args.rebuild:
        parser.error("--accept-observations requires --rebuild")
    if args.statistics_output is None:
        if args.review_port is not None or any(
            (
                args.statistics_mode,
                args.statistics_database,
                args.strict,
                args.fact_policy,
                args.derive_fact_policy,
            )
        ):
            parser.error("Statistics options require --statistics-output")
    elif args.statistics_database is None:
        parser.error("--statistics-output requires --statistics-database")
    if os.environ.get("TENNIS_RUN_ID") and os.environ.get("TENNIS_GPU_RESOURCE"):
        parser.error("Start the match build directly. It queues its own GPU stages.")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    cuda_devices = (
        os.environ.get(CALLER_CUDA_DEVICES) if WORKER_FD in os.environ else visible
    )
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        _require_no_cuda()
        source_root = args.match_directory.expanduser().resolve(strict=True)
        output_root = args.output.expanduser().resolve()
        external = (
            None
            if args.external_assets is None
            else args.external_assets.expanduser().resolve(strict=True)
        )
        statistics = (
            None
            if args.statistics_output is None
            else args.statistics_output.expanduser().resolve()
        )
        fact_policy = (
            None
            if args.fact_policy is None
            else args.fact_policy.expanduser().resolve()
        )
        annotations = (
            None
            if args.annotations is None
            else args.annotations.expanduser().resolve(strict=True)
        )
        arguments = {"match_directory": source_root, "output": output_root}
        output_authority = output_root.parent
        if statistics is not None:
            arguments["statistics_output"] = statistics
            output_authority = Path(
                os.path.commonpath((output_authority, statistics.parent))
            )
        if fact_policy is not None:
            arguments["fact_policy"] = fact_policy
        if annotations is not None:
            arguments["annotations"] = annotations
        artifacts = [
            path.parent for path in (fact_policy, annotations) if path is not None
        ]
        if external is not None:
            arguments["external_assets"] = external
        paths = PATH_BOUNDARY.validate(
            arguments,
            resolver=PathResolver(
                RuntimePathRoots(
                    project_root=PROJECT_ROOT,
                    data_root=source_root.parent,
                    output_root=output_authority,
                    checkpoint_root=PROJECT_ROOT,
                    artifact_root=Path(os.path.commonpath(artifacts))
                    if artifacts
                    else PROJECT_ROOT,
                    cache_root=PROJECT_ROOT,
                    external_asset_root=PROJECT_ROOT
                    if external is None
                    else external.parent,
                )
            ),
        )
        source = MatchLayout(paths.declared("match_directory").path)
        destination = MatchLayout(paths.declared("output").path)
        if statistics is not None:
            statistics = paths.declared("statistics_output").path
            waiting = _statistics_preflight(args, source, destination, statistics)
            if waiting is not None:
                print(json.dumps(waiting, sort_keys=True), flush=True)
                return 3
        summary = _run(
            args,
            source=source,
            destination=destination,
            annotations=None
            if annotations is None
            else paths.declared("annotations").path,
            external_assets=None
            if external is None
            else paths.declared("external_assets").path,
            cuda_devices=cuda_devices,
        )
        _require_no_cuda()
        if summary.get("status") == "waiting_for_input":
            print(json.dumps(summary, sort_keys=True), flush=True)
            return 3
        if statistics is not None:
            announce_stage("analytics", _workspace(source, destination))
            result = build_match_analytics(
                destination.root,
                statistics,
                mode=args.statistics_mode or REVIEWED_SEQUENCE,
                choice=_statistics_choice(
                    args,
                    None if fact_policy is None else paths.declared("fact_policy").path,
                ),
                database_lifetime=args.statistics_database,
                review_port=DEFAULT_REVIEW_PORT if args.review_port is None else args.review_port,
                on_review_wait=_review_wait,
            )
            _require_no_cuda()
            summary["analytics"] = result
            print(json.dumps(summary, sort_keys=True), flush=True)
            return 3 if result["status"] == "waiting_for_input" else 0
    except KeyboardInterrupt:
        return 130
    except GPUStageTimeout as error:
        LOG.error("%s", error)
        return 124
    except Exception as error:
        LOG.error("%s: %s", type(error).__name__, error)
        return 1
    finally:
        if visible is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


def _entrypoint() -> int:
    if sys.argv[1:2] == [GPU_WORKER_FLAG]:
        from .gpu_worker import run_worker

        worker_status: int = run_worker(sys.argv[2:])
        return worker_status
    fd = os.environ.get(WORKER_FD)
    if fd is not None:
        os.set_inheritable(int(fd), False)
        return main()
    try:
        limit = stage_timeout_seconds()
    except ValueError as error:
        raise SystemExit(str(error)) from None
    environment = dict(os.environ)
    environment.pop(CALLER_CUDA_DEVICES, None)
    if "CUDA_VISIBLE_DEVICES" in environment:
        environment[CALLER_CUDA_DEVICES] = environment["CUDA_VISIBLE_DEVICES"]
    environment["CUDA_VISIBLE_DEVICES"] = ""
    status: int = supervise(
        [sys.executable, "-m", "src.tennis_scene.match_pipeline", *sys.argv[1:]],
        limit,
        environment=environment,
    )
    return status


if __name__ == "__main__":
    raise SystemExit(_entrypoint())
