"""Generate a match reconstruction from raw videos and saved human edits."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from functools import partial
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from src.tasks.base.annotation.paths import RUNTIME_ROOT_ENV
from src.tasks.base.annotation.reproducibility import checkout_identity
from src.tasks.base.annotation.worker_decision import load_worker_decision
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.human_annotation.export import ExportSettings
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.multiview_scene.configuration import MultiviewSceneConfig
from src.tennis_scene.pipeline.orchestration.clip_inputs import prepare_video_inputs
from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.video_artifact import store_lock
from src.tennis_scene.visualization.review.store import StoreReader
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
from src.utils.paths import PROJECT_ROOT

from .ball import annotate_ball
from .deadline import (
    DEFAULT_SECONDS,
    STAGE_TIMEOUT,
    WORKER_FD,
    announce_stage,
    supervise,
)
from .events import annotate_events
from .geometry import (
    bind_court,
    build_court,
    build_court_side,
    observe,
    read_court_side,
    seed_courts,
)
from .inputs import export_media, input_snapshot, media_plans, prepare_inputs
from .progress import MatchProgress
from .publication import publish_match, verify_published_match
from .reconstruction import (
    adopt_tracked_scenes,
    build_tracked_scenes,
    build_upstream_scenes,
    candidates_and_tracks,
    link_identities,
    publish_events,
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
            "external_assets",
            PathRole.EXTERNAL_ASSET,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
        ),
    ),
)


def pipeline_config(
    parent: Path,
    workspace: Path,
    players_per_side: int,
    *,
    external_assets: Path | None = None,
) -> DictConfig:
    if not OmegaConf.has_resolver("tennis_output"):
        register_output_resolvers()
    configs = PROJECT_ROOT / "src" / "tennis_scene" / "configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(configs)):
        cfg = compose(
            config_name="pipeline_x3d_dpt",
            overrides=[
                "event_detection.method=rule",
                "ball_reconstruction.enabled=false",
                f"player_association.players_per_side={players_per_side}",
                "people_models.runtime.dino_detector.precision=fp16",
                "people_models.runtime.vitpose.precision=fp16",
            ],
        )
    cfg.paths.data_root = str(parent)
    cfg.paths.artifact_root = str(parent)
    cfg.paths.output_root = str(workspace)
    if external_assets is not None:
        cfg.paths.external_asset_root = str(external_assets.resolve(strict=True))
    cfg.output_directory = "scene"
    return cfg


def _run(
    args: argparse.Namespace,
    *,
    source: MatchLayout,
    destination: MatchLayout,
    external_assets: Path | None,
) -> dict:
    if source.match_id != destination.match_id or (
        destination.root.is_relative_to(source.root)
        or source.root.is_relative_to(destination.root)
    ):
        raise ValueError("Output must be a separate directory with the same match ID")
    workspace = destination.root.with_name(f".{destination.match_id}-build")
    if (
        workspace.is_symlink()
        or workspace.is_relative_to(source.root)
        or source.root.is_relative_to(workspace)
    ):
        raise ValueError("Match build workspace must be separate from the source")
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
    worker = load_worker_decision()
    binary = shutil.which(args.codex_binary)
    if binary is None:
        raise ValueError("Codex binary is unavailable")
    extension = os.environ.get("TENNIS_LAB_DINO_EXTENSION")
    if not extension or not Path(extension).is_file():
        raise ValueError(
            "Select the installed DINO CUDA binary with TENNIS_LAB_DINO_EXTENSION"
        )
    cfg = pipeline_config(
        output.root.parent,
        workspace,
        args.players_per_side,
        external_assets=external_assets,
    )
    runtime = PipelineRuntimeConfig.from_config(cfg, bind_inputs=False)
    orchestrator = TennisSceneOrchestrator(runtime)
    model_settings = orchestrator.publication_identity()
    storage_bytes = args.annotation_storage_mib * 1024**2

    with store_lock(workspace, ".build.lock"):
        announce_stage("input_validation", workspace)
        project, fingerprints = input_snapshot(source, args.clip)
        if (
            not (workspace / "progress.json").is_file()
            and destination.root.exists()
            and any(destination.root.iterdir())
        ):
            raise ValueError(
                "Output already contains files without a match build receipt"
            )
        identity = {
            "match_id": source.match_id,
            "inputs": fingerprints,
            "clips": [clip.clip_key for clip in project.clips],
            "code": list(code),
            "reconstruction": document_digest(
                {
                    "models": model_settings,
                    "dino_extension_sha256": dual_sha256(Path(extension)),
                }
            ),
            "export": {
                "fps": settings.fps,
                "width": settings.width,
                "height": settings.height,
                "crf": settings.crf,
            },
            "annotation": {
                "model": worker.agent_model,
                "effort": worker.agent_effort,
                "codex_sha256": dual_sha256(Path(binary)),
                "storage_bytes": storage_bytes,
            },
        }
        state = MatchProgress(
            workspace / "progress.json", destination.root.parent, identity
        )
        publication = partial(publish_match, output, destination, workspace)
        if state.complete("manifest"):
            state.run("manifest", publication)
            return verify_published_match(destination)
        output.root.mkdir(parents=True, exist_ok=True)
        state.run(
            "match_inputs",
            lambda: prepare_inputs(source, output, project, fingerprints),
        )
        announce_stage("media_plan", workspace)
        for plan in media_plans(output, settings):
            state.run(
                f"media/{plan.clip_name}",
                partial(export_media, plan, settings, workspace),
            )

        announce_stage("clip_inputs", workspace)
        clips = prepare_video_inputs(output.root)
        implementation = orchestrator.code_identity
        court_work = workspace / "court"
        court_work.mkdir(exist_ok=True)
        state.run(
            "court_seeds",
            lambda: seed_courts(output, clips, runtime, court_work, implementation),
        )
        court_pins = state.run(
            "shared_court",
            lambda: build_court(output, clips, runtime, court_work, implementation),
        )
        court, runtime = bind_court(output, runtime, court_pins)
        state.run(
            "observations", lambda: observe(clips, runtime, court, implementation)
        )
        side_pins = state.run(
            "court_side",
            lambda: build_court_side(output, clips, runtime, court, implementation),
        )
        side = read_court_side(output, side_pins)
        for clip in clips:
            name = clip.inputs.record.clip_name
            state.run(
                f"tracking/{name}",
                partial(
                    candidates_and_tracks, output, clip, side, args.players_per_side
                ),
            )
        state.run(
            "upstream_scenes",
            lambda: build_upstream_scenes(
                output, clips, runtime, court, side, implementation
            ),
        )

        runtime_root = str(workspace / "annotation")
        current = os.environ.get(RUNTIME_ROOT_ENV)
        if current is not None and current != runtime_root:
            raise ValueError(
                "The annotation runtime root belongs to a different match build"
            )
        os.environ[RUNTIME_ROOT_ENV] = runtime_root
        try:
            annotation_scope = f"match-{document_digest(identity)[:24]}"
            for clip in clips:
                name = clip.inputs.record.clip_name
                state.run(
                    f"ball_2d/{name}",
                    partial(
                        annotate_ball,
                        output,
                        clip.media.source,
                        worker=worker,
                        binary=binary,
                        code=code,
                        scope_id=annotation_scope,
                        additional_storage_bytes=storage_bytes,
                    ),
                )
        finally:
            if current is None:
                os.environ.pop(RUNTIME_ROOT_ENV, None)

        winner_by_name = {
            clip.clip_key: clip.score.winner if clip.score is not None else None
            for clip in project.clips
        }
        event_work = workspace / "events"
        event_work.mkdir(exist_ok=True)
        for clip in clips:
            name = clip.inputs.record.clip_name
            state.run(
                f"ball_3d/{name}",
                partial(triangulate, output, clip, side, implementation),
            )
            cameras = StoreReader(clip.inputs.scene_dir / "scene.json").descriptor(
                "camera_alignment"
            )
            fits = cameras["payload"]["geometry"]["document"]["camera_fits"]
            court_sides = {
                camera: -1 if fit["camera_center_court_m"][1] < 0 else 1
                for camera, fit in zip(side.decision.camera_ids, fits, strict=True)
            }
            state.run(
                f"ball_events/{name}",
                partial(
                    annotate_events,
                    output,
                    clip,
                    event_work,
                    binary=binary,
                    worker=worker,
                    camera_sides=court_sides,
                    winner_team=winner_by_name[name],
                ),
            )

        tracked = workspace / "tracked"
        body = MultiviewSceneConfig.from_batch_yaml(
            OmegaConf.to_yaml(cfg, resolve=True)
        )
        state.run(
            "tracked_scenes",
            lambda: build_tracked_scenes(
                clips, body, tracked, implementation, args.players_per_side
            ),
        )
        state.run("adopt_scenes", lambda: adopt_tracked_scenes(output, clips, tracked))
        state.run(
            "scene_events",
            lambda: publish_events(output, clips, code=implementation, commit=code[0]),
        )
        state.run(
            "player_identity",
            lambda: link_identities(output, clips, runtime, implementation),
        )
        summary: dict = state.run("manifest", publication)
        return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match_directory", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New match directory with the same match ID",
    )
    parser.add_argument("--players-per-side", type=int, choices=(1, 2), required=True)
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
    parser.add_argument("--codex-binary", default="codex")
    parser.add_argument(
        "--external-assets",
        type=Path,
        help="Root containing the pinned model implementations",
    )
    parser.add_argument("--annotation-storage-mib", type=int, default=3072)
    args = parser.parse_args(argv)
    if args.annotation_storage_mib < 1:
        parser.error("--annotation-storage-mib must be positive")
    if not all(
        os.environ.get(name) for name in ("TENNIS_RUN_ID", "TENNIS_GPU_RESOURCE")
    ):
        parser.error("Register this match build in the shared training queue")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        source_root = args.match_directory.expanduser().resolve(strict=True)
        output_root = args.output.expanduser().resolve()
        external = (
            None
            if args.external_assets is None
            else args.external_assets.expanduser().resolve(strict=True)
        )
        arguments = {"match_directory": source_root, "output": output_root}
        if external is not None:
            arguments["external_assets"] = external
        paths = PATH_BOUNDARY.validate(
            arguments,
            resolver=PathResolver(
                RuntimePathRoots(
                    project_root=PROJECT_ROOT,
                    data_root=source_root.parent,
                    output_root=output_root.parent,
                    checkpoint_root=PROJECT_ROOT,
                    artifact_root=PROJECT_ROOT,
                    cache_root=PROJECT_ROOT,
                    external_asset_root=PROJECT_ROOT
                    if external is None
                    else external.parent,
                )
            ),
        )
        summary = _run(
            args,
            source=MatchLayout(paths.declared("match_directory").path),
            destination=MatchLayout(paths.declared("output").path),
            external_assets=None
            if external is None
            else paths.declared("external_assets").path,
        )
    except Exception as error:
        LOG.error("%s: %s", type(error).__name__, error)
        return 1
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


def _entrypoint() -> int:
    fd = os.environ.get(WORKER_FD)
    if fd is not None:
        os.set_inheritable(int(fd), False)
        return main()
    try:
        limit = int(os.environ.get(STAGE_TIMEOUT, DEFAULT_SECONDS))
    except ValueError:
        limit = 0
    if limit < 1:
        raise SystemExit(f"{STAGE_TIMEOUT} must be a positive integer")
    return supervise(
        [sys.executable, "-m", "src.tennis_scene.match_pipeline", *sys.argv[1:]], limit
    )


if __name__ == "__main__":
    raise SystemExit(_entrypoint())
