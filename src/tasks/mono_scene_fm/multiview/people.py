"""GPU stages for the two players: observations of every view, then body recovery.

Both run the components of the standard reconstruction unchanged. The detector and
the pose model are those of match_001, so that the 2D skeletons keep the
distribution that the scene models were trained on.

match_001 used TensorRT engines of the local GPU. Without --engines the same weights
run in PyTorch. ``observe --match`` repeats one clip of match_001, and ``compare``
measures the difference from its saved detections and keypoints.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.match_pipeline.__main__ import pipeline_config
from src.tennis_scene.pipeline.components.body.body_view_selection import (
    BodyViewSelectionOutput,
)
from src.tennis_scene.pipeline.components.body.gvhmr import (
    GVHMRInput,
    GVHMRModule,
    GVHMROutput,
)
from src.tennis_scene.pipeline.components.body.hmr2_features import (
    HMR2FeaturesInput,
    HMR2FeaturesModule,
)
from src.tennis_scene.pipeline.components.court.court_kp import CourtKPModule
from src.tennis_scene.pipeline.components.people.person_features import (
    feature_model_identity,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import source_digests
from src.tennis_scene.pipeline.recipes.standard import standard_definition
from src.tennis_scene.pipeline.runtime.batching import BatchConfig
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ComponentNode,
    ExecutionPlan,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import InferenceRuntime
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import json_value, save_json
from src.utils.paths import PROJECT_ROOT

from ..allmatch.inputs import AllMatchInputs
from ..features.inputs import MATCH, Row, VideoInputs
from ..generate_dataset.dataset import publish
from .inputs import EXAMPLES, TRIAL
from .rectify import VERSION as VIDEOS
from .source import CAMERAS, FPS, SIZE

STAGES = ("person_detection", "person_pose_features", "person_appearance_features")
REFERENCE = "clip_063"  # match_001 val, 341 frames in four views
# Directory below --engines: the input shapes and batches of match_001.
ENGINES = dict(
    dino_detector="dino-750x1333-b1-2",
    vitpose="vitpose-256x192-b1-8",
    clip_reid="clip-256x128-b1-16",
)
DETECTORS = dict(dino_detector=1, vitpose=8, clip_reid=16)
# How a model runs. ``compare`` measures what these change.
RUNTIME = {"path", "extension", "backend", "batch_size", "precision", "dtype"}
# The CLIP implementation has named its normalization since match_001 was built.
RENAMED = {"normalization"}
THREADS = 4  # OpenCV and PyTorch on the CPU, whatever cores the job was allotted


class ClipVideos(Protocol):
    """Clips whose videos can be read, of a dataset version or of a match."""

    sha256: str

    def source(self, name: str) -> ClipSource: ...

    def cameras(self, name: str) -> tuple[PinholeCamera, ...]: ...

    def verify(self, names: Iterable[str]) -> None: ...


class Videos:
    """Clips of the complete lens-free version, with one shared camera per view."""

    def __init__(self, directory: Path, digest: str):
        self.directory = directory.resolve(strict=True)
        self.sha256 = digest
        doc = FileRef(self.directory / "manifest.json", digest).read_json()
        if doc["version"] != VIDEOS or len(doc["videos"]) != EXAMPLES:
            raise ValueError("Expected the complete lens-free videos")
        self.views: Row = doc["cameras"]
        self.rows: dict[str, list[Row]] = {}
        for row in doc["videos"]:
            self.rows.setdefault(row["clip"].replace("/", "-"), []).append(row)
        if any([r["camera"] for r in v] != list(CAMERAS) for v in self.rows.values()):
            raise ValueError("Expected three views per clip")

    def names(self, *, trial: bool) -> list[str]:
        return [n for n in self.rows if not trial or n in TRIAL]

    def cameras(self, name: str) -> tuple[PinholeCamera, ...]:
        views = self.views[name.split("-")[0]]
        return tuple(
            PinholeCamera(c, *(np.array(views[c][k]) for k in "KRt")) for c in CAMERAS
        )

    def source(self, name: str) -> ClipSource:
        return ClipSource(
            name,
            tuple(
                SourceVideo(
                    r["camera"],
                    self.directory / r["media"],
                    r["sha256"],
                    r["num_frames"],
                    FPS,
                    *SIZE,
                )
                for r in self.rows[name]
            ),
        )

    def verify(self, names: Iterable[str]) -> None:
        for name in names:
            for row in self.rows[name]:
                FileRef(self.directory / row["media"], row["sha256"]).verify()


def configuration(
    workspace: Path, external: Path, checkpoints: Path, engines: Path | None = None
) -> PipelineRuntimeConfig:
    """PyTorch for every model, or the TensorRT bundles below ``engines``.

    ``external`` holds the initialized DINO and dinov3 submodules.
    """
    cfg = pipeline_config(workspace, workspace, external_assets=external)
    cfg.device = "cuda:0"
    cfg.paths.checkpoint_root = str(checkpoints.resolve(strict=True))
    people = cfg.people_models
    people.detector, people.pose = "dino", "vitpose-h"
    for model, batch in DETECTORS.items():
        runtime = people.runtime[model]
        runtime.batch_size, runtime.engines = batch, []
        runtime.backend, runtime.precision = "pytorch", "fp16"
        if engines is not None:
            runtime.backend, runtime.engines = "tensorrt", [ENGINES[model]]
    if engines is not None:
        people.runtime.engine_path_root = "artifact"
        cfg.paths.artifact_root = str(engines.resolve(strict=True))
    else:
        # These have no FP16 path in PyTorch.
        for model in ("clip_reid", "hmr2", "gvhmr"):
            runtime = people.runtime[model]
            runtime.backend, runtime.engines = "pytorch", []
            runtime.precision = "fp32"
    return PipelineRuntimeConfig.from_config(
        cfg, bind_inputs=False, bind_ball_detection=False
    )


def implementation() -> str:
    """Resumed clips must come from the same code. This task's own code is no part."""
    names = ("tennis_scene", "submodules", "utils", "tasks/person_tracking")
    return str(
        document_digest({n: source_digests(PROJECT_ROOT / "src" / n) for n in names})
    )


class NoCourt:
    """The shared calibration replaces court detection. Its weights are not needed."""

    io = CourtKPModule.io

    def cache_identity(self) -> dict[str, str]:
        return {"court": "shared calibration"}


def observation_nodes(
    runtime: PipelineRuntimeConfig, source: ClipSource, code: str
) -> list[ComponentNode]:
    """The person nodes only."""
    nodes = standard_definition(
        runtime,
        source,
        code_identity=code,
        observations_only=True,
        overrides={f"court_detection/{c}": NoCourt() for c in source.camera_ids},
    )
    kept = [node for node in nodes if node.name.split("/")[0] in STAGES]
    if len(kept) != len(STAGES) * len(source.camera_ids):
        raise ValueError("Unexpected person nodes in the standard recipe")
    return kept


def match_clip(data: Path, clip: str = REFERENCE) -> ClipSource:
    """The original videos of one match_001 clip."""
    source = VideoInputs(data)
    rows = [r for r in source.rows if r["clip"] == clip]
    if not rows:
        raise ValueError(f"No match_001 clip {clip}")
    return ClipSource(
        f"match_001-{clip}",
        tuple(
            SourceVideo(
                r["camera"],
                source.data / MATCH / r["media"],
                source.hashes[r["media"]],
                r["num_frames"],
                FPS,
                *SIZE,
            )
            for r in rows
        ),
    )


def allmatch_clips(source: AllMatchInputs, clip: str | None = None) -> list[ClipSource]:
    """The clips of the rows, or only ``clip``, with every camera of each."""
    views: dict[str, list[SourceVideo]] = {}
    for row in source.rows:
        file = source.video(row)
        views.setdefault(row["clip"], []).append(
            SourceVideo(
                row["camera"], file.path, file.sha256, row["num_frames"], FPS, *SIZE
            )
        )
    if clip is not None:
        views = {clip: views[clip]}
    return [ClipSource(name, tuple(videos)) for name, videos in views.items()]


def observe(
    sources: Sequence[ClipSource], runtime: PipelineRuntimeConfig, output: Path
) -> None:
    """One store per clip. A repeated run reuses every completed component."""
    code, runs = implementation(), []
    for source in sources:
        for video in source.videos:
            FileRef(video.path, video.sha256).verify()
        nodes = observation_nodes(runtime, source, code)
        targets = tuple(
            node.name for node in nodes if not node.name.startswith(STAGES[0])
        )
        name = source.clip_id
        store = ClipStore(output / name, json_value(source), memory_entries=0)
        runs.append(ClipExecution(name, nodes, store, targets=targets))
    PlanExecutor(ExecutionPlan(runs), batching=BatchConfig()).run()


def essential(value: Any) -> Any:
    """Weights, architecture and preprocessing of a saved model identity."""
    if isinstance(value, Mapping):
        return {
            k: essential(v)
            for k, v in value.items()
            if k not in RUNTIME | RENAMED and not k.startswith("engine")
        }
    return [essential(v) for v in value] if isinstance(value, list) else value


def save_bodies(path: Path, output: GVHMROutput) -> None:
    arrays: dict[str, Any] = {}
    for body in output.bodies:
        for i, segment in enumerate(body.segments):
            key = f"{body.person_id}/{i}/"
            arrays[key + "frames"] = segment.source_frames
            arrays[key + "observed"] = np.array(segment.observed_samples, np.int64)
            for name in ("body_pose", "global_orient", "betas", "transl"):
                arrays[key + name] = getattr(segment.parameters, name)
    np.savez(path, **arrays)


def recover(
    videos: ClipVideos,
    selections: Mapping[str, BodyViewSelectionOutput],
    runtime: PipelineRuntimeConfig,
    output: Path,
    *,
    players_sha256: str,
) -> None:
    """HMR2 for all clips, then GVHMR, so that one model is resident at a time."""
    videos.verify(selections)
    with publish(output, shared=True) as pending:
        hmr2 = HMR2FeaturesModule(runtime.people)
        gvhmr = GVHMRModule(runtime.people)
        specs = {**hmr2.model_specs(), **gvhmr.model_specs()}
        nodes: dict[Any, Any] = {}
        for name in selections:
            nodes[name, "hmr2"] = hmr2.model_specs()
            nodes[name, "gvhmr"] = gvhmr.model_specs()
        files = []
        with InferenceRuntime(nodes) as inference:
            features = {}
            for name, selection in selections.items():
                with inference.node((name, "hmr2")) as models:
                    features[name] = hmr2.process_with_models(
                        HMR2FeaturesInput(videos.source(name), selection), models
                    )
            for name, selection in selections.items():
                with inference.node((name, "gvhmr")) as models:
                    result = gvhmr.process_with_models(
                        GVHMRInput(videos.source(name), selection, features.pop(name)),
                        models,
                    )
                path = pending / f"{name}.npz"
                save_bodies(path, result)
                files.append(dict(clip=name, sha256=file_sha256(path)))
        save_json(
            dict(
                videos_sha256=videos.sha256,
                players_sha256=players_sha256,
                models={k: feature_model_identity(v) for k, v in specs.items()},
                code_sha256=implementation(),
                clips=files,
            ),
            pending / "manifest.json",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("observe", "recover"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--videos-sha256")
    parser.add_argument("--trial", action="store_true", help="One clip per recording")
    parser.add_argument("--match", type=Path, help="observe: data root of match_001")
    parser.add_argument("--clips", type=Path, help="observe: from recorded_clips")
    parser.add_argument("--media", type=Path, help="with --clips: match of the videos")
    parser.add_argument("--undecided-split", metavar="MATCH", help="with --clips")
    parser.add_argument("--allmatch", type=Path, help="observe: inputs/ and videos/")
    parser.add_argument("--part", help="with --allmatch: match_003 or match_003-1of4")
    parser.add_argument("--clip", help="with --part: only this clip")
    parser.add_argument("--players", type=Path, help="recover: the selected views")
    parser.add_argument("--external", type=Path, default=PROJECT_ROOT / "third_party")
    parser.add_argument("--checkpoints", type=Path, default=PROJECT_ROOT / "ckpt")
    parser.add_argument("--engines", type=Path, help="TensorRT bundles of this GPU")
    args = parser.parse_args()
    chosen = (args.match, args.videos, args.clips, args.allmatch)
    if sum(x is not None for x in chosen) != 1:
        parser.error("Use one of --videos, --match, --clips and --allmatch")
    if (args.allmatch is None) != (args.part is None):
        parser.error("--part belongs to --allmatch")
    if args.clip is not None and args.part is None:
        parser.error("--clip belongs to --part")
    if (args.clips is None) != (args.media is None):
        parser.error("--media belongs to --clips")
    cv2.setNumThreads(THREADS)
    torch.set_num_threads(THREADS)
    print(f"cores {len(os.sched_getaffinity(0))}, threads {THREADS}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runtime = configuration(
        args.output.parent, args.external, args.checkpoints, args.engines
    )
    if args.videos is None:
        if args.stage != "observe":
            parser.error("--match, --clips and --allmatch are for observe")
        if args.allmatch is not None:
            views = AllMatchInputs(
                args.allmatch / "inputs", args.allmatch / "videos", part=args.part
            )
            observe(allmatch_clips(views, args.clip), runtime, args.output)
            return
        if args.match is not None:
            observe([match_clip(args.match)], runtime, args.output)
            return
        from .recorded_clips import RecordedClips

        clips = RecordedClips(args.clips, args.media, args.undecided_split)
        observe([clips.source(name) for name in clips.names], runtime, args.output)
        return
    if args.videos_sha256 is None:
        parser.error("--videos requires --videos-sha256")
    videos = Videos(args.videos, args.videos_sha256)
    names = videos.names(trial=args.trial)
    if args.stage == "observe":
        observe([videos.source(name) for name in names], runtime, args.output)
        return
    if args.players is None:
        parser.error("recover requires --players")
    from .players import read_selection

    selections = {name: read_selection(args.players, name, videos) for name in names}
    digest = file_sha256(args.players / "manifest.json")
    recover(videos, selections, runtime, args.output, players_sha256=digest)


if __name__ == "__main__":
    main()
