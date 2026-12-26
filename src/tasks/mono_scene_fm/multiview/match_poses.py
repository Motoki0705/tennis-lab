"""GPU stages for the clips of a match of the standard pipeline: skeletons and bodies.

``all`` reads every stored detection again, for another pose model than the one of the
pipeline. ``drawn`` reads the boxes of ``match_players boxes``. All the skeletons of one
result have to come from one model, because its scores and its idea of a hip or shoulder
are its own.

``bodies`` recovers the bodies that ``match_players players`` asks for, as for Meiji-3.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.match_pipeline.__main__ import pipeline_config
from src.tennis_scene.pipeline.components.body.body_view_selection import (
    BodyViewSelectionOutput,
)
from src.tennis_scene.pipeline.components.body.types import BodyRecoveryRequest
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonFeaturesInput,
    PersonPoseFeaturesModule,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import InferenceRuntime
from src.utils.io import save_json
from src.utils.paths import PROJECT_ROOT

from ..generate_dataset.dataset import publish
from . import match_clips
from .fill_poses import Estimate, read
from .match_clips import POSES_VERSION, MatchClips
from .people import THREADS, configuration, recover
from .players import read_selection


def pipeline_runtime(
    workspace: Path, external: Path, checkpoints: Path
) -> PipelineRuntimeConfig:
    """RTMPose-X as a match build runs it, with the engines below ``checkpoints``."""
    cfg = pipeline_config(
        workspace, workspace, external_assets=external, person_pose="rtmpose-x"
    )
    cfg.device = "cuda:0"
    cfg.paths.checkpoint_root = str(checkpoints.resolve(strict=True))
    return PipelineRuntimeConfig.from_config(
        cfg, bind_inputs=False, bind_ball_detection=False
    )


RUNTIMES: dict[str, Callable[[Path, Path, Path], PipelineRuntimeConfig]] = {
    "vitpose-h": configuration,  # as for the Meiji-3 teacher, in PyTorch
    "rtmpose-x": pipeline_runtime,
}


def read_all(
    clips: MatchClips, names: Sequence[str], output: Path, estimate: Estimate
) -> None:
    clips.verify(names)
    used: set[tuple[str, str]] = set()
    rows = []
    with publish(output) as pending:
        for name in names:
            clip = clips.read(name)
            poses = [
                estimate(video, found)
                for video, found in zip(
                    clip.pictures.source.videos, clip.pictures.detections, strict=True
                )
            ]
            used |= {(p.model_identity, p.preprocessing_identity) for p in poses}
            path = pending / f"{name}.npz"
            np.savez(path, **{p.camera_id: p.keypoints for p in poses})
            rows.append(
                dict(
                    clip=name,
                    sha256=file_sha256(path),
                    observations_sha256=clip.observations_sha256,
                    detections=[len(p.keypoints) for p in poses],
                )
            )
            print(name, f"detections={rows[-1]['detections']}", flush=True)
        ((model, crop),) = used
        save_json(
            dict(
                version=POSES_VERSION,
                videos_sha256=clips.sha256,
                split=clips.split,
                model_identity=model,
                preprocessing_identity=crop,
                torch=torch.__version__,
                lsf_job=os.environ.get("LSB_JOBID"),
                code_sha256=file_sha256(Path(__file__)),
                clips=rows,
            ),
            pending / "manifest.json",
        )


def in_pictures(
    selection: BodyViewSelectionOutput,
    cameras: Sequence[str],
    off: NDArray[np.float64],
) -> BodyViewSelectionOutput:
    """The 2D of the cameras, in the pixels of the videos that the body model reads."""

    def moved(request: BodyRecoveryRequest, view: int) -> BodyRecoveryRequest:
        by = off[view, request.source_frames].astype(np.float32)
        keypoints, boxes = request.keypoints.copy(), request.boxes_xys.copy()
        keypoints[..., :2] += by[:, None]
        boxes[:, :2] += by
        return replace(request, keypoints=keypoints, boxes_xys=boxes)

    return BodyViewSelectionOutput(
        tuple(
            replace(
                person,
                requests=tuple(
                    moved(r, cameras.index(person.camera_id)) for r in person.requests
                ),
            )
            for person in selection.selections
        )
    )


def requested(
    clips: MatchClips, players: Path, names: Sequence[str]
) -> dict[str, BodyViewSelectionOutput]:
    clips.same(players)
    result = {}
    for name in names:
        selection = read_selection(players, name, clips)
        clip = clips.read(name)
        ids = clip.pictures.source.camera_ids
        result[name] = in_pictures(selection, ids, clip.off)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "drawn", "bodies"))
    match_clips.add_arguments(parser)
    parser.add_argument("--model", choices=tuple(RUNTIMES), help="all and drawn")
    parser.add_argument("--boxes", type=Path, help="drawn: from match_players boxes")
    parser.add_argument("--players", type=Path, help="bodies: from match_players")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--external", type=Path, default=PROJECT_ROOT / "third_party")
    parser.add_argument("--checkpoints", type=Path, default=PROJECT_ROOT / "ckpt")
    args = parser.parse_args()
    needed = dict(all=["model"], drawn=["model", "boxes"], bodies=["players"])
    for name in ("model", "boxes", "players"):
        if (getattr(args, name) is not None) != (name in needed[args.stage]):
            parser.error(f"{args.stage} needs exactly {needed[args.stage]}")
    if args.stage == "all" and args.poses is not None:
        parser.error("all reads the detections of the match, not other skeletons")
    if args.stage == "drawn" and args.clip:
        parser.error("drawn reads the clips of --boxes")
    cv2.setNumThreads(THREADS)
    torch.set_num_threads(THREADS)
    clips = match_clips.from_arguments(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    places = (args.output.parent, args.external, args.checkpoints)
    if args.stage == "bodies":
        selections = requested(clips, args.players, clips.select(args.clip))
        digest = file_sha256(args.players / "manifest.json")
        recover(
            clips,
            selections,
            configuration(*places),
            args.output,
            players_sha256=digest,
        )
        return
    module = PersonPoseFeaturesModule(RUNTIMES[args.model](*places).people)
    with (
        InferenceRuntime({"pose": module.model_specs()}) as inference,
        inference.node("pose") as models,
    ):

        def estimate(video, detections):  # type: ignore[no-untyped-def]
            return module.process_with_models(
                PersonFeaturesInput(video, detections), models
            )

        if args.stage == "all":
            read_all(clips, clips.select(args.clip), args.output, estimate)
        else:
            read(clips, args.boxes, args.output, estimate)


if __name__ == "__main__":
    main()
