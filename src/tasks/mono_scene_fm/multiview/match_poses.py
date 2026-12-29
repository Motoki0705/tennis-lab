"""GPU stages for the clips of a match of the standard pipeline: skeletons and bodies.

``all`` reads every stored detection again, for another pose model than the one of the
pipeline. ``drawn`` reads the boxes of ``match_players boxes``. All the skeletons of one
result have to come from one model, because its scores and its idea of a hip or shoulder
are its own. ``check`` tells without a GPU whether that model would read the boxes, and
which of its settings differ if not.

``bodies`` recovers the bodies that ``match_players players`` asks for. ``--runtime`` says
how HMR2 and GVHMR run, with the same weights: ``pytorch`` in FP32, as for Meiji-3, or
``match-build`` in the TensorRT engines below ``--checkpoints``, as the match was built.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import numpy as np
import torch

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
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    InferenceRuntime,
    model_identities,
)
from src.tennis_scene.pipeline.runtime.model_assets import file_identity
from src.utils.io import json_value, save_json
from src.utils.paths import PROJECT_ROOT

from ..generate_dataset.dataset import publish
from . import match_clips
from .fill_poses import Estimate, declared, drawn_for, read, require_model
from .match_cameras import Motion
from .match_clips import POSES_VERSION, MatchClips
from .people import THREADS, configuration, recover
from .players import read_selection


def pipeline_runtime(
    workspace: Path, external: Path, checkpoints: Path, engines: Path | None = None
) -> PipelineRuntimeConfig:
    """RTMPose-X, HMR2 and GVHMR as a match build runs them, in the engines below
    ``checkpoints``."""
    if engines is not None:
        raise ValueError("The engines of rtmpose-x are those below the checkpoints")
    cfg = pipeline_config(
        workspace, workspace, external_assets=external, person_pose="rtmpose-x"
    )
    # Its device stays as it is. The setting is a part of the identity of the model.
    cfg.paths.checkpoint_root = str(checkpoints.resolve(strict=True))
    return PipelineRuntimeConfig.from_config(
        cfg, bind_inputs=False, bind_ball_detection=False
    )


RUNTIMES: dict[str, Callable[..., PipelineRuntimeConfig]] = {
    # As for the Meiji-3 teacher in PyTorch. Match_001 has it in TensorRT: --engines.
    "vitpose-h": configuration,
    "rtmpose-x": pipeline_runtime,
}
BODIES = {"pytorch": configuration, "match-build": pipeline_runtime}


def read_all(
    clips: MatchClips, names: Sequence[str], output: Path, estimate: Estimate
) -> None:
    clips.verify(names)
    used: set[tuple[str, str]] = set()
    rows = []
    with publish(output, shared=True) as pending:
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


def flat(value: Any, name: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        return {
            k: v for n, x in value.items() for k, v in flat(x, f"{name}.{n}").items()
        }
    return {name[1:]: value}


def check(clips: MatchClips, boxes: Path, module: PersonPoseFeaturesModule) -> None:
    """Whether ``module`` is the pose model that the boxes need. It reads no picture."""
    drawn, expected, _ = drawn_for(boxes, clips.sha256)
    found = declared(module)
    if found != expected and clips.poses is None:
        store = clips.store(drawn["clips"][0]["clip"])
        node = store.descriptor("person_pose_features/cam0")
        stored = flat(node["identity"]["settings"]["models"])
        here = flat(json_value(model_identities(module.model_specs(), file_identity)))
        for name in sorted(stored.keys() | here.keys()):
            # The digest beside a path tells whether the file is the same.
            if not name.endswith(".path") and stored.get(name) != here.get(name):
                print(f"{name}: stored {stored.get(name)}, here {here.get(name)}")
    require_model(found, expected, str(boxes))
    print(f"{boxes}: the pose model is {found[0]}, its crop {found[1]}")


def in_pictures(
    selection: BodyViewSelectionOutput,
    motion: Motion,
) -> BodyViewSelectionOutput:
    """The 2D of the cameras, in the pixels of the videos that the body model reads."""

    def moved(request: BodyRecoveryRequest, view: int) -> BodyRecoveryRequest:
        at = np.full(len(request.source_frames), view), request.source_frames
        keypoints, boxes = request.keypoints.copy(), request.boxes_xys.copy()
        keypoints[..., :2] = motion.filmed(*at, keypoints[..., :2])
        boxes[:, :2] = motion.filmed(*at, boxes[:, :2])
        return replace(request, keypoints=keypoints, boxes_xys=boxes)

    cameras = [camera.camera_id for camera in motion.cameras]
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
        result[name] = in_pictures(selection, clips.read(name).motion)
    return result


def require_lengths(
    selections: Mapping[str, BodyViewSelectionOutput], limit: int
) -> None:
    """Names every clip with a body of more frames than ``limit``."""
    longest = {
        name: max(len(r.source_frames) for s in selected.selections for r in s.requests)
        for name, selected in selections.items()
    }
    if over := {name: count for name, count in longest.items() if count > limit}:
        raise ValueError(f"The engine of GVHMR reads {limit} frames, not {over}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "check", "drawn", "bodies"))
    match_clips.add_arguments(parser)
    parser.add_argument("--model", choices=tuple(RUNTIMES), help="all but bodies")
    parser.add_argument(
        "--boxes", type=Path, help="check and drawn: from match_players"
    )
    parser.add_argument("--players", type=Path, help="bodies: from match_players")
    parser.add_argument("--runtime", choices=tuple(BODIES), help="bodies")
    parser.add_argument("--output", type=Path, help="all but check")
    parser.add_argument("--external", type=Path, default=PROJECT_ROOT / "third_party")
    parser.add_argument("--checkpoints", type=Path, default=PROJECT_ROOT / "ckpt")
    parser.add_argument(
        "--engines", type=Path, help="vitpose-h: TensorRT bundles, as in people.py"
    )
    args = parser.parse_args()
    needed = dict(
        all=["model", "output"],
        check=["model", "boxes"],
        drawn=["model", "boxes", "output"],
        bodies=["players", "runtime", "output"],
    )
    for name in ("model", "boxes", "players", "runtime", "output"):
        if (getattr(args, name) is not None) != (name in needed[args.stage]):
            parser.error(f"{args.stage} needs exactly {needed[args.stage]}")
    if args.stage == "all" and args.poses is not None:
        parser.error("all reads the detections of the match, not other skeletons")
    if args.engines is not None and args.model != "vitpose-h":
        parser.error("--engines belongs to vitpose-h")
    if args.stage in ("check", "drawn") and args.clip:
        parser.error(f"{args.stage} reads the clips of --boxes")
    cv2.setNumThreads(THREADS)
    torch.set_num_threads(THREADS)
    clips = match_clips.from_arguments(args)
    if args.stage == "check":
        # The models are only described, so their workspace stays empty.
        with TemporaryDirectory() as workspace:
            places = (Path(workspace), args.external, args.checkpoints)
            people = RUNTIMES[args.model](*places, args.engines).people
            check(clips, args.boxes, PersonPoseFeaturesModule(people))
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    places = (args.output.parent, args.external, args.checkpoints)
    if args.stage == "bodies":
        selections = requested(clips, args.players, clips.select(args.clip))
        digest = file_sha256(args.players / "manifest.json")
        runtime = BODIES[args.runtime](*places)
        if args.runtime == "match-build":
            # HMR2 would run for all the clips before GVHMR meets the first long one.
            require_lengths(selections, runtime.sampling_max_frames)
        recover(
            clips,
            selections,
            runtime,
            args.output,
            players_sha256=digest,
        )
        return
    runtime = RUNTIMES[args.model](*places, args.engines)
    module = PersonPoseFeaturesModule(runtime.people)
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
            read(clips, args.boxes, args.output, estimate, declared(module))


if __name__ == "__main__":
    main()
