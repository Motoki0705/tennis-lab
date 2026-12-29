"""GPU stage: the skeletons in the boxes of ``fill_boxes``, for ``players --fills``.

The boxes go through the pose component of the standard reconstruction as if a detector
had found them, so crop, weights and precision are those of the stored skeletons. Every
clip also carries a few stored detections. They have to come out as they were stored.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeAlias

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonFeaturesInput,
    PersonPoseFeaturesModule,
    PersonPoseFeaturesOutput,
    feature_model_identity,
)
from src.tennis_scene.pipeline.contracts import SourceVideo
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.runtime.inference_runtime import InferenceRuntime
from src.utils.io import save_json
from src.utils.paths import PROJECT_ROOT

from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import Arrays
from .fill_boxes import VERSION as BOXES
from .filling import DRAWN_VERSION
from .people import THREADS, ClipVideos, Videos, configuration

# Decided before the first run (LSF 4895), which reproduced 200 detections with a median
# of 0.0 px and a 99th percentile of 0.004 px.
LIMITS = dict(median_px=0.05, p99_px=0.5, score_p99=0.02)
KEPT = ("player", "view", "frame", "boxes", "reference_views", "reference_frames")
Estimate: TypeAlias = Callable[
    [SourceVideo, PersonDetectionOutput], PersonPoseFeaturesOutput
]
Identity: TypeAlias = tuple[str, str]  # of the pose model and of its crop


def declared(module: PersonPoseFeaturesModule) -> Identity:
    """What the skeletons of ``module`` will carry. This needs no GPU."""
    (spec,) = module.model_specs().values()
    return feature_model_identity(spec), document_digest(module.cache_identity())


def drawn_for(boxes: Path, videos_sha256: str) -> tuple[dict[str, Any], Identity, str]:
    """The manifest of the boxes, the pose model they are for, and its digest."""
    manifest = boxes / "manifest.json"
    digest = file_sha256(manifest)
    drawn: dict[str, Any] = FileRef(manifest, digest).read_json()
    if drawn["version"] != BOXES or drawn["videos_sha256"] != videos_sha256:
        raise ValueError(f"{boxes}: expected {BOXES} of the same videos")
    expected = (drawn["model_identity"], drawn["preprocessing_identity"])
    return drawn, expected, digest


def require_model(found: Identity, expected: Identity, where: str) -> None:
    if found != expected:
        names = ("model", "crop")
        told = "; ".join(
            f"{name} {b} of the stored skeletons, here {a}"
            for name, a, b in zip(names, found, expected, strict=True)
            if a != b
        )
        raise ValueError(f"{where}: another pose model: {told}")


def in_frame_order(
    video: SourceVideo, frame: NDArray[np.int64], boxes: NDArray[np.float32]
) -> tuple[PersonDetectionOutput, NDArray[np.int64]]:
    """The boxes as detections of one view, and the place of each row in ``boxes``."""
    order = np.argsort(frame, kind="stable")
    count = np.bincount(frame, minlength=video.num_frames)
    if len(count) != video.num_frames:
        raise ValueError(f"{video.camera_id}: a box after the end of the video")
    detections = PersonDetectionOutput(
        video.camera_id,
        np.r_[0, np.cumsum(count)].astype(np.int64),
        boxes[order],
        np.ones(len(order), np.float32),
        np.arange(len(order), dtype=np.int64),
    )
    return detections, order


def read_clip(
    data: Arrays, videos: tuple[SourceVideo, ...], estimate: Estimate
) -> tuple[NDArray[np.float32], NDArray[np.float32], set[tuple[str, str]]]:
    """Keypoints of the drawn boxes and of the known ones, and what produced them."""
    view = np.concatenate([data["view"], data["known_view"]])
    frame = np.concatenate([data["frame"], data["known_frame"]])
    boxes = np.concatenate([data["boxes"], data["known_boxes"]])
    result: NDArray[np.float32] = np.zeros((len(view), 17, 3), np.float32)
    used = set()
    for v, video in enumerate(videos):
        rows = np.flatnonzero(view == v)
        if not len(rows):
            continue
        detections, order = in_frame_order(video, frame[rows], boxes[rows])
        pose = estimate(video, detections)
        result[rows[order]] = pose.keypoints
        used.add((pose.model_identity, pose.preprocessing_identity))
    count = len(data["view"])
    return result[:count], result[count:], used


def reproduced(
    found: NDArray[np.float32], stored: NDArray[np.float32]
) -> dict[str, float]:
    """The differences from the stored skeletons. Stops above :data:`LIMITS`."""
    distance = np.linalg.norm(found[..., :2] - stored[..., :2], axis=-1)
    score = np.abs(found[..., 2] - stored[..., 2])
    check = dict(
        median_px=float(np.median(distance)),
        p99_px=float(np.percentile(distance, 99)),
        score_p99=float(np.percentile(score, 99)),
    )
    if any(check[k] > limit for k, limit in LIMITS.items()):
        raise ValueError(f"The stored skeletons are not reproduced: {check}")
    return check


def read(
    videos: ClipVideos,
    boxes: Path,
    output: Path,
    estimate: Estimate,
    model: Identity,
) -> None:
    """``model`` is the :func:`declared` one, so that a wrong one reads nothing."""
    drawn, expected, boxes_sha256 = drawn_for(boxes, videos.sha256)
    require_model(model, expected, str(boxes))
    names = [r["clip"] for r in drawn["clips"]]
    videos.verify(names)
    clips, again, stored = [], [], []
    with publish(output, shared=True) as pending:
        for row in drawn["clips"]:
            name = row["clip"]
            path = FileRef(boxes / f"{name}.npz", row["sha256"]).verify()
            with np.load(path, allow_pickle=False) as file:
                data = dict(file)
            keypoints, checked, used = read_clip(
                data, videos.source(name).videos, estimate
            )
            for found in used:
                require_model(found, expected, name)
            again.append(checked)
            stored.append(data["known_keypoints"])
            path = pending / f"{name}.npz"
            arrays: dict[str, Any] = {k: data[k] for k in KEPT}
            np.savez(path, allow_pickle=False, keypoints=keypoints, **arrays)
            clips.append(
                dict(clip=name, sha256=file_sha256(path), drawn=len(keypoints))
            )
            print(name, f"drawn={len(keypoints)}", flush=True)
        check = reproduced(np.concatenate(again), np.concatenate(stored))
        keep = ("version", "box_rule", "left_right_rule", "code_sha256")
        save_json(
            dict(
                version=DRAWN_VERSION,
                model_identity=expected[0],
                made=dict(
                    boxes=dict(sha256=boxes_sha256) | {k: drawn[k] for k in keep},
                    pose=dict(
                        preprocessing_identity=expected[1],
                        reproduced=check | dict(rows=sum(map(len, stored))),
                        limits=LIMITS,
                        torch=torch.__version__,
                        lsf_job=os.environ.get("LSB_JOBID"),
                        code_sha256=file_sha256(Path(__file__)),
                    ),
                ),
                clips=clips,
            ),
            pending / "manifest.json",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("videos", "boxes", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--videos-sha256", required=True)
    parser.add_argument("--external", type=Path, default=PROJECT_ROOT / "third_party")
    parser.add_argument("--checkpoints", type=Path, default=PROJECT_ROOT / "ckpt")
    args = parser.parse_args()
    cv2.setNumThreads(THREADS)
    torch.set_num_threads(THREADS)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runtime = configuration(args.output.parent, args.external, args.checkpoints)
    module = PersonPoseFeaturesModule(runtime.people)
    nodes = {"pose": module.model_specs()}
    with InferenceRuntime(nodes) as inference, inference.node("pose") as models:
        read(
            Videos(args.videos, args.videos_sha256),
            args.boxes,
            args.output,
            lambda video, detections: module.process_with_models(
                PersonFeaturesInput(video, detections), models
            ),
            declared(module),
        )


if __name__ == "__main__":
    main()
