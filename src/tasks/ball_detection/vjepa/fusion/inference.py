"""One val pass for both arms and for the control with features of another clip.

The windows, the candidates and the choice of the top point are those of the
scene detector's own val prediction. The control gives the second arm the
V-JEPA features of the next clip of the same camera, at the same time steps. It
shows whether that arm uses what the features say about the shown frames.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Generator, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from src.tasks.ball_detection.data.windows.all_frames import owner_starts
from src.tasks.ball_detection.evaluation.top_point.cases import SOURCE_SIZE, Case
from src.tasks.ball_detection.evaluation.top_point.predictions import (
    TopPoints,
    top_candidates,
)
from src.tasks.ball_detection.model_io.candidates import decode_candidates
from src.tasks.ball_detection.vjepa.features import FeatureFile
from src.tasks.ball_detection.vjepa.fusion.cnn import FrozenCNN
from src.tasks.ball_detection.vjepa.fusion.decoder import (
    ARMS,
    CNN,
    FUSION,
    ArmDecoder,
    arm_logits,
)
from src.tasks.ball_detection.vjepa.grid import PAIR
from src.tasks.ball_detection.vjepa.mixing import read_ahead
from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.tennis_scene.pipeline.components.ball.ball_detection import (
    BallDetectionConfig,
    BallDetectionModule,
)
from src.tennis_scene.pipeline.contracts import SourceVideo
from src.utils.geometry.keypoints import denormalize_grid_keypoints
from src.utils.video import PrefetchIterator

LOGGER = logging.getLogger(__name__)
OTHER_CLIP = "cnn-vjepa-other-clip"
OUTPUTS = (*ARMS, OTHER_CLIP)
Points = tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]


@dataclass(frozen=True)
class Turn:
    """One view and the view that lends its V-JEPA features to the control."""

    case: Case
    file: FeatureFile
    donor: Case


def turns(cases: Sequence[Case], files: Sequence[FeatureFile]) -> list[list[Turn]]:
    """The views of each camera in clip order. The last view borrows from the first one.

    So the features of a view serve twice in a row and are read once.
    """
    by_camera: dict[str, list[tuple[Case, FeatureFile]]] = {}
    for case, file in zip(cases, files, strict=True):
        by_camera.setdefault(case.camera, []).append((case, file))
    result = []
    for camera, views in by_camera.items():
        if len({case.clip for case, _ in views}) != len(views) or len(views) < 2:
            raise ValueError(f"{camera}: the control needs at least two different clips")
        views.sort(key=lambda view: view[0].clip)
        result.append([
            Turn(case, file, views[(index + 1) % len(views)][0]) for index, (case, file) in enumerate(views)
        ])
    return result


def _read_turns(rounds: Sequence[Sequence[Turn]]) -> Generator[tuple[Turn, Tensor, Tensor]]:
    """Every view with its own features and those of its donor, read ahead on one thread."""
    order = [turn for views in rounds for turn in (*views, views[0])]
    with closing(read_ahead(lambda turn: turn.file.read_verified(), order, 1)) as reads:
        for views in rounds:
            features = next(reads)
            for turn in views:
                donor = next(reads)
                yield turn, features, donor
                features = donor


def _points(logits: Tensor, detector: BallDetectionConfig) -> Points:
    """Candidates of single frames in source pixels, as the scene pipeline publishes them."""
    candidates = decode_candidates(
        logits.sigmoid()[None], config=detector.candidates, subpixel_refine=detector.subpixel_refine
    )
    return (
        denormalize_grid_keypoints(candidates.coords[0].numpy(), *SOURCE_SIZE),
        candidates.scores[0].numpy(), candidates.valid[0].numpy(),
    )


def predict_view(
    cnn: FrozenCNN, arms: dict[str, ArmDecoder], detector: BallDetectionConfig, case: Case, video: Path,
    features: Tensor, donor: Tensor,
) -> dict[str, TopPoints]:
    """The top point of every 30 Hz frame for the three outputs.

    ``features`` belong to ``case``. ``donor`` holds another clip; its time
    steps start again when it is shorter. The scene configuration of this
    detector allows only the windows of ``owner_starts``.
    """
    if detector.image_size != cnn.image_size:
        raise ValueError("The scene configuration has another image size than the CNN")
    source = SourceVideo(case.camera, video, case.media_sha256, case.num_frames, case.fps, *SOURCE_SIZE)
    owner = owner_starts(0, case.num_frames, cnn.frames)[case.frame]
    parts: dict[str, list[Points]] = {name: [] for name in OUTPUTS}
    done = 0
    windows = PrefetchIterator(BallDetectionModule(detector).windows(source, cnn.frames), max_prefetch=4)
    with torch.inference_mode(), closing(iter(windows)) as stream:
        for window in stream:
            steps = np.flatnonzero(owner == window.start_index)
            if len(steps) == 0:
                continue
            if steps[0] != done:
                raise ValueError(f"{case.key}: the windows do not own the 30 Hz frames in order")
            done += len(steps)
            times = torch.from_numpy(case.frame[steps] - window.start_index).to(cnn.device)
            levels = tuple(level[times] for level in cnn.encode(torch.stack(window.frames)))
            pair = torch.from_numpy(steps // PAIR)
            second = torch.from_numpy(steps % PAIR).to(cnn.device)
            for name, arm, saved in (
                (CNN, arms[CNN], None),
                (FUSION, arms[FUSION], features[pair]),
                (OTHER_CLIP, arms[FUSION], donor[pair % len(donor)]),
            ):
                logits = arm_logits(arm, levels, saved, None if saved is None else second, cnn.device)
                parts[name].append(_points(logits, detector))
    if done != len(case.frame):
        raise ValueError(f"{case.key}: {done} of {len(case.frame)} frames have a prediction")
    every = np.arange(done)
    result = {}
    for name, chunks in parts.items():
        xy, score, valid = (np.concatenate(values) for values in zip(*chunks, strict=True))
        points = top_candidates(xy, score, valid, every)
        result[name] = TopPoints(case.frame, points.xy, points.score, points.valid)
    return result


def predict_views(
    cnn: FrozenCNN, arms: dict[str, ArmDecoder], detector: BallDetectionConfig, videos: Path,
    cases: Sequence[Case], files: Sequence[FeatureFile],
) -> dict[str, list[tuple[Case, TopPoints]]]:
    """``videos`` holds ``<clip>/media/<camera>.mp4``. Each file is hashed first."""
    result: dict[str, list[tuple[Case, TopPoints]]] = {name: [] for name in OUTPUTS}
    with closing(_read_turns(turns(cases, files))) as views:
        for number, (turn, features, donor) in enumerate(views, 1):
            started, case = time.perf_counter(), turn.case
            video = FileRef(videos / case.clip / "media" / f"{case.camera}.mp4", case.media_sha256).verify()
            for name, points in predict_view(cnn, arms, detector, case, video, features, donor).items():
                result[name].append((case, points))
            LOGGER.info("%d/%d %s/%s (control: %s): %d frames in %.1f s", number, len(cases), *case.key,
                        turn.donor.clip, case.num_frames, time.perf_counter() - started)
    return result
