"""GPU: people and ball of a prepared video, with the models of match_001 in PyTorch."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo

from ..ball.hires_run import checksum, load_model
from ..ball.store import CHECKPOINT
from ..features.inputs import Row
from ..generate_dataset.inputs import SOURCE_SIZE, Arrays
from ..multiview import people
from ..multiview.ball2d import detect_view, load_view
from .source import Video

NAME, CAMERA = "video", "cam0"


def clip_source(video: Video) -> ClipSource:
    path, digest = video.file.path, video.file.sha256
    return ClipSource(
        NAME,
        (
            SourceVideo(
                CAMERA, path, digest, video.count, float(video.fps), *SOURCE_SIZE
            ),
        ),
    )


def ball_identity(video: Video) -> dict[str, str]:
    return dict(video_sha256=video.file.sha256, checkpoint_sha256=CHECKPOINT)


def save_ball(video: Video, checkpoint: Path, output: Path, device: str) -> None:
    model = load_model(checkpoint, device)
    found = detect_view(model, video.file.verify(), video.count)
    data = {k: np.asarray(v) for k, v in ball_identity(video).items()} | found
    np.savez(output, **data, sha256=checksum(data))


def read_ball(video: Video, path: Path) -> Arrays:
    return load_view(path, ball_identity(video), video.count)


def observe(
    video: Video, output: Path, external: Path, checkpoints: Path, ball: Path
) -> Row:
    """``output`` gets observations/video/scene.json with its arrays, and ball.npz."""
    runtime = people.configuration(output, external, checkpoints)
    people.observe([clip_source(video)], runtime, output / "observations")
    save_ball(video, ball, output / "ball.npz", "cuda")
    return dict(
        video_sha256=video.file.sha256,
        scene_sha256=file_sha256(output / "observations" / NAME / "scene.json"),
        ball_sha256=file_sha256(output / "ball.npz"),
        code=people.implementation(),
    )
