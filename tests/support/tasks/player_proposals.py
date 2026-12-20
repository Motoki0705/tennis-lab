from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from numpy.typing import NDArray

from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    write_asset,
    write_document,
)
from src.tasks.base.annotation.contracts import (
    ClipManifest,
    FrameMap,
    FrameRange,
    ModelRef,
    SourceIdentity,
)
from src.tasks.base.annotation.media import encode_video, probe_video
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.predictions import PredictionContext
from src.tasks.player_detection.annotation.contracts import (
    DinoInferenceConfig,
)


@dataclass
class Fixture:
    layout: AnnotationLayout
    context: PredictionContext
    manifest: ClipManifest
    directory: Path


def example(tmp_path: Path) -> Fixture:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    inputs = layout.path("campaigns", "inputs")
    placeholder = write_asset(layout, inputs / "weights.pth", b"fixture")
    configuration = write_document(
        layout,
        inputs / "config.json",
        DinoInferenceConfig(confidence_threshold=0.7, short_side=32, max_long_side=64),
    )
    path = inputs / "video.mp4"
    image: NDArray[np.uint8] = np.zeros((32, 64, 3), np.uint8)
    image[:, :, 0] = 200
    encode_video(
        path,
        width=64,
        height=32,
        time_base=Fraction(1, 1000),
        rate=Fraction(10),
        frames=(
            (av.VideoFrame.from_ndarray(image, format="rgb24"), pts, duration)
            for pts, duration in ((0, 100), (100, 200), (300, 100), (400, 200))
        ),
        crf=15,
        preset="ultrafast",
    )
    media = annotation_reference(layout, path)
    timeline = probe_video(path)
    source = SourceIdentity(
        provider="local",
        channel_id="fixture",
        video_id="fixture",
        media=media,
        origin_url="local:fixture",
    )
    manifest = ClipManifest(
        source=source,
        media=media,
        preparation_digest="e" * 64,
        width=64,
        height=32,
        time_base=str(timeline.time_base),
        nominal_fps=str(timeline.rate),
        source_range=FrameRange(start=0, stop=4),
        target_range=FrameRange(start=1, stop=3),
        frames=tuple(
            FrameMap(
                frame_index=index,
                source_frame_index=index,
                source_pts=pts,
                clip_pts=pts,
                duration_pts=duration,
            )
            for index, (pts, duration) in enumerate(
                zip(timeline.pts, timeline.durations, strict=True)
            )
        ),
    )
    reference = write_document(layout, inputs / "manifest.json", manifest)
    context = PredictionContext(
        task="player",
        manifest=reference,
        clip_id=manifest.clip_id,
        model=ModelRef(
            task="player",
            version="fixture",
            training_weights=placeholder,
            inference_weights=placeholder,
            configuration=placeholder,
        ),
        configuration=configuration,
    )
    return Fixture(
        layout,
        context,
        manifest,
        layout.path("predictions", "player", manifest.clip_id, context.request_id),
    )
