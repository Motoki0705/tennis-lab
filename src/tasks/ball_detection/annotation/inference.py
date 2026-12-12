"""Stream prepared clips through the same ConvNeXt predictor as tennis_scene."""

from __future__ import annotations

import tempfile
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
    sync_directory,
    verify_reference,
    write_document,
)
from src.tasks.base.annotation.contracts import ArtifactRef, ClipManifest
from src.tasks.base.annotation.media import check_clip, decode_clip, decode_range
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.predictions import PredictionContext

from .contracts import (
    BallPredictions,
    BallProposal,
    ConvNeXtCheckpointSpec,
    InferenceConfig,
    read_settings,
)
from .windows import window_owners

if TYPE_CHECKING:
    from src.tasks.ball_detection.inference import BallDetectionPredictor


def _publish_predictions(
    layout: AnnotationLayout, directory: Path, document: BallPredictions
) -> ArtifactRef:
    """Publish the exact output and its original hash before the common receipt."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="building-", dir=directory.parent) as temp:
        staging = Path(temp)
        staged = write_document(layout, staging / "heatmap.json", document)
        reference = ArtifactRef(
            role="annotation",
            path=(directory / "heatmap.json").relative_to(layout.root).as_posix(),
            digest=staged.digest,
            size_bytes=staged.size_bytes,
        )
        write_document(layout, staging / "heatmap.ref.json", reference)
        # write_document syncs each file and its containing directory. Predictions.run
        # holds the per-clip lock across this rename and receipt registration.
        staging.rename(directory)
        sync_directory(directory.parent)
    return reference


def load_predictor(
    layout: AnnotationLayout,
    context: PredictionContext,
    spec: ConvNeXtCheckpointSpec,
    config: InferenceConfig,
) -> BallDetectionPredictor:
    import torch

    from src.tasks.ball_detection.checkpoints.heatmap import load_ball_checkpoint
    from src.tasks.ball_detection.inference import BallDetectionPredictor

    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("requested CUDA device is unavailable")
    weights = context.model.inference_weights
    loaded = load_ball_checkpoint(
        verify_reference(layout, weights),
        strict=True,
        weights_only=spec.checkpoint_weights_only,
        resolver=layout.resolver,
    )
    predictor = BallDetectionPredictor(
        loaded.model_io,
        device=torch.device(config.device),
        subpixel_refine=config.subpixel_refine,
        image_normalization=loaded.image_normalization,
    )
    if (
        predictor.adapter.spec.model_name != spec.model_type
        or predictor.adapter.spec.in_channels != spec.input_channels
        or predictor.configured_frames != spec.num_frames
        or tuple(loaded.config.data.image_size) != spec.image_size
        or predictor.image_normalization.enabled != spec.normalize_imagenet
    ):
        raise ValueError("ConvNeXt checkpoint differs from the frozen model/input spec")
    return predictor


class BallPredictionAdapter:
    task = "ball"

    def __init__(self) -> None:
        self._predictor: BallDetectionPredictor | None = None
        self._identity: tuple[str, str] | None = None

    def produce(
        self,
        layout: AnnotationLayout,
        context: PredictionContext,
        manifest: ClipManifest,
        directory: Path,
    ) -> ArtifactRef:
        if directory.exists():
            marker = directory / "heatmap.ref.json"
            if not marker.is_file():
                raise ValueError("missing original heatmap digest for recovery")
            reference = read_document(
                layout, annotation_reference(layout, marker), ArtifactRef
            )
            if (
                reference.role != "annotation"
                or layout.artifact_path(reference) != directory / "heatmap.json"
            ):
                raise ValueError(
                    "heatmap reference differs from the prediction request"
                )
            self.validate(layout, context, manifest, reference)
            return reference
        spec, config = read_settings(
            layout, context.model, context.configuration, jpeg=manifest.jpeg is not None
        )
        count = len(manifest.frames)
        owners = window_owners(count, spec.num_frames, config.stride)
        video = verify_reference(layout, manifest.media)
        timeline = check_clip(video, manifest)
        identity = (context.model.sha256, context.configuration.digest)
        if self._identity is not None and self._identity != identity:
            raise ValueError(
                "a shared inference adapter cannot silently switch its model/configuration"
            )
        if self._predictor is None:
            self._predictor = load_predictor(layout, context, spec, config)
            self._identity = identity

        import torch

        from src.utils.geometry.keypoints import denormalize_grid_keypoints
        from src.utils.video import (
            BgrToTensorTransform,
            FramePacket,
            iter_temporal_batches,
            iter_temporal_windows,
        )

        transform = BgrToTensorTransform(
            image_size=spec.image_size, normalize_imagenet=False
        )
        frames = (
            decode_range(video, timeline, 0, count)
            if manifest.jpeg is None
            else decode_clip(video, manifest, 0, count)
        )
        rows: list[BallProposal] = []
        # The frozen FP32 contract covers the logits and sigmoid before thresholding.
        with (
            torch.autocast(device_type=config.device, enabled=False),
            closing(frames) as decoded,
        ):
            packets = (
                FramePacket(
                    index,
                    transform(frame.to_ndarray(format="bgr24")),
                    (manifest.width, manifest.height),
                )
                for index, frame in enumerate(decoded)
            )
            windows = iter_temporal_windows(
                packets,
                sequence_length=spec.num_frames,
                stride=config.stride,
                tail_policy=config.tail_policy,
            )
            for batch in iter_temporal_batches(windows, batch_size=1):
                window = batch.windows[0]
                prediction = self._predictor.predict(batch.tensor)
                coords = denormalize_grid_keypoints(
                    prediction.coords[0].numpy(), manifest.width, manifest.height
                )
                for index, (x, y), peak in zip(
                    window.frame_indices,
                    coords,
                    prediction.confidence[0].tolist(),
                    strict=True,
                ):
                    if owners[index] != window.start_index:
                        continue
                    if index != len(rows):
                        raise ValueError(
                            "inference did not cover real clip frames in order"
                        )
                    mapped = manifest.frames[index]
                    rows.append(
                        BallProposal(
                            frame_index=index,
                            source_frame_index=mapped.source_frame_index,
                            source_pts=mapped.source_pts,
                            clip_pts=mapped.clip_pts,
                            window_start=window.start_index,
                            x=float(x),
                            y=float(y),
                            score=peak,
                            presence=config.presence(peak),
                        )
                    )
        if len(rows) != count:
            raise ValueError("ball inference did not cover every real clip frame")
        document = BallPredictions(context_digest=context.sha256, rows=tuple(rows))
        return _publish_predictions(layout, directory, document)

    def validate(
        self,
        layout: AnnotationLayout,
        context: PredictionContext,
        manifest: ClipManifest,
        result: ArtifactRef,
    ) -> None:
        from .validation import validate_predictions

        validate_predictions(layout, context, manifest, result)
