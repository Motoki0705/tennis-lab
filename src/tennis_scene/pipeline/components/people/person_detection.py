"""Full-frame person detection before tracking and pose estimation."""

from __future__ import annotations

import os
from collections.abc import Generator, Sequence
from contextlib import closing
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.submodules.models import (
    DinoPersonDetector,
    PersonDetectionRequest,
    PersonDetectionResult,
    RFDetrPersonDetector,
    dino_batch_item_requirements,
    dino_source_assets,
)
from src.submodules.models.dino.person_detector import prepare_dino_frame
from src.submodules.models.rfdetr.person_detector import RESOLUTION as RFDETR_RESOLUTION
from src.tasks.person_tracking.duplicate_boxes import DuplicateMerge, merge_person_boxes
from src.tennis_scene.pipeline.contracts import ComponentIO, SourceVideo
from src.tennis_scene.pipeline.runtime.batching import (
    BatchAdapter,
    BatchAddress,
    BatchSource,
    BatchUnit,
    DeferredBatch,
    SourceMemory,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    InferenceComponent,
    ModelBorrower,
    ModelSpec,
)
from src.tennis_scene.pipeline.runtime.model_assets import PeopleModelConfig
from src.tennis_scene.pipeline.runtime.model_resources import (
    dino_tensorrt,
    rfdetr_model,
)
from src.tennis_scene.pipeline.runtime.tensorrt_assets import (
    read_engine_export,
    tensorrt_identity,
)
from src.utils.inference_recording import span
from src.utils.io import json_value
from src.utils.video import OpenCVVideoFrameReader

# Decoding a frame varies in time; a few ready frames keep the device busy.
_PREFETCHED_FRAMES = 3


@dataclass(frozen=True)
class PersonDetectionInput:
    video: SourceVideo


@dataclass(frozen=True)
class PersonDetectionOutput:
    camera_id: str
    frame_offsets: NDArray[np.int64]
    boxes_xyxy: NDArray[np.float32]
    confidence: NDArray[np.float32]
    source_rows: NDArray[np.int64] | None = None
    duplicate_merges: tuple[DuplicateMerge, ...] = ()

    def __post_init__(self) -> None:
        if self.frame_offsets.ndim != 1 or len(self.frame_offsets) < 2 or self.frame_offsets.dtype != np.int64:
            raise ValueError("Detections require one offset per source frame plus the end")
        if self.frame_offsets[0] != 0 or (np.diff(self.frame_offsets) < 0).any() or self.frame_offsets[-1] != len(self.confidence):
            raise ValueError("Invalid detection offsets")
        if self.boxes_xyxy.shape != (len(self.confidence), 4) or self.boxes_xyxy.dtype != np.float32 or self.confidence.dtype != np.float32:
            raise ValueError("Invalid detection arrays")
        if not np.isfinite(self.boxes_xyxy).all() or not np.isfinite(self.confidence).all() or (self.confidence < 0).any() or (self.confidence > 1).any():
            raise ValueError("Detection values must be finite")
        if self.source_rows is not None and (self.source_rows.shape != self.confidence.shape
                or self.source_rows.dtype != np.int64 or (self.source_rows < 0).any()
                or (np.diff(self.source_rows) <= 0).any()):
            raise ValueError('Detection source rows must be unique and increasing')
        if self.duplicate_merges and self.source_rows is None:
            raise ValueError('Merged detections require original source rows')


class PersonDetectionModule(InferenceComponent[PersonDetectionInput, PersonDetectionOutput]):
    batch_model = "dino"
    batch_alias = "detector"
    io = ComponentIO("person_detection", PersonDetectionInput, PersonDetectionOutput,
        {}, "person_detections", version=2)

    def __init__(self, config: PeopleModelConfig, *, enabled: bool = True, merge_duplicates: bool = False) -> None:
        self.config, self.enabled = config, enabled
        self.merge_duplicates = merge_duplicates

    def cache_identity(self) -> dict[str, bool]:
        return {'enabled': self.enabled, 'merge_duplicates': self.merge_duplicates}

    def model_specs(self) -> dict[str, ModelSpec[Any]]:
        config = self.config
        if not self.enabled:
            return {}
        if config.detector == "rfdetr-l":
            return {"detector": rfdetr_model(config)}
        runtime = config.runtime.dino_detector
        extension = None if runtime.engines else os.environ.get("TENNIS_LAB_DINO_EXTENSION")
        native = {} if extension is None else {"extension": Path(extension)}
        if extension is not None and not Path(extension).is_absolute():
            raise ValueError("TENNIS_LAB_DINO_EXTENSION must be an absolute binary path")
        def initialize(model: DinoPersonDetector) -> None:
            if not runtime.engines and os.environ.get("TENNIS_LAB_DINO_EXTENSION") != extension:
                raise ValueError("DINO extension selection changed since its model declaration")
            model.load()

        assets = {"checkpoint": config.dino_checkpoint, **dino_source_assets(config.dino_repository), **native}
        options = json_value(runtime)
        del options["engines"]
        if runtime.batch_size == 1:
            del options["batch_size"]
        settings = {"runtime": options, "extension": extension}
        kwargs = {}
        if runtime.engines:
            bundles = []
            shapes: set[tuple[int, int]] = set()
            for root in runtime.engines:
                export = read_engine_export(root)
                _, _, height, width = export.inputs["pixels"].shape
                if (height, width) in shapes:
                    raise ValueError(f"Duplicate DINO TensorRT input shape: {height}x{width}")
                shapes.add((height, width))
                bundles.append(dino_tensorrt(config, height, width).bind(
                    root, device=config.runtime.device, batch_size=runtime.batch_size))
            engine_assets, identity = tensorrt_identity(tuple(bundles), batch_size=runtime.batch_size)
            assets.update(engine_assets)
            settings.update(identity)
            kwargs["engines"] = tuple(bundles)
        return {"detector": ModelSpec(
            "dino", assets,
            "dino_4scale_swin_l", config.runtime.device,
            {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}[runtime.precision],
            settings,
            lambda: DinoPersonDetector(config.dino_checkpoint, config.dino_repository,
                device=config.runtime.device, confidence=runtime.confidence,
                short_side=runtime.short_side, max_long_side=runtime.max_long_side,
                precision=runtime.precision, **kwargs),
            initialize=initialize, release=lambda model: model.unload())}

    def process_with_models(self, inputs: PersonDetectionInput, models: ModelBorrower) -> PersonDetectionOutput:
        if not self.enabled:
            return PersonDetectionOutput(inputs.video.camera_id, np.zeros(inputs.video.num_frames + 1, np.int64),
                np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.empty(0, np.int64))
        output = _DetectionRows(inputs.video, self.merge_duplicates, self.config.detector)
        reader = OpenCVVideoFrameReader(inputs.video.path, max_frames=inputs.video.num_frames)
        batch_size = self.config.detector_runtime.batch_size
        if self.config.detector == "dino":
            dino: DinoPersonDetector = models.borrow(self.batch_alias)

            def requests() -> Generator[PersonDetectionRequest, None, None]:
                for frame, packet in enumerate(reader):
                    if packet.index != frame:
                        raise ValueError("Person detector frame order changed")
                    yield PersonDetectionRequest(packet.frame)

            with closing(requests()) as frames, closing(dino.predict_frames(frames, batch_size=batch_size)) as results:
                for frame, result in enumerate(results):
                    output.write(frame, result)
            return output.finish()

        detector: RFDetrPersonDetector = models.borrow(self.batch_alias)
        packets = iter(reader)
        if batch_size == 1:
            for packet in packets:
                output.write(packet.index, detector.predict(PersonDetectionRequest(packet.frame)))
        else:
            while batch := list(islice(packets, batch_size)):
                results = detector.predict_batch(
                    [PersonDetectionRequest(packet.frame) for packet in batch], batch_size=batch_size)
                for packet, result in zip(batch, results, strict=True):
                    output.write(packet.index, result)
        return output.finish()

    def batch_adapter(self) -> BatchAdapter | None:
        return self if self.enabled else None

    def open_batch(self, clip_id: str, inputs: PersonDetectionInput, models: ModelBorrower,
                   memory: SourceMemory) -> BatchSource:
        video = inputs.video
        original_pixels = video.height * video.width
        dino = self.config.detector == "dino"
        config = self.config.runtime.dino_detector
        if dino:
            shape, item_bytes = dino_batch_item_requirements(
                video.height, video.width, short_side=config.short_side, max_long_side=config.max_long_side)
            prefetch, prepared_bytes = 1, item_bytes
        else:
            # The device holds the frame, its square input and the FP64 terms of the resize.
            shape, prepared_bytes = (3, RFDETR_RESOLUTION, RFDETR_RESOLUTION), original_pixels * 3
            item_bytes = prepared_bytes * 2 + 3 * RFDETR_RESOLUTION ** 2 * 32
            prefetch = _PREFETCHED_FRAMES
        # A reader can retain one decoded frame and a replacement.
        memory.reserve(original_pixels * 6 + (video.num_frames + 1) * 416)
        memory.reserve(prefetch * prepared_bytes)
        output = _DetectionRows(video, self.merge_duplicates, self.config.detector)

        def units() -> Generator[BatchUnit, None, None]:
            for packet in OpenCVVideoFrameReader(video.path, max_frames=video.num_frames):
                if packet.frame.shape != (video.height, video.width, 3) or packet.frame.dtype != np.uint8:
                    raise ValueError("Detector video frame size or dtype changed")
                request = PersonDetectionRequest(packet.frame)
                payload = (prepare_dino_frame(request, short_side=config.short_side, max_long_side=config.max_long_side)
                           if dino else request)
                yield BatchUnit(BatchAddress(clip_id, video.camera_id, packet.index), shape, payload, item_bytes)

        def write(unit: BatchUnit, result: PersonDetectionResult) -> None:
            # Both scatter storage and the concatenated output coexist briefly.
            memory.reserve(len(result.scores) * (2 * (5 * 4 + 8) + (192 if self.merge_duplicates else 0)))
            output.write(unit.address.source_frame, result)

        def infer_dino(units: Sequence[BatchUnit]) -> Sequence[PersonDetectionResult]:
            detector: DinoPersonDetector = models.borrow(self.batch_alias)
            detections: list[PersonDetectionResult] = detector.predict_prepared_batch([unit.payload for unit in units])
            return detections

        def infer_rfdetr(units: Sequence[BatchUnit]) -> DeferredBatch:
            detector: RFDetrPersonDetector = models.borrow(self.batch_alias)
            pending = detector.submit_batch([unit.payload for unit in units])
            return DeferredBatch(pending.decode, pending.wait, pending.close)

        return BatchSource(units(), infer_dino if dino else infer_rfdetr, write, output.finish, prefetch=prefetch)


class _DetectionRows:
    def __init__(self, video: SourceVideo, merge_duplicates: bool, detector: str = "dino") -> None:
        self.video, self.merge_duplicates, self.detector = video, merge_duplicates, detector
        self.offsets = [0]
        self.boxes: list[NDArray[np.float32]] = []
        self.scores: list[NDArray[np.float32]] = []
        self.source_rows: list[NDArray[np.int64]] = []
        self.merges: list[DuplicateMerge] = []
        self.source_offset = 0

    def write(self, frame: int, detections: PersonDetectionResult) -> None:
        if frame + 1 != len(self.offsets):
            raise ValueError("Person detector frame order changed")
        rows: NDArray[np.int64] = np.arange(self.source_offset, self.source_offset + len(detections.scores), dtype=np.int64)
        self.source_offset += len(rows)
        with span("postprocess", operation="merge_person_boxes", model=self.detector.upper()):
            keep, dropped = merge_person_boxes(frame, rows, detections.boxes_xyxy,
                                                detections.scores, enabled=self.merge_duplicates)
        self.source_rows.append(rows[keep])
        self.merges.extend(dropped)
        self.boxes.append(detections.boxes_xyxy[keep])
        self.scores.append(detections.scores[keep])
        self.offsets.append(self.offsets[-1] + len(keep))

    def finish(self) -> PersonDetectionOutput:
        if len(self.offsets) != self.video.num_frames + 1:
            raise ValueError("Detector did not decode the complete source timeline")
        return PersonDetectionOutput(self.video.camera_id, np.asarray(self.offsets, np.int64), np.concatenate(self.boxes),
                                     np.concatenate(self.scores), np.concatenate(self.source_rows), tuple(self.merges))
