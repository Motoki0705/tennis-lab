"""Pinned RF-DETR-L COCO person detector with native-pixel xyxy output."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import closing
from functools import partial
from importlib import import_module, metadata
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray

from src.submodules.configuration import InferencePrecision, require_absolute_path
from src.submodules.models._base.inference_model import BaseInferenceModel
from src.submodules.models.dino.person_detector import (
    PersonDetectionRequest,
    PersonDetectionResult,
)
from src.submodules.people_model_assets import PEOPLE_MODEL_CHECKPOINTS
from src.utils.inference_recording import span
from src.utils.models.readback import OutputReadbacks, Readback, decode_ahead
from src.utils.models.tensorrt_artifacts import PLAN_FILE, EngineBundle, TensorSpec
from src.utils.models.tensorrt_runtime import TensorRTRunner

MODEL_ID = "rfdetr-l"
PACKAGE_VERSION = "1.12.1"
SOURCE_COMMIT = "f29e2a8bbb7cdcb8920bf74a335062f88a35046d"
RESOLUTION = 704
NUM_QUERIES = 300
NUM_CLASSES = 91
PERSON_ID = 1
ONNX_OPSET = 17
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def require_rf_detr_version() -> None:
    try:
        actual = metadata.version("rfdetr")
    except metadata.PackageNotFoundError as error:
        raise ImportError(f"RF-DETR-L requires rfdetr=={PACKAGE_VERSION}. Install the rfdetr project extra.") from error
    if actual != PACKAGE_VERSION:
        raise ImportError(f"RF-DETR-L requires rfdetr=={PACKAGE_VERSION}, found {actual}.")


def load_rf_detr(checkpoint: Path, device: torch.device) -> Any:
    PEOPLE_MODEL_CHECKPOINTS[MODEL_ID].verify(checkpoint)
    require_rf_detr_version()
    try:
        upstream = import_module("rfdetr").RFDETRLarge(pretrain_weights=str(checkpoint), device=str(device))
        names = import_module("rfdetr.utilities.class_names").prediction_labels(upstream)
    except ImportError as error:
        raise ImportError(f"Could not load RF-DETR-L. Install the rfdetr project extra: {error}") from error
    if (names.class_id_to_name[PERSON_ID] != "person"
        or upstream.model.model.class_embed.out_features != NUM_CLASSES
        or upstream.model.resolution != RESOLUTION
        or upstream.model.postprocess.num_select != NUM_QUERIES):
        raise ValueError("RF-DETR-L checkpoint does not have the pinned sparse COCO head")
    return upstream


def export_settings(batch_size: int) -> dict[str, Any]:
    return {"rfdetr_version": PACKAGE_VERSION, "rfdetr_commit": SOURCE_COMMIT,
            "opset": ONNX_OPSET, "static_batch_size": batch_size, "fp16_cast_io": "float32"}


def bindings(batch_size: int) -> tuple[dict[str, TensorSpec], dict[str, TensorSpec]]:
    return (
        {"input": TensorSpec(dtype="float32", shape=(batch_size, 3, RESOLUTION, RESOLUTION))},
        {
            "dets": TensorSpec(dtype="float32", shape=(batch_size, NUM_QUERIES, 4)),
            "labels": TensorSpec(dtype="float32", shape=(batch_size, NUM_QUERIES, NUM_CLASSES)),
        },
    )


class SquareResize:
    """Normalize RGB and resize it to the model square, alike on every device.

    The values are those of torchvision's multithreaded bilinear CPU resize:
    along x and then y, with one fused multiply-add each. PyTorch rounds
    differently on CUDA and on a single CPU thread, which changes the model input.
    """

    def __init__(self, height: int, width: int, device: torch.device) -> None:
        self._rows = _bilinear_axis(height, device)
        self._columns = _bilinear_axis(width, device)
        self._unit = torch.arange(256, dtype=torch.float32).div(255).to(device)
        self._mean = torch.tensor(IMAGENET_MEAN, device=device)
        self._std = torch.tensor(IMAGENET_STD, device=device)

    def __call__(self, frame_bgr: torch.Tensor) -> torch.Tensor:
        """Map uint8 BGR ``(H,W,3)`` to FP32 RGB ``(3,704,704)``."""
        top, bottom, top_weight, bottom_weight = self._rows
        resized = _fused_multiply_add(
            self._interpolate_columns(frame_bgr[top]), top_weight[:, None, None],
            self._interpolate_columns(frame_bgr[bottom]) * bottom_weight[:, None, None],
        )
        return ((resized.flip(-1) - self._mean) / self._std).permute(2, 0, 1).contiguous()

    def _interpolate_columns(self, rows: torch.Tensor) -> torch.Tensor:
        left, right, left_weight, right_weight = self._columns
        return _fused_multiply_add(
            self._unit[rows[:, left].int()], left_weight[:, None],
            self._unit[rows[:, right].int()] * right_weight[:, None],
        )


def _bilinear_axis(size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Return both source neighbours of each output position and their FP32 weights."""
    scale = np.float64(np.float32(size) / np.float32(RESOLUTION))
    source = (scale * (np.arange(RESOLUTION) + 0.5) - 0.5).astype(np.float32)
    lower = np.floor(source).astype(np.int64)
    upper_weight = source - lower.astype(np.float32)
    axis = (np.maximum(lower, 0), np.minimum(lower + 1, size - 1), np.float32(1) - upper_weight, upper_weight)
    return tuple(torch.from_numpy(values).to(device) for values in axis)


def _fused_multiply_add(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    # A CPU rounds once, to FP32. FP64 holds the product exactly and nearly every sum:
    # none of 12 million values of noise pictures came out differently.
    return (a.double() * b.double() + c.double()).float()


def rank_queries(boxes: torch.Tensor, logits: torch.Tensor, sizes_hw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the upstream stable global query/class selection and project xyxy.

    Returns ``(x1, y1, x2, y2, score, class)`` rows and whether each image was finite.
    """
    count = len(sizes_hw)
    if boxes.shape != (count, NUM_QUERIES, 4) or logits.shape != (count, NUM_QUERIES, NUM_CLASSES):
        raise ValueError(f"Unexpected RF-DETR-L output shapes: {boxes.shape}, {logits.shape}")
    boxes, logits = boxes.float(), logits.float()
    finite = torch.isfinite(boxes).flatten(1).all(1) & torch.isfinite(logits).flatten(1).all(1)
    probabilities = logits.sigmoid().flatten(1)
    ranked = torch.argsort(probabilities, dim=1, descending=True, stable=True)[:, :NUM_QUERIES]
    scores = probabilities.gather(1, ranked)
    query = ranked // NUM_CLASSES
    cx, cy, w, h = boxes.unbind(-1)
    corners = torch.stack((cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h), dim=-1)
    corners = corners.gather(1, query.unsqueeze(-1).expand(-1, -1, 4))
    height, width = sizes_hw.unbind(1)
    scale = torch.stack((width, height, width, height), dim=1)[:, None, :]
    corners = (corners * scale).clamp_min(0).clamp(max=scale)
    return torch.cat((corners, scores[..., None], (ranked % NUM_CLASSES)[..., None]), dim=-1), finite


def select_persons(ranked: torch.Tensor, finite: torch.Tensor, *, confidence: float) -> list[PersonDetectionResult]:
    """Keep each image's confident person boxes with positive area."""
    if not finite.all():
        raise ValueError("Nonfinite RF-DETR-L output")
    results = []
    for rows in ranked.numpy():
        corners_xyxy, score, label = rows[:, :4], rows[:, 4], rows[:, 5]
        keep = (label == PERSON_ID) & (score >= confidence) & (corners_xyxy[:, 2:] > corners_xyxy[:, :2]).all(axis=1)
        results.append(PersonDetectionResult(corners_xyxy[keep], score[keep]))
    return results


class RFDetrPersonDetector(BaseInferenceModel[PersonDetectionRequest, PersonDetectionResult]):
    """RF-DETR-L with PT32, CUDA FP16 autocast, or explicit fixed-batch TRT16."""

    def __init__(self, checkpoint: str | Path, *, device: str | torch.device, confidence: float = 0.30,
                 precision: InferencePrecision = "fp32", engines: tuple[EngineBundle, ...] = ()) -> None:
        super().__init__(device)
        self.checkpoint = require_absolute_path(checkpoint, name="RF-DETR-L checkpoint")
        if not 0.0 < confidence < 1.0:
            raise ValueError("RF-DETR-L confidence must be in (0, 1)")
        if precision not in {"fp32", "fp16"} or (engines and precision != "fp16"):
            raise ValueError("RF-DETR-L supports PT32, PT16 and TRT16")
        if precision == "fp16" and self.device.type != "cuda":
            raise ValueError("RF-DETR-L FP16 requires CUDA")
        self.confidence = confidence
        self.precision = precision
        self.engines = engines
        self._runners: dict[int, TensorRTRunner] = {}
        self._network: torch.nn.Module | None = None
        self._resizes: dict[tuple[int, int], SquareResize] = {}
        self._readbacks: OutputReadbacks | None = None

    def recording_assets(self) -> dict[str, Path]:
        return {"checkpoint": self.checkpoint, **{
            f"engine_{i}": bundle.root / PLAN_FILE for i, bundle in enumerate(self.engines)
        }}

    def _load_impl(self) -> None:
        if not self.engines:
            self._network = load_rf_detr(self.checkpoint, self.device).model.model.float().eval().to(self.device)
            return
        checkpoint = PEOPLE_MODEL_CHECKPOINTS[MODEL_ID]
        checkpoint.verify(self.checkpoint)
        for bundle in self.engines:
            batch = bundle.export.inputs["input"].shape[0]
            if batch < 1 or batch in self._runners:
                raise ValueError(f"RF-DETR-L requires distinct fixed batches, found {batch}")
            inputs, outputs = bindings(batch)
            bound = bundle.for_model(model=MODEL_ID, settings=export_settings(batch),
                                     sources={"checkpoint": checkpoint.sha256}, inputs=inputs, outputs=outputs)
            self._runners[batch] = TensorRTRunner(bound, self.device)

    def _unload_impl(self) -> None:
        self._network = None
        self._runners.clear()
        self._resizes.clear()
        self._readbacks = None

    def predict_batch(self, requests: Sequence[PersonDetectionRequest], *,
                      batch_size: int = 1) -> list[PersonDetectionResult]:
        if type(batch_size) is not int:
            raise TypeError("batch_size must be an integer")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        return [result for results in decode_ahead(
            self.submit_batch(requests[offset:offset + batch_size]) for offset in range(0, len(requests), batch_size)
        ) for result in results]

    def _predict_impl(self, request: PersonDetectionRequest) -> PersonDetectionResult:
        with closing(self.submit_batch((request,))) as pending:
            return pending.decode()[0]

    def submit_batch(self, requests: Sequence[PersonDetectionRequest]) -> Readback[list[PersonDetectionResult]]:
        """Enqueue one forward and return a readback to decode in input order."""
        self.load()
        if self._readbacks is None:
            self._readbacks = OutputReadbacks(self.device, model="RF-DETR-L")
        with torch.no_grad():
            images = torch.stack([self._prepare(request.frame_bgr) for request in requests])
            with span("inference", model="RF-DETR-L", batch_shape=list(images.shape)):
                boxes, logits = self._forward(images)
            with span("postprocess", model="RF-DETR-L", operation="rank_queries"):
                sizes = torch.tensor([request.frame_bgr.shape[:2] for request in requests], dtype=torch.float32)
                ranked = rank_queries(boxes, logits, sizes.to(self.device))
            return self._readbacks.submit(ranked, partial(select_persons, confidence=self.confidence))

    def _prepare(self, frame_bgr: NDArray[np.uint8]) -> torch.Tensor:
        if frame_bgr.dtype != np.uint8 or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or not frame_bgr.size:
            raise ValueError("RF-DETR-L requires nonempty BGR uint8 frames")
        height, width = frame_bgr.shape[:2]
        if (height, width) not in self._resizes:
            self._resizes[height, width] = SquareResize(height, width, self.device)
        with span("transfer", model="RF-DETR-L", operation="input_to_device"):
            frame = torch.from_numpy(frame_bgr).to(self.device)
        with span("preprocess", model="RF-DETR-L", operation="resize_and_normalize"):
            return self._resizes[height, width](frame)

    def _forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.engines:
            if (runner := self._runners.get(len(images))) is None:
                raise ValueError(f"No RF-DETR-L TensorRT engine for batch {len(images)}")
            outputs = runner({"input": images})
            return outputs["dets"], outputs["labels"]
        if self._network is None:
            raise RuntimeError("RF-DETR-L model did not load before prediction")
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.precision == "fp16"):
            tensors = cast(dict[str, torch.Tensor], self._network(images))
        return tensors["pred_boxes"], tensors["pred_logits"]
