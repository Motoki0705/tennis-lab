"""Sequential MeMOTR inference over the pinned SportsMOT checkpoint."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from math import isfinite
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from msda import (
    DINO_MSDA_SHA256,
    PinnedAssets,
    TorchRuntime,
    bind_sampling,
    build_model,
    decoder_rows,
    linked_tracks,
    pixel_xyxy,
    upstream_imports,
)
from sequence_contract import OnlineDetector, RawRows, TrackRows
from torch import Tensor, nn

ASSETS = PinnedAssets(
    "eb7a177b9cbcb89742ec69b2545ab3af2ea31a80",
    "d99e8ee56d8b34401eda7187a2abb5e54122a1d73136d7efa2a6d57d22f49df8",
    "outputs/memotr_sportsmot/train/config.yaml",
    "2fa6e21b40b4f96867d10f07a624a94af08ecc4ef0f72a676d5f9b885b8f347d",
)
MODEL_ID = "memotr"
_PACKAGES = ("models", "structures", "data", "utils", "submit_engine", "log")


class MeMotrDetector(OnlineDetector):
    def __init__(
        self,
        model: nn.Module,
        config: dict[str, Any],
        runtime: TorchRuntime,
        input_fps: float,
        preprocess: Callable[[np.ndarray], Tensor],
        nested_tensor: Callable[..., Any],
        make_tracks: Callable[..., Any],
        make_tracker: Callable[..., Any],
        filter_by_score: Callable[..., Any],
        filter_by_area: Callable[..., Any],
    ) -> None:
        super().__init__(MODEL_ID, runtime.backend, input_fps)
        self.model = model
        self.config = config
        self.runtime = runtime
        self.preprocess = preprocess
        self.nested_tensor = nested_tensor
        self.make_tracks = make_tracks
        self.make_tracker = make_tracker
        self.filter_by_score = filter_by_score
        self.filter_by_area = filter_by_area
        self.forward_frame: Callable[[Any, list[Any]], dict[str, Any]] = (
            self._torch_frame
        )
        self.update_memory: Callable[[list[Any], list[Any]], list[Any]] = (
            self._torch_memory
        )
        self._tracks: list[Any] = []
        self._tracker: Any = None
        self._model_hw: tuple[int, int] | None = None

    def _reset_state(self) -> None:
        self._tracks = [
            self.make_tracks(
                hidden_dim=self.model.hidden_dim,
                num_classes=self.model.num_classes,
                use_dab=self.model.use_dab,
            ).to(self.runtime.device)
        ]
        self._tracker = self.make_tracker(
            det_score_thresh=self.config["DET_SCORE_THRESH"],
            track_score_thresh=self.config["TRACK_SCORE_THRESH"],
            miss_tolerance=self.config["MISS_TOLERANCE"],
            use_motion=self.config["USE_MOTION"],
            use_dab=self.model.use_dab,
        )
        self._model_hw = None

    def _torch_frame(self, frame: Any, tracks: list[Any]) -> dict[str, Any]:
        with self.runtime.autocast():
            decoded: dict[str, Any] = self.model(frame=frame, tracks=tracks)
        return decoded

    def _torch_memory(self, previous: list[Any], born: list[Any]) -> list[Any]:
        tracks: list[Any] = self.model.postprocess_single_frame(previous, born, None)
        return tracks

    def _infer(self, frame_bgr: np.ndarray) -> tuple[RawRows, TrackRows]:
        height, width = frame_bgr.shape[:2]
        image = self.preprocess(frame_bgr)
        self._model_hw = (image.shape[-2], image.shape[-1])
        frame = self.nested_tensor([image]).to(self.runtime.device)
        with torch.no_grad(), torch.autocast(self.runtime.device.type, enabled=False):
            decoded = self.forward_frame(frame, self._tracks)
            for key in (
                "pred_logits",
                "pred_bboxes",
                "last_ref_pts",
                "outputs",
                "det_query_embed",
            ):
                decoded[key] = decoded[key].float()
            decoded["aux_outputs"][-1]["queries"] = decoded["aux_outputs"][-1][
                "queries"
            ].float()
            det_count = len(decoded["det_query_embed"])
            logits = decoded["pred_logits"]
            raw, query_to_raw = decoder_rows(
                logits,
                decoded["pred_bboxes"],
                decoded["query_mask"],
                det_count,
                (height, width),
            )

            # The native tracker writes dead IDs in place. Retain the decoder's
            # original order and pair native births with their selected slots.
            old_ids = self._tracks[0].ids.clone()
            if len(old_ids) != logits.shape[1] - det_count:
                raise ValueError(
                    "MeMOTR track queries are not aligned with the carried state"
                )
            previous, born = self._tracker.update(
                model_outputs=decoded, tracks=self._tracks
            )
            born_slots = torch.where(
                decoded["scores"][0, :det_count, 0] >= self._tracker.det_score_thresh
            )[0]
            all_ids = torch.cat((old_ids, born[0].ids))
            all_slots = torch.cat(
                (
                    torch.arange(det_count, logits.shape[1], device=old_ids.device),
                    born_slots,
                )
            )
            query_by_id = dict(
                zip(all_ids.cpu().tolist(), all_slots.cpu().tolist(), strict=True)
            )
            self._tracks = self.update_memory(previous, born)

        result = self._tracks[0].to(torch.device("cpu"))
        if len(result) == 0:
            indices: Tensor = result.ids
            return raw, linked_tracks(
                result.boxes.numpy(),
                np.empty(0, dtype=np.float32),
                indices.numpy(),
                query_by_id,
                query_to_raw,
            )

        result.area = result.boxes[:, 2] * width * result.boxes[:, 3] * height
        result = self.filter_by_score(result, thresh=self.config["RESULT_SCORE_THRESH"])
        result = self.filter_by_area(result)
        return raw, linked_tracks(
            pixel_xyxy(result.boxes, (height, width)).numpy(),
            result.scores[:, 0].numpy().copy(),
            result.ids.numpy().copy(),
            query_by_id,
            query_to_raw,
        )

    def describe(self) -> dict[str, Any]:
        miss = self.config["MISS_TOLERANCE"]
        return {
            **super().describe(),
            **ASSETS.describe(),
            **self.runtime.describe(),
            "input_resolution": {
                "short_side": 800,
                "max_long_side": 1536,
                "last_model_hw": self._model_hw,
            },
            "preprocessing": "RGB OpenCV bilinear resize, float32 ImageNet mean and std",
            "thresholds": {
                "birth": self.config["DET_SCORE_THRESH"],
                "tracking": self.config["TRACK_SCORE_THRESH"],
                "memory_update": self.config["UPDATE_THRESH"],
                "result_score_strict_gt": self.config["RESULT_SCORE_THRESH"],
                "result_area_strict_gt_px2": 100,
            },
            "track_lifetime": {
                "miss_tolerance_frames": miss,
                "miss_tolerance_seconds": miss / self.input_fps,
            },
            "history": {
                "long_memory_lambda": self.config["LONG_MEMORY_LAMBDA"],
                "use_motion": self.config["USE_MOTION"],
            },
        }


def load_detector(
    *,
    upstream: Path,
    weights: Path,
    input_fps: float,
    backend: str = "pt16",
    device: str = "cuda",
    long_memory_lambda: float | None = None,
    extension_sha256: str = DINO_MSDA_SHA256,
) -> MeMotrDetector:
    config = ASSETS.verify(upstream, weights)
    if long_memory_lambda is not None:
        if not isfinite(long_memory_lambda) or not 0 <= long_memory_lambda <= 1:
            raise ValueError("long_memory_lambda must be in [0, 1]")
        config["LONG_MEMORY_LAMBDA"] = float(long_memory_lambda)
    runtime = TorchRuntime(torch.device(device), backend, extension_sha256)
    with upstream_imports(upstream, _PACKAGES):
        extension = runtime.extension()
        model_builder = import_module("models.memotr").build
        backbone: Any = import_module("models.backbone")
        inputs = import_module("data.seq_dataset")
        nested_tensor = import_module(
            "utils.nested_tensor"
        ).tensor_list_to_nested_tensor
        tracker = import_module("models.runtime_tracker").RuntimeTracker
        track_instances = import_module("structures.track_instances").TrackInstances
        submitter = import_module("submit_engine").Submitter
        functions = import_module("models.ops.functions.ms_deform_attn_func")
        bind_sampling(functions, extension)

    # SeqDataset's constructor enumerates a directory of extracted images.
    # Use its image processor directly for the already-decoded series frames.
    sequence = inputs.SeqDataset.__new__(inputs.SeqDataset)
    sequence.image_height, sequence.image_width = 800, 1536
    sequence.mean = [0.485, 0.456, 0.406]
    sequence.std = [0.229, 0.224, 0.225]

    def preprocess(frame_bgr: np.ndarray) -> Tensor:
        image, _ = sequence.process_image(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        resized: Tensor = image
        return resized

    # The full SportsMOT checkpoint supplies the backbone. Avoid the upstream
    # constructor's ImageNet download and retain the rest of the construction.
    resnet50 = backbone.resnet50

    def offline_resnet50(**kwargs: Any) -> nn.Module:
        kwargs["weights"] = None
        resnet: nn.Module = resnet50(**kwargs)
        return resnet

    backbone.resnet50 = offline_resnet50
    try:
        model = build_model(model_builder, config)
    finally:
        backbone.resnet50 = resnet50
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval().to(runtime.device)
    return MeMotrDetector(
        model,
        config,
        runtime,
        input_fps,
        preprocess,
        nested_tensor,
        track_instances,
        tracker,
        submitter.filter_by_score,
        submitter.filter_by_area,
    )
