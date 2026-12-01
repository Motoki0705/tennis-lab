"""Sequential TAQ-MOTR Mix inference over the pinned upstream model."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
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
    upstream_imports,
)
from sequence_contract import OnlineDetector, RawRows, TrackRows
from torch import Tensor, nn

ASSETS = PinnedAssets(
    "6e0ca861d7bce643139cd15bf6180c7312ea7e60",
    "70a27fef2e08fb1b43f83c895bf4e6abeaf8e7d94b90009ced778a4d87949d0d",
    "configs/sportsmot_train.yaml",
    "2e24c2b6983828772ca22f83ac52ad47fc3e56e06f9c2fcfffe6a7eaa7ab03b0",
)
MODEL_ID = "taq-motr-mix"
_PACKAGES = ("module", "data", "utils", "script", "configs")


class TaqMotrDetector(OnlineDetector):
    def __init__(
        self,
        model: nn.Module,
        config: dict[str, Any],
        runtime: TorchRuntime,
        input_fps: float,
        preprocess: Callable[[np.ndarray], Tensor],
        nested_tensor: Callable[..., Any],
        init_tracks: Callable[..., list[Any]],
    ) -> None:
        super().__init__(MODEL_ID, runtime.backend, input_fps)
        self.model = model
        self.config = config
        self.runtime = runtime
        self.preprocess = preprocess
        self.nested_tensor = nested_tensor
        self.init_tracks = init_tracks
        self.forward_frame: Callable[
            [Any, dict[str, Any], list[Any]], tuple[list[Any], dict[str, Any]]
        ] = self._torch_frame
        self._tracks: list[Any] | None = None
        self._model_hw: tuple[int, int] | None = None

    def _reset_state(self) -> None:
        self.model.life_cycle.init_a_clip(batch={}, device=self.runtime.device)
        self._tracks = None
        self._model_hw = None

    def _torch_frame(
        self, frames: Any, info: dict[str, Any], tracks: list[Any]
    ) -> tuple[list[Any], dict[str, Any]]:
        # The same eval calls as TAQ_MOTR.forward, with the frame already in hand.
        with self.runtime.autocast():
            features, masks = self.model.encoder(
                self.model.backbone(frames), frames.masks
            )
        previous = self.model.query_updater(tracks)
        with self.runtime.autocast():
            decoded = self.model.decoder(
                features, masks, [info], previous, self.model.checkpoint_level
            )
        return previous, decoded

    def _infer(self, frame_bgr: np.ndarray) -> tuple[RawRows, TrackRows]:
        height, width = frame_bgr.shape[:2]
        info = {"org_shape": (width, height)}
        if self._tracks is None:
            self._tracks = self.init_tracks(
                {"infos": [[info]]},
                self.model.hidden_dim,
                self.model.num_classes,
                self.runtime.device,
            )
        image = self.preprocess(frame_bgr)
        self._model_hw = (image.shape[-2], image.shape[-1])
        frames = self.nested_tensor([image]).to(self.runtime.device)

        with torch.no_grad(), torch.autocast(self.runtime.device.type, enabled=False):
            previous, decoded = self.forward_frame(frames, info, self._tracks)

            main = decoded["main_outputs"]
            for field in ("pred_logits", "pred_bboxes"):
                main[field] = main[field].float()
            for field in ("pred_queries", "pred_ref_point"):
                decoded[field] = decoded[field].float()
            _, det_count, _ = decoded["meta"]["query_nums"]
            raw, query_to_raw = decoder_rows(
                main["pred_logits"],
                main["pred_bboxes"],
                main["query_mask"],
                det_count,
                (height, width),
            )

            # Carry each previous query's slot through the official lifecycle.
            # It overwrites matched_idx for detections that recover or birth an
            # ID. Eval does not read this field to choose a track or a box.
            carried_slots = (
                torch.where(~main["query_mask"][0, det_count:])[0] + det_count
            )
            if len(carried_slots) != len(previous[0]):
                raise ValueError(
                    "TAQ-MOTR track queries are not aligned with the carried state"
                )
            previous_matches = previous[0].matched_idx
            previous[0].matched_idx = carried_slots.clone()
            self._tracks = self.model.life_cycle(previous, decoded)
            current = self._tracks[0]
            slots: Tensor = current.matched_idx.clone()
            carried = slots >= det_count
            current.matched_idx[carried] = previous_matches[
                torch.searchsorted(carried_slots, slots[carried])
            ]

        options = self.config["Inference"]
        exported = current.result(
            only_active=options["result_only_active"],
            min_score=options["result_score_thresh"],
            min_area=options["result_min_area"],
        )
        ids = exported[:, 1].astype(np.int64)
        boxes = exported[:, 2:6].copy()
        boxes[:, 2:] += boxes[:, :2]
        query_by_id = dict(
            zip(current.ids.cpu().tolist(), slots.cpu().tolist(), strict=True)
        )
        return raw, linked_tracks(
            boxes, exported[:, 6].copy(), ids, query_by_id, query_to_raw
        )

    def describe(self) -> dict[str, Any]:
        lifecycle = self.config["Life_cycle_management"]
        miss = lifecycle["miss_tolerance"]
        recovery = lifecycle["det_recover_max_time"]
        return {
            **super().describe(),
            **ASSETS.describe(),
            **self.runtime.describe(),
            "input_resolution": {
                "short_side": 768,
                "max_long_side": 1536,
                "round_to_multiple_of": 32,
                "last_model_hw": self._model_hw,
            },
            "preprocessing": "RGB float32 [0,1], torchvision antialiased bilinear resize",
            "thresholds": {
                "birth": lifecycle["new_born_threshold"],
                "tracking": lifecycle["track_thresh"],
                "sudden_death": lifecycle["Sudden_death_threshold"],
                "recovery_cost": lifecycle["det_recover_cost_threshold"],
                **self.config["Inference"],
            },
            "track_lifetime": {
                "miss_tolerance_frames": miss,
                "miss_tolerance_seconds": miss / self.input_fps,
                "recovery_max_frames": recovery,
                "recovery_max_seconds": recovery / self.input_fps,
            },
            "history": {
                "qpn_interact_max_state": self.config["Decoder"][
                    "qpn_interact_max_state"
                ],
                "learnable_memory_tokens": self.config["Decoder"][
                    "hqg_num_learnable_memory"
                ],
                "long_memory_lambda": self.config["Query_updater"][
                    "long_memory_lambda"
                ],
                "detection_recovery": lifecycle["det_recover_enable"],
            },
        }


def load_detector(
    *,
    upstream: Path,
    weights: Path,
    input_fps: float,
    backend: str = "pt16",
    device: str = "cuda",
    qpn_interact_max_state: int | None = None,
    extension_sha256: str = DINO_MSDA_SHA256,
) -> TaqMotrDetector:
    config = ASSETS.verify(upstream, weights)
    if qpn_interact_max_state is not None:
        if (
            type(qpn_interact_max_state) is not int
            or not -1 <= qpn_interact_max_state <= 4
        ):
            raise ValueError(
                "qpn_interact_max_state must be an integer from -1 through 4"
            )
        config["Decoder"]["qpn_interact_max_state"] = qpn_interact_max_state
    runtime = TorchRuntime(torch.device(device), backend, extension_sha256)
    with upstream_imports(upstream, _PACKAGES):
        extension = runtime.extension()
        package = import_module("module")
        model_builder = import_module("module.taq_motr").build_module
        transforms = import_module("data.transforms_V2")
        vision = import_module("torchvision.transforms.v2.functional")
        functions = import_module("module.nn.ops.functions.ms_deform_attn_func")
        bind_sampling(functions, extension)

    resize = transforms.RandomResize(scales=[768])
    resize.set_size_idx(0)

    def preprocess(frame_bgr: np.ndarray) -> Tensor:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = vision.to_dtype(vision.to_image(rgb), torch.float32, scale=True)
        # TorchVision 0.28 renamed the dispatch hooks used by this checkout.
        # Call the pinned resize implementation and preserve its exact rounding.
        resized: Tensor = resize._transform(image, resize._get_params([image]))
        return resized

    model = build_model(model_builder, config)
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    model.eval().to(runtime.device)
    return TaqMotrDetector(
        model,
        config,
        runtime,
        input_fps,
        preprocess,
        package.tensor_list_to_ntensor,
        package.TrackInstances.init_tracks,
    )
