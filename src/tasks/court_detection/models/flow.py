"""Straight-path flow matching over ordered XY coordinates and line coverage."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.tasks.court_detection.configuration import CourtModelConfig
from src.tasks.court_detection.data.contracts import CourtTargetBundleSpec
from src.tasks.court_detection.model_io.adapters import CourtDINOv3ExecutionBoundary
from src.tasks.court_detection.model_io.contracts import (
    CourtModelCall,
    CourtTrainingCall,
)
from src.tasks.court_detection.models.dinov3_dpt import (
    CourtHierarchicalModel,
    CourtModelOutput,
    CourtPose10DHead,
    CourtRawPoseOutput,
)
from src.tasks.court_detection.models.feedback import (
    paint_lines,
    paint_points,
    pixel_grid,
    project_camera,
    projected_lines,
)

Features = tuple[Tensor, Tensor, Tensor, Tensor]


@dataclass(frozen=True)
class FlowState:
    xy: Tensor  # [B,14,2], content-relative XY in [-1,1] at the endpoint
    line: Tensor  # [B,1,H,W], 2 * coverage - 1 at the endpoint

    def towards(self, end: FlowState, fraction: float) -> FlowState:
        return FlowState(
            torch.lerp(self.xy, end.xy, fraction),
            torch.lerp(self.line, end.line, fraction),
        )


@dataclass(frozen=True)
class Memory:
    image: Tensor
    features: Features
    patch_mask: Tensor | None
    content_hw: Tensor
    grid: Tensor
    valid: Tensor
    span_xy: Tensor


@dataclass(frozen=True)
class Estimate:
    output: CourtModelOutput
    clean: FlowState


def _noise(memory: Memory, seed: int | None) -> FlowState:
    # A fixed inference draw per image makes results independent of batch order.
    b, _, h, w = memory.image.shape
    device = memory.image.device
    generator = (
        None if seed is None else torch.Generator(device=device).manual_seed(seed)
    )
    count = b if generator is None else 1
    xy = torch.randn(count, 14, 2, device=device, generator=generator)
    line = torch.randn(count, 1, h, w, device=device, generator=generator)
    return FlowState(xy.expand(b, -1, -1), line.expand(b, -1, -1, -1))


def _target(call: CourtTrainingCall, memory: Memory) -> tuple[FlowState, Tensor]:
    kp = cast(Mapping[str, Tensor], call.targets["kp"])
    if kp["points_xy"].shape[1:] != (14, 1, 2):
        raise ValueError("Court flow requires one ordered KP14 set per image.")
    visible = kp["point_visible"].squeeze(-1)
    # Targets use the individual image before batch padding. Convert through pixels.
    size = cast(Tensor, call.batch["image_size"])
    pixels = kp["points_xy"][:, :, 0].float() * (size.flip(-1)[:, None] - 1)
    xy = 2 * pixels / memory.span_xy - 1
    line = cast(Tensor, call.targets["line"]).float()
    return FlowState(torch.where(visible[..., None], xy, 0.0), 2 * line - 1), visible


def _objective(
    estimate: Estimate, target: FlowState, memory: Memory, visible: Tensor, time: float
) -> dict[str, Tensor]:
    # v_hat=(clean_hat-x_t)/(1-t), v*=target-noise. Subtract before dividing.
    point_error = (estimate.clean.xy - target.xy) / (1 - time)
    line_error = (estimate.clean.line - target.line) / (1 - time)
    losses = {
        "flow_xy": (point_error.square().mean(-1) * visible).sum()
        / visible.sum().clamp_min(1),
        "flow_line": (line_error.square() * memory.valid).sum() / memory.valid.sum(),
    }
    if estimate.output.pose is not None:
        # Direct pose labels exist only for synthetic samples. Visible image
        # annotations constrain calibration for both sources.
        projected = project_camera(estimate.output.pose.values, memory.content_hw)
        xy = 2 * projected.points_xy / memory.span_xy - 1
        residual = F.smooth_l1_loss(xy, target.xy, beta=0.05, reduction="none").mean(-1)
        depth = projected.depth_m
        error = torch.where(depth > 0.1, residual, 1 + F.relu(0.1 - depth))
        losses["reprojection"] = (error * visible).sum() / visible.sum().clamp_min(1)
    return losses


class CourtFlowModel(CourtHierarchicalModel):
    """Share one frozen DINO and a single denoiser across all time steps."""

    requires_content_size = True

    def __init__(
        self, config: CourtModelConfig, target_bundle: CourtTargetBundleSpec
    ) -> None:
        flow = config.flow
        if flow is None or target_bundle.head_channels != {"kp": 14, "line": 1}:
            raise ValueError("Court flow needs KP14 and binary LINE.")
        super().__init__(config, target_bundle)
        if self.encoder.train_mode != "frozen" or self.encoder.lora_enabled:
            raise ValueError("Court flow requires a frozen DINOv3 encoder.")
        # DPT keeps this unused skip solely for state-dict compatibility.
        self.decoder.fusion_blocks[-1].skip_block.requires_grad_(False)
        self.flow = flow
        self.overlay_encoder = CourtDINOv3ExecutionBoundary(frozen_backbone=True)
        self.overlay_encoder.bind_model(self)
        dim = config.transformer_encoder.dim
        patch = self.encoder.patch_size
        self.point_id = nn.Parameter(torch.randn(1, 14, dim) * 0.02)
        self.point_embedding = nn.Sequential(
            nn.Linear(2, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.line_embedding = nn.Conv2d(1, dim, patch, stride=patch)
        views = {"kp": 1, "line": 1, "dual": 2, "none": 0, "calibration": 1}[
            flow.feedback
        ]
        self.fusion = nn.ModuleList()
        if views:
            self.fusion.extend(
                nn.Conv2d(views * c, dim, 1, bias=False)
                for c in self.encoder.feature_channels
            )
            self.cross = nn.MultiheadAttention(
                dim, config.transformer_encoder.num_heads, batch_first=True, bias=False
            )
        if flow.feedback == "calibration":
            self.camera_norm = nn.LayerNorm(dim)
            self.pose_head = CourtPose10DHead(input_dim=dim, hidden_dim=dim, depth=2)

    def _memory(
        self,
        x: Tensor,
        f1: Tensor | None,
        f2: Tensor | None,
        f3: Tensor | None,
        f4: Tensor | None,
        patch_mask: Tensor | None = None,
        content_hw: Tensor | None = None,
    ) -> Memory:
        if content_hw is None:
            content_hw = x.new_tensor(x.shape[-2:], dtype=torch.long).expand(len(x), -1)
        grid = pixel_grid(x)
        size = content_hw.flip(-1)[:, None]
        valid = (grid < size[:, :, None]).all(-1)[:, None]
        return Memory(
            x,
            # The adapter always supplies the four validated DINO levels.
            cast(Features, (f1, f2, f3, f4)),
            patch_mask,
            content_hw,
            grid,
            valid,
            (size - 1).clamp_min(1).float(),
        )

    def _overlays(self, memory: Memory, previous: Estimate) -> list[Tensor]:
        mode = self.flow.feedback
        image = memory.image
        result = []
        if mode in ("kp", "dual"):
            pixels = (previous.clean.xy + 1) * memory.span_xy / 2
            scores = previous.output.dense_logits["kp"].float().sigmoid()
            confidence = (scores * memory.valid).flatten(2).amax(-1)
            result.append(
                paint_points(image, memory.grid, memory.valid, pixels, confidence)
            )
        if mode in ("line", "dual"):
            result.append(
                paint_lines(image, memory.valid, (previous.clean.line + 1) / 2)
            )
        if mode == "calibration":
            pose = cast(CourtRawPoseOutput, previous.output.pose)
            projection = project_camera(pose.values, memory.content_hw)
            result.append(
                paint_lines(
                    image, memory.valid, projected_lines(memory.grid, projection)
                )
            )
        return result

    def _features(self, memory: Memory, previous: Estimate | None) -> Features:
        base = cast(
            Features, self._feature_forward_values(memory.image, memory.features)
        )
        if previous is None or self.flow.feedback == "none":
            return base
        # Independent batch entries, never a composite of the two drawings.
        with torch.no_grad():
            images = torch.cat(self._overlays(memory, previous))
            call = CourtModelCall(images, (), len(images), *images.shape[-2:])
            encoded = self.overlay_encoder.prepare(call).model_args[1:]
        fused = []
        for layer, original, raw, overlay in zip(
            self.fusion, base, memory.features, encoded, strict=True
        ):
            delta = torch.cat([view - raw for view in overlay.split(len(raw))], dim=1)
            fused.append(original + layer(delta))
        # Preserve local differences for DPT. Deep patches can also match
        # differences elsewhere on the court via cross attention.
        query = base[3].flatten(2).transpose(1, 2)
        difference = (fused[3] - base[3]).flatten(2).transpose(1, 2)
        invalid = None if memory.patch_mask is None else ~memory.patch_mask.flatten(1)
        context, _ = self.cross(
            query, difference, difference, key_padding_mask=invalid, need_weights=False
        )
        return (
            fused[0],
            fused[1],
            fused[2],
            fused[3] + context.transpose(1, 2).reshape_as(base[3]),
        )

    def _camera(self, query: Tensor, content_hw: Tensor) -> CourtRawPoseOutput:
        # Predict offsets from a camera looking down the court from behind
        # the near baseline. Pose10D carries the centre, two rows and log(f_px).
        residual = self.pose_head(self.camera_norm(query)).values.float()
        prior = residual.new_tensor([0, -18, 7, 1, 0, 0, 0, -0.36, 0.933])
        scale = residual.new_tensor([10, 10, 5, 1, 1, 1, 1, 1, 1])
        log_f = content_hw.amax(1, keepdim=True).float().log() + residual[:, 9:]
        return CourtRawPoseOutput(
            torch.cat((prior + scale * residual[:, :9], log_f), dim=1)
        )

    def _estimate(
        self, memory: Memory, state: FlowState, time: float, previous: Estimate | None
    ) -> Estimate:
        a, b, c, deep = self._features(memory, previous)
        t = self.time_embedding(state.xy.new_full((len(deep), 1), time))
        tokens = self.point_id + self.point_embedding(state.xy) + t[:, None]
        h, w = state.line.shape[-2:]
        patch = self.encoder.patch_size
        line = F.pad(state.line * memory.valid, (0, -w % patch, 0, -h % patch))
        conditioned = deep + self.line_embedding(line) + t[:, :, None, None]
        transformed = self.transformer_encoder(
            conditioned, patch_valid_mask=memory.patch_mask, state_tokens=tokens
        )
        logits = self._decode(memory.image, (a, b, c, transformed.spatial))
        pose = (
            self._camera(transformed.pose_query, memory.content_hw)
            if self.flow.feedback == "calibration"
            else None
        )
        kp = logits["kp"].float()
        # Compute soft-argmax directly in the unpadded image coordinate system.
        logits_xy = (kp / 0.2).masked_fill(~memory.valid, -torch.inf)
        probs = logits_xy.flatten(2).softmax(-1).view_as(kp)
        x = (probs.sum(-2) * memory.grid[0, :, 0]).sum(-1)
        y = (probs.sum(-1) * memory.grid[:, 0, 1]).sum(-1)
        xy = torch.stack((x, y), dim=-1) / memory.span_xy
        clean = FlowState(2 * xy - 1, 2 * logits["line"].float().sigmoid() - 1)
        return Estimate(CourtModelOutput(logits, pose), clean)

    def training_estimate(
        self, call: CourtTrainingCall, step: int
    ) -> tuple[CourtModelOutput, dict[str, Tensor]]:
        """Stratify updates over the inference grid. Use detached visual self-conditioning."""
        memory = self._memory(*call.model_call.model_args)
        noise = _noise(memory, None)
        target, visible = _target(call, memory)
        index = (step + 1) % self.flow.steps
        time = index / self.flow.steps
        previous = None
        if index and self.flow.feedback != "none":
            # Avoid caching detached AMP weights for the subsequent backward pass.
            device = memory.image.device.type
            with (
                torch.no_grad(),
                torch.autocast(
                    device,
                    enabled=torch.is_autocast_enabled(device),
                    cache_enabled=False,
                ),
            ):
                before = (index - 1) / self.flow.steps
                previous = self._estimate(
                    memory, noise.towards(target, before), before, None
                )
        estimate = self._estimate(memory, noise.towards(target, time), time, previous)
        return estimate.output, _objective(estimate, target, memory, visible, time)

    def forward(
        self,
        x: Tensor,
        feature_1: Tensor | None = None,
        feature_2: Tensor | None = None,
        feature_3: Tensor | None = None,
        feature_4: Tensor | None = None,
        patch_valid_mask: Tensor | None = None,
        content_size_hw: Tensor | None = None,
    ) -> CourtModelOutput:
        """Validation and inference always roll out from noise, with no labels."""
        memory = self._memory(
            x,
            feature_1,
            feature_2,
            feature_3,
            feature_4,
            patch_valid_mask,
            content_size_hw,
        )
        state = _noise(memory, self.flow.seed)
        previous = self._estimate(memory, state, 0.0, None)
        for i in range(1, self.flow.steps):
            # Euler step with v=(clean-state)/(1-t), dt=1/N.
            state = state.towards(previous.clean, 1 / (self.flow.steps - i + 1))
            previous = self._estimate(memory, state, i / self.flow.steps, previous)
        # The last Euler fraction is one, so its endpoint is the clean output.
        return previous.output
