"""Single-clip conditional scene network. Optional clip-wide player slots."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, NamedTuple, TypeAlias

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..configuration.flow import FlowConfig
from ..skeleton.store import Skeleton
from .feedback import (
    LimbFK,
    ball_rays,
    contact_geometry,
    normalize_contact,
    pixel_residual,
    residual,
    sample_grid,
)
from .state import Scene


def angles(x: Tensor, width: int, *, max_frequency: float, base: float) -> Tensor:
    i = torch.arange(0, width, 2, device=x.device, dtype=torch.float32)
    return x[..., None] * (max_frequency * base ** (-i / width))


def sinusoid(x: Tensor, width: int) -> Tensor:
    phase = angles(x, width, max_frequency=1.0, base=10000.0)
    return torch.cat((phase.sin(), phase.cos()), -1)


def temporal_phase(k: Tensor, cfg: FlowConfig) -> Tensor:
    # Avoid rounding k/30 before applying the angular frequencies. At 30 rad/s
    # the first channel then advances by exactly one even late in long clips.
    seconds = F.pad((k.double() / 30).repeat_interleave(5), (0, 4))
    return angles(
        seconds,
        cfg.width // cfg.heads,
        max_frequency=cfg.rope_max_rad_per_s,
        base=cfg.rope_base,
    ).float()


def spatial_grid(width: int, rows: int, columns: int) -> Tensor:
    y, x = torch.meshgrid(torch.arange(rows), torch.arange(columns), indexing="ij")
    return torch.cat([sinusoid(a.flatten(), width // 2) for a in (y, x)], -1)


PlayerSlots: TypeAlias = tuple[bool, bool, bool, bool]
FeatureGrid: TypeAlias = Tensor | tuple[Tensor, ...]


def pack_cells(grid: Tensor) -> Tensor:
    """Row-major 2x2 space-to-depth, never averaging adjacent cells."""
    t, h, w, c = grid.shape
    return (
        grid.view(t, h // 2, 2, w // 2, 2, c)
        .transpose(2, 3)
        .reshape(t, h // 2, w // 2, 4 * c)
    )


class Condition(NamedTuple):
    visual: Tensor  # T,rows*columns,D
    offset: Tensor  # F,1,D
    phase: Tensor  # 5F+4,D_head/2
    stride: int
    pose: Skeleton | None = None
    pose_embedding: Tensor | None = None
    error: Tensor | None = None
    ball_2d: Tensor | None = None
    ball_embedding: Tensor | None = None
    ball_error: Tensor | None = None
    key_mask: Tensor | None = None
    contact: Tensor | None = None  # F,4,6
    raw_grid: Tensor | None = None  # frozen, before projection and spatial embedding
    local: Tensor | None = None  # F,5,C

    @property
    def slots(self) -> Tensor | None:
        return None if self.key_mask is None else self.key_mask[0, -4:]


def rotate(x: Tensor, phase: Tensor) -> Tensor:
    a, b = x.float().chunk(2, dim=-1)
    cos, sin = phase.cos(), phase.sin()
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        phase: Tensor | None = None,
        *,
        key_mask: Tensor | None = None,
    ) -> Tensor:
        def split(t: Tensor) -> Tensor:
            return t.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q = split(self.query(x))
        k, v = (split(t) for t in self.kv(context).chunk(2, dim=-1))
        if phase is not None:
            q, k = rotate(q, phase), rotate(k, phase)
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        return self.out(result.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(
        self,
        d: int,
        heads: int,
        dropout: float,
        visual: bool = True,
        *,
        ball_visual: bool = True,
    ):
        super().__init__()
        self.ball_visual = ball_visual
        self.cross = Attention(d, heads) if visual else None
        self.self_attn = Attention(d, heads)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.modulate = nn.Linear(d, (6 if visual else 4) * d)
        self.dropout = nn.Dropout(dropout)

    def attend_video(self, queries: Tensor, cond: Condition) -> Tensor:
        assert self.cross is not None
        f, objects, d = queries.shape
        # Each output queries just one feature grid. A dummy tail query
        # for an odd clip never becomes a key.
        if cond.stride == 1:
            return self.cross(queries + cond.offset, cond.visual)
        paired = F.pad(queries + cond.offset, (0, 0, 0, 0, 0, f % 2)).reshape(
            -1, 2 * objects, d
        )
        return self.cross(paired, cond.visual).reshape(-1, objects, d)[:f]

    def forward(self, x: Tensor, cond: Condition, time: Tensor) -> Tensor:
        if self.cross is None:
            c, d, e, f = self.modulate(time).chunk(4)
        else:
            a, b, c, d, e, f = self.modulate(time).chunk(6)
            dynamic = x[:-4].unflatten(0, (-1, 5))
            # Slot 0 bypasses the entire visual residual in E014, including Q projection.
            queries = dynamic if self.ball_visual else dynamic[:, 1:]
            cross = self.attend_video(self.norm(queries) * (1 + a) + b, cond)
            updated = queries + self.dropout(cross)
            if not self.ball_visual:
                updated = torch.cat((dynamic[:, :1], updated), dim=1)
            x = torch.cat((updated.flatten(0, 1), x[-4:]))
        y = (self.norm(x) * (1 + c) + d).unsqueeze(0)
        x = x + self.dropout(
            self.self_attn(y, y, cond.phase, key_mask=cond.key_mask).squeeze(0)
        )
        return x + self.dropout(self.ffn(self.norm(x) * (1 + e) + f))


def tokens(scene: Scene) -> tuple[Tensor, ...]:
    return (scene.ball, *scene.players.unbind(1), *scene.static.unbind(0))


def zero_projection(channels: int, width: int) -> nn.Linear:
    # Initializing the optional branch must not advance the dropout RNG.
    with torch.random.fork_rng(devices=[]):
        layer = nn.Linear(channels, width, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


class Velocity(nn.Module):
    pose_scale: Tensor
    grid: Tensor

    def __init__(self, cfg: FlowConfig, checkpoint_root: Path = Path("ckpt")):
        super().__init__()
        self.cfg = cfg
        # E018 shares one learned key/value input across the whole missing video.
        self.empty_video = (
            nn.Parameter(torch.zeros(cfg.width)) if cfg.video_dropout else None
        )
        self.weight_source: Literal["model", "ema"] = "model"
        d = cfg.width
        sizes = [3] + [135] * 4 + [11] * 4
        self.inputs = nn.ModuleList(nn.Linear(n, d) for n in sizes)
        self.outputs = nn.ModuleList(nn.Linear(d, n) for n in sizes)
        self.object_id = nn.Parameter(torch.randn(9, d) * 0.02)
        if cfg.visual:
            r = cfg.projection_rank
            factor = 2 if cfg.pack_2x2 else 1
            channels = sum(cfg.feature_dims) * factor**2
            self.visual = (
                nn.Linear(channels, d)
                if r is None
                else nn.Sequential(nn.Linear(channels, r, bias=False), nn.Linear(r, d))
            )
            self.register_buffer(
                "grid",
                spatial_grid(d, cfg.grid[0] // factor, cfg.grid[1] // factor),
                persistent=False,
            )
            self.offset = nn.Linear(1, d)
        self.time = nn.Sequential(
            nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU()
        )
        self.layers = nn.ModuleList(
            Block(d, cfg.heads, cfg.dropout, cfg.visual, ball_visual=cfg.ball_visual)
            for _ in range(cfg.layers)
        )
        self.norm = nn.LayerNorm(d)
        self.pose = nn.Linear(17 * 4, d) if cfg.skeleton else None
        self.error = nn.Linear(12 * 5, d) if cfg.feedback_limit is not None else None
        self.fk = (
            LimbFK(checkpoint_root) if self.error is not None or cfg.fk_weight else None
        )
        self.detection = nn.Linear(4, d) if cfg.ball_2d else None
        self.ball_error = nn.Linear(5, d) if cfg.ball_feedback else None
        self.contact_projection = zero_projection(4 * 6, d) if cfg.contact else None
        self.local_projection = (
            zero_projection(cfg.feature_dims[0], d) if cfg.reread else None
        )
        self.ray_projection = nn.Linear(6, d, bias=False) if cfg.ball_ray else None
        if cfg.skeleton:
            self.register_buffer(
                "pose_scale", torch.tensor([768.0, 448.0, 1.0, 1.0]), persistent=False
            )

    def project_grids(self, grids: tuple[Tensor, ...], frames: int) -> Tensor:
        cfg = self.cfg
        device = self.object_id.device
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        stride = min(cfg.strides)
        projected: Tensor | None = None
        offset = 0
        for raw, step, channels in zip(
            grids, cfg.strides, cfg.feature_dims, strict=True
        ):
            if raw.shape != ((frames + step - 1) // step, *cfg.grid, channels):
                raise ValueError(
                    "Expected ceil(F/stride) grids with configured dimensions"
                )
            part = raw.to(device, dtype=dtype, non_blocking=True)
            if cfg.pack_2x2:
                part = pack_cells(part)
            x = part.flatten(1, 2)
            if len(grids) == 1:
                return self.visual(x)
            # Split the columns of the same linear map. This is equivalent to
            # concatenation but never materializes two copies of a 1664-d grid.
            layer = (
                self.visual if isinstance(self.visual, nn.Linear) else self.visual[0]
            )
            weight = layer.weight[:, offset : offset + x.shape[-1]]
            value = F.linear(x, weight, layer.bias if offset == 0 else None)
            offset += x.shape[-1]
            if step != stride:
                value = value.repeat_interleave(2, 0)[:frames]
            projected = value if projected is None else projected + value
        assert projected is not None
        if isinstance(self.visual, nn.Sequential):
            projected = self.visual[1](projected)
        return projected

    def condition(
        self,
        features: FeatureGrid | None,
        frames: int,
        pose: Skeleton | None = None,
        ball_2d: Tensor | None = None,
        *,
        player_slots: PlayerSlots | None = None,
    ) -> Condition:
        grids = (
            ()
            if features is None
            else features
            if isinstance(features, tuple)
            else (features,)
        )
        if features is None and self.empty_video is None:
            raise ValueError("Missing video requires video dropout training")
        if frames <= 0 or (
            features is not None and len(grids) != len(self.cfg.feature_dims)
        ):
            raise ValueError(
                "Expected configured feature grids and positive frame count"
            )
        device = self.object_id.device
        if (self.pose is None) != (pose is None):
            raise ValueError("Skeleton and model settings disagree")
        if (self.detection is None) != (ball_2d is None):
            raise ValueError("Ball detections and model settings disagree")
        ball_embedding = None
        if self.detection is not None and ball_2d is not None:
            if ball_2d.shape != (frames, 4):
                raise ValueError("Ball detection shape or timing mismatch")
            ball_2d = ball_2d.to(device, non_blocking=True)
            if self.cfg.contact or self.cfg.reread or self.cfg.ball_ray:
                ball_2d = torch.where(ball_2d[:, 3:] > 0, ball_2d, 0.0)
            ball_embedding = self.detection(ball_2d / self.pose_scale)
        embedding = None
        if pose is not None and self.pose is not None:
            if pose.joints.shape != (frames, 4, 17, 4) or pose.camera.shape != (3, 7):
                raise ValueError("Skeleton shape or timing mismatch")
            pose = pose.to(device)
            embedding = self.pose((pose.joints / self.pose_scale).flatten(-2))
            if self.ray_projection is not None:
                assert ball_embedding is not None and ball_2d is not None
                with torch.autocast(device.type, enabled=False):
                    rays = ball_rays(pose.camera, ball_2d)
                ball_embedding = ball_embedding + self.ray_projection(rays)
        k = torch.arange(frames, device=device)
        raw_grid = None
        if self.cfg.visual:
            stride = min(self.cfg.strides)
            if features is None:
                assert self.empty_video is not None
                visual = self.empty_video.expand((frames + stride - 1) // stride, 1, -1)
            else:
                if self.local_projection is not None:
                    # Keep one device copy. Never repeat a grid for its second frame.
                    raw_grid = grids[0].detach().to(device, non_blocking=True)
                    grids = (raw_grid,)
                projected = self.project_grids(grids, frames)
                visual = projected + self.grid.to(projected.dtype)
            # Per-frame streams are centered. Preserve the half-frame phase of
            # any shared stream, including a single covered frame at the end.
            offset = torch.zeros_like(k, dtype=torch.float32)
            if 2 in self.cfg.strides:
                offset = (2 * (k % 2) - 1).float()
                if frames % 2:
                    offset[-1] = 0
            query_offset = self.offset(offset[:, None, None])
        else:
            visual = query_offset = self.object_id.new_empty(0)
            stride = 1
        # The ball stays visible. Empty queries cannot influence other tokens:
        # video keys are shared and every self-attention layer excludes empty keys.
        key_mask = None
        if player_slots is not None:
            if len(player_slots) != 4 or any(type(v) is not bool for v in player_slots):
                raise ValueError("Expected four boolean player slots")
            if not all(player_slots):
                slots = torch.tensor(player_slots, device=device)
                dynamic = F.pad(slots, (1, 0), value=True).repeat(frames)
                key_mask = torch.cat((dynamic, slots))[None, :]
        return self.feedback(
            Condition(
                visual,
                query_offset,
                temporal_phase(k, self.cfg),
                stride,
                pose,
                embedding,
                ball_2d=ball_2d,
                ball_embedding=ball_embedding,
                key_mask=key_mask,
                raw_grid=raw_grid,
            ),
            None,
        )

    def reread(self, cond: Condition, estimate: Scene) -> Condition:
        if self.local_projection is None or cond.pose is None or cond.raw_grid is None:
            raise ValueError("Reread requires a calibrated video condition")
        with torch.no_grad(), torch.autocast(self.object_id.device.type, enabled=False):
            xyz = torch.cat((estimate.ball[:, None], estimate.players[..., :3]), 1)
            local = sample_grid(
                cond.raw_grid, cond.stride, cond.pose.camera, xyz, cond.slots
            )
        return cond._replace(local=local)

    def feedback(
        self, cond: Condition, estimate: Scene | None, *, read_video: bool = True
    ) -> Condition:
        if self.error is None:
            if estimate is not None:
                raise ValueError("Feedback is disabled")
            return cond
        assert (
            self.fk is not None
            and cond.pose is not None
            and self.cfg.feedback_limit is not None
        )
        with torch.no_grad(), torch.autocast(self.object_id.device.type, enabled=False):
            points = None if estimate is None else self.fk(estimate)
            values = residual(cond.pose, points, self.cfg.feedback_limit)
            ball_error = None
            if self.ball_error is not None:
                assert cond.ball_2d is not None
                xyz = None if estimate is None else estimate.ball
                delta = pixel_residual(
                    cond.pose.camera, cond.ball_2d, xyz, self.cfg.feedback_limit
                )
                # Missing frames carry no trace of the preceding 3D estimate.
                ball_error = torch.where(cond.ball_2d[:, 3:] > 0, delta, 0.0)
            contact = None
            if self.contact_projection is not None and points is not None:
                assert cond.ball_2d is not None
                # LimbFK already gives both wrists in COCO order (indices 9 and 10).
                geometry = contact_geometry(
                    cond.pose.camera, cond.ball_2d, points[:, :, 4:6], cond.slots
                )
                contact = normalize_contact(geometry, self.cfg.feedback_limit)
        updated = cond._replace(
            error=values.flatten(-2), ball_error=ball_error, contact=contact, local=None
        )
        if read_video and estimate is not None and cond.raw_grid is not None:
            return self.reread(updated, estimate)
        return updated

    def forward(self, state: Scene, tau: Tensor, cond: Condition) -> Scene:
        t = self.time(sinusoid(1000 * tau.reshape(()), self.cfg.width))
        entries = [proj(x) for proj, x in zip(self.inputs, tokens(state), strict=True)]
        dynamic = torch.stack(entries[:5], 1) + self.object_id[:5]
        if cond.pose_embedding is not None:
            addition = cond.pose_embedding
            if self.error is not None:
                assert cond.error is not None
                addition = addition + self.error(cond.error)
            ball = dynamic[:, :1]
            if cond.ball_embedding is not None:
                detected = cond.ball_embedding
                if self.ball_error is not None:
                    assert cond.ball_error is not None
                    detected = detected + self.ball_error(cond.ball_error)
                if self.contact_projection is not None and cond.contact is not None:
                    detected = detected + self.contact_projection(
                        cond.contact.flatten(1)
                    )
                ball = ball + detected[:, None]
            dynamic = torch.cat((ball, dynamic[:, 1:] + addition), 1)
        if self.local_projection is not None and cond.local is not None:
            dynamic = dynamic + self.local_projection(cond.local)
        static = torch.stack(entries[5:]) + self.object_id[5:]
        x = torch.cat((dynamic.flatten(0, 1), static))
        for layer in self.layers:
            x = layer(x, cond, t)
        x = self.norm(x)
        parts = (*x[:-4].unflatten(0, (-1, 5)).unbind(1), *x[-4:].unbind(0))
        out = [proj(v) for proj, v in zip(self.outputs, parts, strict=True)]
        return Scene(out[0], torch.stack(out[1:5], 1), torch.stack(out[5:]))
