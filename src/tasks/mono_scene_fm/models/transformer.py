"""Single-clip conditional scene network. No padding mask or causal mask."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, NamedTuple, TypeAlias

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..configuration.flow import FlowConfig
from ..skeleton.store import Skeleton
from .feedback import LimbFK, residual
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
        self, x: Tensor, context: Tensor, phase: Tensor | None = None
    ) -> Tensor:
        def split(t: Tensor) -> Tensor:
            return t.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q = split(self.query(x))
        k, v = (split(t) for t in self.kv(context).chunk(2, dim=-1))
        if phase is not None:
            q, k = rotate(q, phase), rotate(k, phase)
        result = F.scaled_dot_product_attention(q, k, v)
        return self.out(result.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float, visual: bool = True):
        super().__init__()
        self.cross = Attention(d, heads) if visual else None
        self.self_attn = Attention(d, heads)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.modulate = nn.Linear(d, (6 if visual else 4) * d)
        self.dropout = nn.Dropout(dropout)

    def attend_video(self, queries: Tensor, cond: Condition) -> Tensor:
        assert self.cross is not None
        f, _, d = queries.shape
        # Each output queries just one feature grid. A dummy tail query
        # for an odd clip never becomes a key.
        if cond.stride == 1:
            return self.cross(queries + cond.offset, cond.visual)
        paired = F.pad(queries + cond.offset, (0, 0, 0, 0, 0, f % 2)).reshape(-1, 10, d)
        return self.cross(paired, cond.visual).reshape(-1, 5, d)[:f]

    def forward(self, x: Tensor, cond: Condition, time: Tensor) -> Tensor:
        if self.cross is None:
            c, d, e, f = self.modulate(time).chunk(4)
        else:
            a, b, c, d, e, f = self.modulate(time).chunk(6)
            dynamic = x[:-4].unflatten(0, (-1, 5))
            cross = self.attend_video(self.norm(dynamic) * (1 + a) + b, cond)
            x = torch.cat(((dynamic + self.dropout(cross)).flatten(0, 1), x[-4:]))
        y = (self.norm(x) * (1 + c) + d).unsqueeze(0)
        x = x + self.dropout(self.self_attn(y, y, cond.phase).squeeze(0))
        return x + self.dropout(self.ffn(self.norm(x) * (1 + e) + f))


def tokens(scene: Scene) -> tuple[Tensor, ...]:
    return (scene.ball, *scene.players.unbind(1), *scene.static.unbind(0))


class Velocity(nn.Module):
    pose_scale: Tensor
    grid: Tensor

    def __init__(self, cfg: FlowConfig, checkpoint_root: Path = Path("ckpt")):
        super().__init__()
        self.cfg = cfg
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
            Block(d, cfg.heads, cfg.dropout, cfg.visual) for _ in range(cfg.layers)
        )
        self.norm = nn.LayerNorm(d)
        self.pose = nn.Linear(17 * 4, d) if cfg.skeleton else None
        self.error = nn.Linear(12 * 5, d) if cfg.feedback_limit is not None else None
        self.fk = LimbFK(checkpoint_root) if self.error is not None else None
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
        self, features: FeatureGrid, frames: int, pose: Skeleton | None = None
    ) -> Condition:
        grids = features if isinstance(features, tuple) else (features,)
        if frames <= 0 or len(grids) != len(self.cfg.feature_dims):
            raise ValueError(
                "Expected configured feature grids and positive frame count"
            )
        device = self.object_id.device
        if (self.pose is None) != (pose is None):
            raise ValueError("Skeleton and model settings disagree")
        embedding = None
        if pose is not None and self.pose is not None:
            if pose.joints.shape != (frames, 4, 17, 4) or pose.camera.shape != (3, 7):
                raise ValueError("Skeleton shape or timing mismatch")
            pose = pose.to(device)
            embedding = self.pose((pose.joints / self.pose_scale).flatten(-2))
        k = torch.arange(frames, device=device)
        if not self.cfg.visual:
            empty = self.object_id.new_empty(0)
            return self.feedback(
                Condition(
                    empty, empty, temporal_phase(k, self.cfg), 1, pose, embedding
                ),
                None,
            )
        projected = self.project_grids(grids, frames)
        visual = projected + self.grid.to(projected.dtype)
        # Per-frame streams are centered. Preserve the half-frame phase of
        # any shared stream, including a single covered frame at the end.
        offset = torch.zeros_like(k, dtype=torch.float32)
        if 2 in self.cfg.strides:
            offset = (2 * (k % 2) - 1).float()
            if frames % 2:
                offset[-1] = 0
        return self.feedback(
            Condition(
                visual,
                self.offset(offset[:, None, None]),
                temporal_phase(k, self.cfg),
                min(self.cfg.strides),
                pose,
                embedding,
            ),
            None,
        )

    def feedback(self, cond: Condition, estimate: Scene | None) -> Condition:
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
        return cond._replace(error=values.flatten(-2))

    def forward(self, state: Scene, tau: Tensor, cond: Condition) -> Scene:
        t = self.time(sinusoid(1000 * tau.reshape(()), self.cfg.width))
        entries = [proj(x) for proj, x in zip(self.inputs, tokens(state), strict=True)]
        dynamic = torch.stack(entries[:5], 1) + self.object_id[:5]
        if cond.pose_embedding is not None:
            addition = cond.pose_embedding
            if self.error is not None:
                assert cond.error is not None
                addition = addition + self.error(cond.error)
            dynamic = torch.cat((dynamic[:, :1], dynamic[:, 1:] + addition), 1)
        static = torch.stack(entries[5:]) + self.object_id[5:]
        x = torch.cat((dynamic.flatten(0, 1), static))
        for layer in self.layers:
            x = layer(x, cond, t)
        x = self.norm(x)
        parts = (*x[:-4].unflatten(0, (-1, 5)).unbind(1), *x[-4:].unbind(0))
        out = [proj(v) for proj, v in zip(self.outputs, parts, strict=True)]
        return Scene(out[0], torch.stack(out[1:5], 1), torch.stack(out[5:]))
