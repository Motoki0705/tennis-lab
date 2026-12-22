"""Single-clip conditional scene network. No padding mask or causal mask."""

from __future__ import annotations

from typing import Literal, NamedTuple, TypeAlias

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..configuration.flow import FlowConfig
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


def spatial_grid(width: int) -> Tensor:
    y, x = torch.meshgrid(torch.arange(14), torch.arange(24), indexing="ij")
    return torch.cat([sinusoid(a.flatten(), width // 2) for a in (y, x)], -1)


FeatureGrid: TypeAlias = Tensor | tuple[Tensor, ...]


class Condition(NamedTuple):
    visual: Tensor  # T,336,D
    offset: Tensor  # F,1,D
    phase: Tensor  # 5F+4,D_head/2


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
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.cross = Attention(d, heads)
        self.self_attn = Attention(d, heads)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.modulate = nn.Linear(d, 6 * d)
        self.dropout = nn.Dropout(dropout)

    def attend_video(self, queries: Tensor, cond: Condition) -> Tensor:
        f, _, d = queries.shape
        # Two independent rows of five queries share K,V. SDPA normalizes over
        # 336 keys per query. A dummy tail query never becomes a key.
        paired = F.pad(queries + cond.offset, (0, 0, 0, 0, 0, f % 2)).reshape(-1, 10, d)
        return self.cross(paired, cond.visual).reshape(-1, 5, d)[:f]

    def forward(self, x: Tensor, cond: Condition, time: Tensor) -> Tensor:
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
    def __init__(self, cfg: FlowConfig):
        super().__init__()
        self.cfg = cfg
        self.weight_source: Literal["model", "ema"] = "model"
        d = cfg.width
        sizes = [3] + [135] * 4 + [11] * 4
        self.inputs = nn.ModuleList(nn.Linear(n, d) for n in sizes)
        self.outputs = nn.ModuleList(nn.Linear(d, n) for n in sizes)
        self.object_id = nn.Parameter(torch.randn(9, d) * 0.02)
        r = cfg.projection_rank
        channels = sum(cfg.feature_dims)
        self.visual = (
            nn.Linear(channels, d)
            if r is None
            else nn.Sequential(nn.Linear(channels, r, bias=False), nn.Linear(r, d))
        )
        self.register_buffer("grid", spatial_grid(d), persistent=False)
        self.offset = nn.Linear(1, d)
        self.time = nn.Sequential(
            nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU()
        )
        self.layers = nn.ModuleList(
            Block(d, cfg.heads, cfg.dropout) for _ in range(cfg.layers)
        )
        self.norm = nn.LayerNorm(d)

    def condition(self, features: FeatureGrid, frames: int) -> Condition:
        grids = features if isinstance(features, tuple) else (features,)
        if (
            frames <= 0
            or len(grids) != len(self.cfg.feature_dims)
            or any(
                grid.shape != ((frames + 1) // 2, 14, 24, dim)
                for grid, dim in zip(grids, self.cfg.feature_dims, strict=True)
            )
        ):
            raise ValueError(
                "Expected ceil(F/2) full 14x24 grids with configured channels"
            )
        device = self.object_id.device
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        parts = [grid.to(device, dtype=dtype) for grid in grids]
        visual_input = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        projected = self.visual(visual_input.flatten(1, 2))
        visual = projected + self.grid.to(projected.dtype)
        k = torch.arange(frames, device=device)
        # 60 * (k/30 - patch_center_s), in half-frames. The odd tail is centred.
        offset = (2 * (k % 2) - 1).float()
        if frames % 2:
            offset[-1] = 0
        return Condition(
            visual,
            self.offset(offset[:, None, None]),
            temporal_phase(k, self.cfg),
        )

    def forward(self, state: Scene, tau: Tensor, cond: Condition) -> Scene:
        t = self.time(sinusoid(1000 * tau.reshape(()), self.cfg.width))
        entries = [proj(x) for proj, x in zip(self.inputs, tokens(state), strict=True)]
        dynamic = torch.stack(entries[:5], 1) + self.object_id[:5]
        static = torch.stack(entries[5:]) + self.object_id[5:]
        x = torch.cat((dynamic.flatten(0, 1), static))
        for layer in self.layers:
            x = layer(x, cond, t)
        x = self.norm(x)
        parts = (*x[:-4].unflatten(0, (-1, 5)).unbind(1), *x[-4:].unbind(0))
        out = [proj(v) for proj, v in zip(self.outputs, parts, strict=True)]
        return Scene(out[0], torch.stack(out[1:5], 1), torch.stack(out[5:]))
