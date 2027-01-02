"""The scene transformer of E035 and of the conditions of E036.

A batch holds several drawn states of one clip. They share the video: its keys and values
are computed once, for all states, both predictions of an update and all steps of a
sampler. This is why neither the flow time nor dropout touches them.

A block reads the video, then the drawing of an earlier estimate if there is one, then the
whole scene, and ends in a SwiGLU. Every residual starts behind a gate of zero.

Only players on the court have tokens, so an empty slot cannot influence anything.

All conditions have the same weights with the same start, also those that a condition never
uses. Such weights get no gradient, so they change neither the clipping nor any other
weight, and the network never reads them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..models.state import Scene
from ..models.transformer import PlayerSlots, angles, rotate, sinusoid, spatial_grid
from .config import Common, Config, ContactSettings

VALUES = 7  # of a projected point, see ``geometry``
JOINTS = 22
HEAD = 256  # inner width of the heads for the contacts
SUBLAYERS = ("video", "redrawn", "scene", "ffn")
# For a draw, layer by layer: what multiplies its residuals, in the order of SUBLAYERS.
Kept = tuple[tuple[float, ...], ...]


class KeyValue(NamedTuple):
    key: Tensor
    value: Tensor


class Events(NamedTuple):
    """What the network says about the contacts, for N scenes or for one."""

    logits: Tensor  # N,F,3: shot, bounce, net
    until: Tensor  # N,F,3: seconds until the nearest one of each kind
    hitter: Tensor  # N,F,P: scores of the players, if there is a shot


class Prediction(NamedTuple):
    velocity: Scene
    events: Events | None


class Video(NamedTuple):
    """The original video, as every layer reads it."""

    features: Tensor  # G,rows,columns,C
    layers: tuple[KeyValue, ...]


def call(run: Callable[..., Any], *args: object) -> Any:
    return run(*args)


def again(run: Callable[..., Any], *args: object) -> Any:
    """Keep only ``args``. The second time gets the same dropout, see ``checkpoint``."""
    return checkpoint(run, *args, use_reentrant=False)


def rms_norm(x: Tensor) -> Tensor:
    """In the type of ``x``. The graph keeps ``x`` alone, and no wider copy of it."""
    rms = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32)
    rms = rms / math.sqrt(x.shape[-1])
    return x * (1 / (rms + 1e-6)).to(x.dtype)


class Attention(nn.Module):
    """QK-Norm over each head. One gain is enough, on the queries: only products count."""

    def __init__(self, width: int, heads: int, context: int):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(context, width, bias=False)
        self.value = nn.Linear(context, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.gain = nn.Parameter(torch.ones(width // heads))

    def split(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.heads, -1)).transpose(-2, -3)

    def read(self, context: Tensor) -> KeyValue:
        return KeyValue(
            rms_norm(self.split(self.key(context))), self.split(self.value(context))
        )

    def forward(self, x: Tensor, seen: KeyValue, phase: Tensor | None = None) -> Tensor:
        q = rms_norm(self.split(self.query(x)))
        q = q * self.gain.to(q.dtype)
        k = seen.key
        if phase is not None:
            q, k = rotate(q, phase), rotate(k, phase)
        result = F.scaled_dot_product_attention(q, k, seen.value)
        return self.out(result.transpose(-2, -3).flatten(-2))


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def to_grids(x: Tensor) -> Tensor:
    """[N,F,O,D] to [G,N,2O,D]: the queries of the two frames that share a grid.

    An odd clip gets an empty last frame. It never becomes a key and is cut off again.
    """
    n, f, o, d = x.shape
    padded = F.pad(x, (0, 0, 0, 0, 0, f % 2))
    return padded.reshape(n, -1, 2 * o, d).transpose(0, 1)


def from_grids(x: Tensor, frames: int, objects: int) -> Tensor:
    """[G,N,2O,D] to [N,FO,D]."""
    return x.transpose(0, 1).flatten(1, 2)[:, : frames * objects]


def zeros(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def enter(x: Tensor, part: Tensor) -> Tensor:
    """The input of a sub-layer. ``part`` holds shift, scale and gate, [N,3,1,D]."""
    return rms_norm(x) * (1 + part[:, 1]) + part[:, 0]


class Block(nn.Module):
    """``see``, ``relate`` and ``think`` are the residuals that every state needs. They
    have no randomness and no choice in them, so ``timing`` can compile them."""

    def __init__(self, cfg: Config, redrawn: bool):
        super().__init__()
        d = cfg.width
        self.dropout = cfg.dropout
        self.video = Attention(d, cfg.heads, cfg.features.channels)
        self.redrawn = Attention(d, cfg.heads, cfg.width) if redrawn else None
        self.scene = Attention(d, cfg.heads, d)
        self.ffn = SwiGLU(d, cfg.ffn_width)
        self.modulate = zeros(nn.Linear(d, 3 * (len(SUBLAYERS) - (not redrawn)) * d))

    def see(self, x: Tensor, part: Tensor, query: Tensor, video: KeyValue) -> Tensor:
        _, frames, objects, _ = query.shape
        moving = x[:, : frames * objects].unflatten(1, (frames, objects))
        q = to_grids(enter(moving, part[:, :, None]) + query)
        found = self.video(q.flatten(1, 2), video).view_as(q)
        return from_grids(found, frames, objects)

    def compare(
        self, x: Tensor, part: Tensor, query: Tensor, redrawn: Mapping[int, Tensor]
    ) -> Tensor:
        """Every draw at its own drawing. Those without one get zero."""
        _, frames, objects, _ = query.shape
        moving = x[:, : frames * objects].unflatten(1, (frames, objects))
        q = to_grids(enter(moving, part[:, :, None]) + query)
        # A drawing is as large as the video, so its keys are not kept for the gradient
        # but computed again.
        found = {i: again(self.look, q[:, i], drawn) for i, drawn in redrawn.items()}
        nothing = torch.zeros_like(q[:, 0])
        every = [found.get(i, nothing) for i in range(q.shape[1])]
        return from_grids(torch.stack(every, 1), frames, objects)

    def look(self, queries: Tensor, drawn: Tensor) -> Tensor:
        """``queries`` are [G,2O,D], and ``drawn`` is [G,cells,D]."""
        assert self.redrawn is not None
        return self.redrawn(queries, self.redrawn.read(drawn))

    def relate(self, x: Tensor, part: Tensor, phase: Tensor) -> Tensor:
        y = enter(x, part)
        return self.scene(y, self.scene.read(y), phase)

    def think(self, x: Tensor, part: Tensor) -> Tensor:
        return self.ffn(enter(x, part))

    def forward(
        self,
        x: Tensor,  # N,FO+P,D: the ball and the players of every frame, the static ones
        time: Tensor,  # N,D
        phase: Tensor,
        video: KeyValue,
        query: Tensor,  # N,F,O,D: what the queries of all videos get on top
        redrawn: Mapping[int, Tensor],  # by draw, only those that this layer reads
        kept: Tensor | None,  # N,4
        undrawn: bool = False,  # this layer would read one, if the condition had any
    ) -> Tensor:
        # In FP32: BF16 has no numbers between 1 and 1.0078.
        parts = self.modulate(time).float().unflatten(-1, (-1, 3, 1, x.shape[-1]))

        def leave(y: Tensor, number: int) -> Tensor:
            """``number`` counts from the last sub-layer, which all blocks have."""
            gate = parts[:, number, 2]
            if kept is not None:
                y = F.dropout(y, self.dropout)
                # The video is the first one, with or without the drawing after it.
                column = 0 if number == -parts.shape[1] else number
                gate = gate * kept[:, column, None, None]
            return gate * y

        def moving(y: Tensor) -> Tensor:
            return F.pad(y, (0, 0, 0, x.shape[1] - y.shape[1]))

        first = -parts.shape[1]
        x = x + leave(moving(self.see(x, parts[:, first], query, video)), first)
        if self.redrawn is not None and redrawn:
            x = x + leave(moving(self.compare(x, parts[:, -3], query, redrawn)), -3)
        elif self.redrawn is not None and undrawn and kept is not None:
            # Whatever is dropped after this is the same with and without the drawing.
            F.dropout(torch.zeros_like(x), self.dropout)
        x = x + leave(self.relate(x, parts[:, -2], phase), -2)
        return x + leave(self.think(x, parts[:, -1]), -1)


class EventHeads(nn.Module):
    """From the tokens of the ball and the players at every frame. All scores start equal,
    and every kind of contact at its ``prior``."""

    def __init__(self, width: int, cfg: ContactSettings):
        super().__init__()
        self.event = nn.Sequential(
            nn.Linear(width, HEAD), nn.SiLU(), zeros(nn.Linear(HEAD, 6))
        )
        self.hitter = nn.Sequential(
            nn.Linear(2 * width, HEAD), nn.SiLU(), zeros(nn.Linear(HEAD, 1))
        )
        self.window = cfg.tte_window
        with torch.no_grad():
            self.event[-1].bias[:3] = torch.logit(torch.tensor(cfg.prior))

    def forward(self, tokens: Tensor) -> Events:
        """Of [N,F,1+P,D]."""
        ball, players = rms_norm(tokens).split((1, tokens.shape[2] - 1), 2)
        logits, until = self.event(ball[:, :, 0]).float().chunk(2, -1)
        pairs = torch.cat((ball.expand_as(players), players), -1)
        return Events(
            logits, until * self.window, self.hitter(pairs).float().squeeze(-1)
        )


def present(slots: PlayerSlots) -> list[int]:
    """The canonical slots with a player: 0 and 1 are near the camera, 2 and 3 far."""
    if len(slots) != 4 or any(type(v) is not bool for v in slots) or not any(slots):
        raise ValueError("Expected four boolean player slots, one of them taken")
    return [i for i, taken in enumerate(slots) if taken]


class Tokens(nn.Module):
    """A scene as one token of the ball and one of every player at each frame, and one of
    every player for all frames: what goes into the layers and comes out of them.

    ``values`` are the numbers that the network gets of every point of its estimate. A
    subclass makes its layers, and ``last`` after them.
    """

    last: nn.Linear

    def __init__(self, cfg: Common, values: int):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.ball_in, self.ball_out = nn.Linear(3, d), zeros(nn.Linear(d, 3))
        self.player_in, self.player_out = nn.Linear(135, d), zeros(nn.Linear(d, 135))
        self.static_in, self.static_out = nn.Linear(11, d), zeros(nn.Linear(d, 11))
        self.kind = nn.Parameter(torch.randn(3, d) * 0.02)  # ball, player, static
        self.side = nn.Parameter(torch.randn(2, d) * 0.02)  # near, far
        self.partner = nn.Parameter(torch.randn(2, d) * 0.02)  # within a side
        self.time = nn.Sequential(
            nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU()
        )
        self.offset = nn.Linear(1, d)  # of a frame within the two of its grid
        self.player_points = nn.Sequential(
            nn.Linear(JOINTS * values, d), nn.SiLU(), nn.Linear(d, d)
        )
        self.ball_points = nn.Sequential(
            nn.Linear(values, d), nn.SiLU(), nn.Linear(d, d)
        )

    def geometry(self, values: Tensor) -> Tensor:
        """[N,F,1+22P,V] of the points, see ``geometry.values``, to [N,F,1+P,D]."""
        players = values[:, :, 1:].unflatten(2, (-1, JOINTS)).flatten(-2)
        ball = self.ball_points(values[:, :, :1].flatten(-2))
        return torch.cat((ball[:, :, None], self.player_points(players)), 2)

    def _times(self, frames: int, objects: int, static: int) -> tuple[Tensor, Tensor]:
        """The rotary phase of every token, and the place of a frame within its grid."""
        cfg = self.cfg
        k = torch.arange(frames, device=self.kind.device)
        # As in ``temporal_phase``: seconds are not rounded before the frequencies.
        seconds = F.pad((k.double() / 30).repeat_interleave(objects), (0, static))
        phase = angles(
            seconds,
            cfg.width // cfg.heads,
            max_frequency=cfg.rope_max_rad_per_s,
            base=cfg.rope_base,
        ).float()
        place = (2 * (k % 2) - 1).float()
        if frames % 2:
            place[-1] = 0  # alone in its grid
        return phase, self.offset(place[:, None, None])

    def embed(self, state: Scene, who: Sequence[int]) -> Tensor:
        """[N,F(1+P)+P,D]: by frame the ball and the players, and then the static ones."""
        name = (
            self.kind[1]
            + self.side[[i // 2 for i in who]]
            + self.partner[[i % 2 for i in who]]
        )
        moving = torch.cat(
            (
                (self.ball_in(state.ball) + self.kind[0])[:, :, None],
                self.player_in(state.players) + name,
            ),
            2,
        )
        static = self.static_in(state.static) + name - self.kind[1] + self.kind[2]
        return torch.cat((moving.flatten(1, 2), static), 1)

    def normal(self, x: Tensor, time: Tensor) -> Tensor:
        """What the last linear layers read."""
        shift, scale = self.last(time).float()[:, None].chunk(2, -1)
        return rms_norm(x) * (1 + scale) + shift

    def velocity(self, x: Tensor, frames: int, objects: int) -> Scene:
        """From ``normal``."""
        moving = x[:, : frames * objects].unflatten(1, (frames, objects))
        return Scene(
            self.ball_out(moving[:, :, 0]).float(),
            self.player_out(moving[:, :, 1:]).float(),
            self.static_out(x[:, frames * objects :]).float(),
        )


def require_same_clip(state: Scene, video: Tensor, who: Sequence[int]) -> None:
    _, frames, players, _ = state.players.shape
    if players != len(who) or video.shape[0] != (frames + 1) // 2:
        raise ValueError("The state, the slots and the video are of different clips")


def event_heads(cfg: Common, events: ContactSettings) -> EventHeads:
    """After all shared weights, and from a seed of its own. ``manual_seed`` of torch
    itself would also change the dropout of the GPU."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(cfg.seed + 1)
        return EventHeads(cfg.width, events)


class SceneNetwork(Tokens):
    cfg: Config
    positions: Tensor

    def __init__(self, cfg: Config):
        super().__init__(cfg, VALUES)
        d, channels = cfg.width, cfg.features.channels
        self.change = nn.Linear(2 * channels, d)  # the drawing and what it changed
        self.layers = nn.ModuleList(
            Block(cfg, layer in cfg.redraw_layers) for layer in range(1, cfg.layers + 1)
        )
        self.last = zeros(nn.Linear(d, 2 * d))
        self.heads = None if cfg.events is None else event_heads(cfg, cfg.events)
        self.register_buffer(
            "positions", spatial_grid(channels, *cfg.features.grid), persistent=False
        )
        self.register_buffer(
            "drawn_positions", spatial_grid(d, *cfg.features.grid), persistent=False
        )

    def video(self, features: Tensor, *, recompute: bool = False) -> Video:
        """For every draw, prediction and step of this clip.

        With ``recompute``, here and in ``forward``, the backward pass computes what it
        needs again. It takes less memory and longer, and gives the same numbers.
        """
        if features.shape[1:] != (*self.cfg.features.grid, self.cfg.features.channels):
            raise ValueError("Expected the grids of the configured encoder")
        x = rms_norm(features.flatten(1, 2))
        x = x + self.positions.to(x.dtype)
        run = again if recompute else call
        return Video(features, tuple(run(layer.video.read, x) for layer in self.layers))

    def drawn(self, video: Video, redrawn: Tensor) -> Tensor:
        """What the layers read of one drawing, [G,cells,D]. Without the difference, the
        weights for it stay: they get zeros, and so do their gradients."""
        if redrawn.shape != video.features.shape:
            raise ValueError("Expected the grids of the same clip")

        def project(new: Tensor, old: Tensor) -> Tensor:
            change = new - old if self.cfg.difference else torch.zeros_like(new)
            both = torch.cat((new, change), -1).flatten(1, 2)
            x = rms_norm(self.change(both))
            return x + self.drawn_positions.to(x.dtype)

        result: Tensor = again(project, redrawn, video.features)
        return result

    def forward(
        self,
        state: Scene,  # N,F,3 and N,F,P,135 and N,P,11
        s: Tensor,  # N
        video: Video,
        slots: PlayerSlots,
        *,
        geometry: Tensor | None = None,
        redrawn: Mapping[int, Tensor] | None = None,
        undrawn: Sequence[int] = (),
        kept: Sequence[Kept] | None = None,
        recompute: bool = False,
    ) -> Prediction:
        """The velocity of every state, and the contacts in it if there are heads.

        ``geometry`` and ``redrawn`` (by draw, from ``drawn``) are the feedback, and
        ``undrawn`` are the draws that lack their drawing, see ``schedule.Kind``. With
        ``kept``, dropout and stochastic depth are on, and only then.
        """
        who = present(slots)
        require_same_clip(state, video.features, who)
        draws, frames, players, _ = state.players.shape
        objects = 1 + players
        x = self.embed(state, who)
        time = self.time(sinusoid(1000 * s, self.cfg.width))
        phase, query = self._times(frames, objects, players)
        query = query.expand(draws, -1, objects, -1)
        if geometry is not None:
            query = query + geometry
        redrawn = redrawn or {}
        table = None if kept is None else torch.tensor(kept, device=x.device)
        run = again if recompute else call
        for number, layer in enumerate(self.layers):
            # A residual that is left out is not computed: its weights get no gradient
            # at all, and not one of zero, see ``optimizer``.
            def reads(i: int, number: int = number) -> bool:
                return kept is None or bool(kept[i][number][1])

            read = {i: drawn for i, drawn in redrawn.items() if reads(i)}
            x = run(
                layer,
                x,
                time,
                phase,
                video.layers[number],
                query,
                read,
                None if table is None else table[:, number],
                any(map(reads, undrawn)),
            )
        events = None
        if self.heads is not None:
            events = self.heads(
                x[:, : frames * objects].unflatten(1, (frames, objects))
            )
        velocity = self.velocity(self.normal(x, time), frames, objects)
        return Prediction(velocity, events)
