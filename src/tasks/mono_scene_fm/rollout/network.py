"""The scene transformer of E038: E035's, with another way to read its last estimate.

The points of that estimate enter every layer twice. They are added to the tokens of the
ball and the players through a gate, before anything else, and to the queries for the
video, as before. And they turn the queries and the keys
of half of the heads, see ``rope``, for the video and for a drawing alike. Nothing else
tells a patch its place.

A batch may hold scenes without an estimate. For these nothing is added and nothing turns,
so they are predicted as if they were alone.

Beside the velocity and the contacts, the last tokens give two log variances for every
point, see ``uncertainty``, and the state of every foot.

What only a drawing reaches has all its weights apart from the others, those of its gate
too, so an update without a drawing leaves them as they are.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..models.state import Scene
from ..models.transformer import PlayerSlots, sinusoid
from ..selfcorrect.network import (
    HEAD,
    JOINTS,
    SUBLAYERS,
    Attention,
    Events,
    Kept,
    SwiGLU,
    Tokens,
    again,
    call,
    enter,
    event_heads,
    from_grids,
    present,
    require_same_clip,
    rms_norm,
    to_grids,
    zeros,
)
from .config import Config
from .geometry import VALUES, History, of_heads
from .rope import (
    BOUND,
    GridAttention,
    Keys,
    Look,
    centres,
    frequencies,
    in_patches,
    phase,
)


class Prediction(NamedTuple):
    velocity: Scene
    events: Events
    # N,F,J,2: of the ball and then of the 22 joints of every player, before any limits.
    spread: Tensor
    feet: Tensor  # N,F,P,2,3: left and right, scores of in the air, still and sliding


class Video(NamedTuple):
    """The original video, as every layer reads it."""

    features: Tensor  # G,rows,columns,C
    layers: tuple[Keys, ...]


class Asked(NamedTuple):
    """What the queries of a batch have beside the tokens, the same in every layer."""

    query: Tensor  # N,F,O,D: the place of a frame in its grid, and the last estimate
    told: Tensor | None  # N,F,O,D: that estimate alone
    look: Look


class Block(nn.Module):
    def __init__(self, cfg: Config, redrawn: bool):
        super().__init__()
        d, channels = cfg.width, cfg.features.channels
        self.dropout = cfg.dropout
        self.told = nn.Parameter(torch.full((d,), cfg.geometry_gate))
        self.video = GridAttention(d, cfg.heads, channels)
        self.scene = Attention(d, cfg.heads, d)
        self.ffn = SwiGLU(d, cfg.ffn_width)
        self.modulate = zeros(nn.Linear(d, 3 * (len(SUBLAYERS) - 1) * d))
        self.redrawn = GridAttention(d, cfg.heads, d) if redrawn else None
        self.modulate_redrawn = zeros(nn.Linear(d, 3 * d)) if redrawn else None
        if self.modulate_redrawn is not None:
            with torch.no_grad():
                self.modulate_redrawn.bias[2 * d :] = cfg.visual_gate

    def compare(
        self, queries: Tensor, drawn: Tensor, patches: Tensor, at: Look
    ) -> Tensor:
        """One scene, [G,2O,D], at its own drawing [G,cells,D]."""
        assert self.redrawn is not None
        return self.redrawn.look(queries, self.redrawn.keys(drawn, patches), at)

    def forward(
        self,
        x: Tensor,  # N,FO+P,D: the ball and the players of every frame, the static ones
        time: Tensor,  # N,D
        turning: Tensor,  # of the time of every token
        video: Keys,
        asked: Asked,
        redrawn: Mapping[int, Tensor],  # by scene, only those that this layer reads
        patches: Tensor,
        kept: Tensor | None,  # N,4
    ) -> Tensor:
        _, frames, objects, _ = asked.query.shape

        def parts(layer: nn.Linear) -> Tensor:
            # In FP32: BF16 has no numbers between 1 and 1.0078.
            found: Tensor = layer(time).float().unflatten(-1, (-1, 3, 1, x.shape[-1]))
            return found

        def among(y: Tensor) -> Tensor:
            """The static tokens have no place in the video."""
            return F.pad(y, (0, 0, 0, x.shape[1] - y.shape[1]))

        def queries(x: Tensor, part: Tensor) -> Tensor:
            moving = x[:, : frames * objects].unflatten(1, (frames, objects))
            return to_grids(enter(moving, part[:, :, None]) + asked.query)

        def leave(y: Tensor, part: Tensor, name: str) -> Tensor:
            gate = part[:, 2]
            if kept is not None:
                y = F.dropout(y, self.dropout)
                gate = gate * kept[:, SUBLAYERS.index(name), None, None]
            return gate * y

        see, relate, think = parts(self.modulate).unbind(1)
        if asked.told is not None:
            x = x + among((self.told * asked.told).flatten(1, 2))
        q = queries(x, see)
        found = self.video.look(q.flatten(1, 2), video, asked.look.all()).view_as(q)
        x = x + leave(among(from_grids(found, frames, objects)), see, "video")
        if self.modulate_redrawn is not None and redrawn:
            part = parts(self.modulate_redrawn)[:, 0]
            q = queries(x, part)
            # A drawing is as large as the video, so its keys are not kept for the
            # gradient but computed again.
            read = {
                i: again(self.compare, q[:, i], drawn, patches, asked.look.of(i))
                for i, drawn in redrawn.items()
            }
            nothing = torch.zeros_like(q[:, 0])
            found = torch.stack([read.get(i, nothing) for i in range(q.shape[1])], 1)
            x = x + leave(among(from_grids(found, frames, objects)), part, "redrawn")
        elif self.modulate_redrawn is not None and kept is not None:
            # Whatever is dropped after this is the same with and without a drawing.
            F.dropout(torch.zeros_like(x), self.dropout)
        y = enter(x, relate)
        x = x + leave(self.scene(y, self.scene.read(y), turning), relate, "scene")
        return x + leave(self.ffn(enter(x, think)), think, "ffn")


class SceneNetwork(Tokens):
    cfg: Config
    omega: Tensor
    patches: Tensor

    def __init__(self, cfg: Config):
        super().__init__(cfg, VALUES)
        d, channels = cfg.width, cfg.features.channels
        self.change = nn.Linear(2 * channels, d)  # the drawing and what it changed
        self.layers = nn.ModuleList(
            Block(cfg, layer in cfg.redraw_layers) for layer in range(1, cfg.layers + 1)
        )
        self.last = zeros(nn.Linear(d, 2 * d))
        # Not quite equal at the start, and all of them so close to a variance of 1.
        self.ball_spread = nn.Linear(d, 2)
        self.player_spread = nn.Linear(d, 2 * JOINTS)
        for head in (self.ball_spread, self.player_spread):
            nn.init.normal_(head.weight, std=cfg.spread_init_std)
            nn.init.zeros_(head.bias)
        self.heads = event_heads(cfg, cfg.events)
        # As the heads for the contacts. No state is more likely than another at first.
        self.feet = nn.Sequential(
            nn.Linear(d, HEAD), nn.SiLU(), zeros(nn.Linear(HEAD, 2 * 3))
        )
        omega = frequencies(d // cfg.heads // 8, cfg.image_rope_base)
        self.register_buffer("omega", omega, persistent=False)
        self.register_buffer(
            "patches", phase(centres(cfg.features.grid), omega), persistent=False
        )

    def video(self, features: Tensor, *, recompute: bool = False) -> Video:
        """For every draw, prediction and step of this clip.

        With ``recompute``, here and in ``forward``, the backward pass computes what it
        needs again. It takes less memory and longer, and gives the same numbers.
        """
        if features.shape[1:] != (*self.cfg.features.grid, self.cfg.features.channels):
            raise ValueError("Expected the grids of the configured encoder")
        x = rms_norm(features.flatten(1, 2))
        run = again if recompute else call
        reads = [layer.video for layer in self.layers if isinstance(layer, Block)]
        return Video(features, tuple(run(v.keys, x, self.patches) for v in reads))

    def drawn(self, video: Video, redrawn: Tensor) -> Tensor:
        """What the layers read of one drawing, [G,cells,D]."""
        if redrawn.shape != video.features.shape:
            raise ValueError("Expected the grids of the same clip")

        def project(new: Tensor, old: Tensor) -> Tensor:
            both = torch.cat((new, new - old), -1).flatten(1, 2)
            return rms_norm(self.change(both))

        result: Tensor = again(project, redrawn, video.features)
        return result

    def asked(self, query: Tensor, history: History | None) -> Asked:
        """``query`` [N,F,O,D] is what all scenes have, also those without a history."""
        scenes, frames, objects, _ = query.shape
        shape = scenes, frames, objects, BOUND
        place = torch.zeros((*shape, 2), device=query.device)
        valid = torch.zeros(shape, dtype=torch.bool, device=query.device)
        told = None
        if history is not None:
            rows = torch.tensor(history.rows, device=query.device)
            own = self.geometry(history.values)
            told = own.new_zeros((scenes, *own.shape[1:])).index_copy(0, rows, own)
            uv, there = of_heads(history.points)
            place[rows] = in_patches(uv, self.cfg.features.grid)
            valid[rows] = there
            query = query + told
        return Asked(query, told, Look.at(place, valid, self.omega))

    def forward(
        self,
        state: Scene,  # N,F,3 and N,F,P,135 and N,P,11
        s: Tensor,  # N
        video: Video,
        slots: PlayerSlots,
        *,
        history: History | None = None,
        redrawn: Mapping[int, Tensor] | None = None,
        kept: Sequence[Kept] | None = None,
        recompute: bool = False,
    ) -> Prediction:
        """``history`` and ``redrawn`` (by scene, from ``drawn``) are what the scenes read
        of earlier estimates. With ``kept``, dropout and stochastic depth are on, and only
        then."""
        who = present(slots)
        require_same_clip(state, video.features, who)
        scenes, frames, players, _ = state.players.shape
        objects = 1 + players
        x = self.embed(state, who)
        time = self.time(sinusoid(1000 * s, self.cfg.width))
        turning, query = self._times(frames, objects, players)
        asked = self.asked(query.expand(scenes, -1, objects, -1), history)
        table = None if kept is None else torch.tensor(kept, device=x.device)
        run = again if recompute else call
        for number, layer in enumerate(self.layers):
            # A residual that is left out is not computed: its weights get no gradient
            # at all, and not one of zero, see ``selfcorrect.optimizer``.
            read = {
                i: drawn
                for i, drawn in (redrawn or {}).items()
                if kept is None or kept[i][number][SUBLAYERS.index("redrawn")]
            }
            x = run(
                layer,
                x,
                time,
                turning,
                video.layers[number],
                asked,
                read,
                self.patches,
                None if table is None else table[:, number],
            )
        tokens = x[:, : frames * objects].unflatten(1, (frames, objects))
        events: Events = self.heads(tokens)
        feet = self.feet(rms_norm(tokens[:, :, 1:])).unflatten(-1, (2, 3))
        x = self.normal(x, time)
        moving = x[:, : frames * objects].unflatten(1, (frames, objects))
        joints = self.player_spread(moving[:, :, 1:]).unflatten(-1, (JOINTS, 2))
        spread = torch.cat(
            (self.ball_spread(moving[:, :, :1]), joints.flatten(2, 3)), 2
        )
        velocity = self.velocity(x, frames, objects)
        return Prediction(velocity, events, spread.float(), feet.float())
