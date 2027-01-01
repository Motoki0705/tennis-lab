"""What other features change inside the fixed network, from one and the same input.

The generation with the stored features is watched. What a few of its steps had asked the
network, and the features of its drawings, then stay as they are, and only the features of
the video change. So nothing here has the errors of an earlier step in it, and nothing
here is an accuracy.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from itertools import count
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import Tensor

from ..features.inputs import Row
from ..models.state import Scene
from ..models.transformer import PlayerSlots
from ..selfcorrect.network import SceneNetwork, from_grids
from ..selfcorrect.run import Parts
from ..selfcorrect.stored import LIMIT
from .measure import by_region
from .regions import Mask
from .schemes import AT_ONCE

STEPS = (1, 5, 9, 13)  # with the video alone, and with each of the three drawings
REGIONS = ("ball", "hands", "background")
# A token that a drawing has moved by less, relative to its length, is counted apart. It
# is what the rounding to BF16 may do, see ``selfcorrect.stored``.
STILL = LIMIT
VIDEO, DRAWING = "video", "drawing"


class Asked(NamedTuple):
    state: Scene
    s: Tensor
    geometry: Tensor | None


@dataclass
class Seen:
    asked: dict[int, Asked] = field(default_factory=dict)  # by step
    drawings: list[Tensor] = field(default_factory=list)  # their features, in turn


@contextmanager
def watched(network: SceneNetwork, parts: Parts) -> Iterator[tuple[Parts, Seen]]:
    """For one generation with the parts that this gives."""
    seen, steps = Seen(), count(1)

    def before(_: torch.nn.Module, args: Any, kwargs: Any) -> None:
        if (step := next(steps)) in STEPS:
            seen.asked[step] = Asked(args[0], args[1], kwargs["geometry"])

    def redraw(*args: Any) -> Tensor:
        seen.drawings.append(parts.redraw(*args))
        return seen.drawings[-1]

    hook = network.register_forward_pre_hook(before, with_kwargs=True)
    try:
        yield replace(parts, redraw=redraw), seen
    finally:
        hook.remove()


Key = tuple[str, int]  # what is read, and the number of the layer


class Answer(NamedTuple):
    queries: Tensor  # [G,2O,D]
    found: Tensor


def answers(
    network: SceneNetwork,
    asked: Asked,
    features: Tensor,
    picture: Tensor | None,
    slots: PlayerSlots,
    same: Mapping[Key, Answer] | None = None,
) -> tuple[dict[Key, Answer], dict[Key, Tensor]]:
    """What every attention to the video and to the drawing gives the moving tokens. The
    second part is what it gives to the queries of ``same``."""
    found: dict[Key, Answer] = {}

    def keep(key: Key) -> Callable[[torch.nn.Module, Any, Tensor], None]:
        def hook(_: torch.nn.Module, args: Any, answer: Tensor) -> None:
            found[key] = Answer(args[0], answer)

        return hook

    device = features.device
    with (
        ExitStack() as hooks,
        torch.no_grad(),
        torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"),
    ):
        video = network.video(features)
        drawn = None if picture is None else network.drawn(video, picture)
        for i, layer in enumerate(network.layers, 1):
            for name, module in ((VIDEO, layer.video), (DRAWING, layer.redrawn)):
                if module is not None:
                    hook = module.register_forward_hook(keep((name, i)))
                    hooks.callback(hook.remove)
        network(
            asked.state,
            asked.s,
            video,
            slots,
            geometry=asked.geometry,
            redrawn=None if drawn is None else {0: drawn},
        )
        hooks.close()
        again = {}
        for (name, i), answer in (same or {}).items():
            layer = network.layers[i - 1]
            if name == VIDEO:
                again[name, i] = layer.video(answer.queries, video.layers[i - 1])
            else:
                read = layer.redrawn.read(drawn)
                again[name, i] = layer.redrawn(answer.queries, read)
    return found, again


def by_token(found: Tensor, base: Tensor, frames: int) -> Row:
    """The relative L2 difference, of all tokens of a kind together and for the worst 5%
    of them."""
    objects = found.shape[1] // 2
    a, b = (
        from_grids(x[:, None].float(), frames, objects)[0].unflatten(0, (frames, -1))
        for x in (found, base)
    )
    wrong, size = (a - b).norm(dim=-1), b.norm(dim=-1)
    rows: Row = {}
    for name, mine in (("ball", slice(0, 1)), ("players", slice(1, None))):
        parts = wrong[:, mine], size[:, mine]
        values = parts[0].norm() / parts[1].norm(), (parts[0] / parts[1]).quantile(0.95)
        if not all(v.isfinite() for v in values):
            raise FloatingPointError("An attention gave nothing, or no number")
        rows[name] = dict(zip(("all", "p95"), map(float, values), strict=True))
    return rows


def of_attention(
    network: SceneNetwork,
    seen: Seen,
    features: Mapping[str, Tensor],
    base: str,
    drawing: tuple[int, ...],
    slots: PlayerSlots,
) -> Row:
    """For each of ``features`` but ``base``: by step, by what is read, and by layer.

    ``whole``: from the same state on, so it has all that the layers before have passed
    on. ``alone``: with the queries of ``base`` in every layer.
    """
    result: Row = {name: {} for name in features if name != base}
    for step, asked in seen.asked.items():
        before = [i for i, k in enumerate(drawing) if k == step - 1]
        picture = seen.drawings[before[0]] if before else None
        usual, _ = answers(network, asked, features[base], picture, slots)
        frames = asked.state.ball.shape[1]
        for name, rows in result.items():
            whole, alone = answers(
                network, asked, features[name], picture, slots, usual
            )
            if whole.keys() != usual.keys() or alone.keys() != usual.keys():
                raise ValueError("Other attentions were asked than before")
            its: Row = {VIDEO: {}, DRAWING: {}}
            rows[str(step)] = its
            for (kind, layer), answer in usual.items():
                its[kind][str(layer)] = dict(
                    whole=by_token(whole[kind, layer].found, answer.found, frames),
                    alone=by_token(alone[kind, layer], answer.found, frames),
                )
    return result


def of_change(
    found: Tensor, stored: Tensor, picture: Tensor, where: Mapping[str, Mask]
) -> Row:
    """``picture - found`` beside ``picture - stored``, which is what a drawing has
    changed: the relative error and the cosine, by region as in ``measure``.

    ``moved`` is the length of the change relative to that of the stored token. Those
    where it is below ``STILL`` are counted, and have no part in the other two. So no
    small number is needed under the fraction.
    """
    rows = []
    for parts in zip(
        *(x.split(AT_ONCE) for x in (found, stored, picture)), strict=True
    ):
        its, own, new = (x.float() for x in parts)
        right, mine = new - own, new - its
        size = right.norm(dim=-1)
        rows.append(
            torch.stack(
                (
                    size / own.norm(dim=-1),
                    (its - own).norm(dim=-1) / size,
                    (right * mine).sum(-1) / (size * mine.norm(dim=-1)),
                )
            )
        )
    moved, relative, cosine = torch.cat(rows, 1).cpu().numpy()
    still = moved < STILL
    if not all(np.isfinite(x[~still]).all() for x in (moved, relative, cosine)):
        raise FloatingPointError("A token of the video or a change has no length")
    used = {name: where[name] for name in REGIONS}
    result = by_region(dict(moved=moved), used)
    clear = by_region(
        dict(relative=relative, cosine=cosine),
        {name: mask & ~still for name, mask in used.items()},
    )
    return {
        name: row
        | {k: v for k, v in clear.get(name, {}).items() if k != "tokens"}
        | dict(still=int((used[name] & still).sum()))
        for name, row in result.items()
    }
