"""How hard every loss pulls at the weights that all losses share, beside the basic ones.

For one draw at a time and every loss by itself, before its weight and after its time:

    r = |grad L| / |grad L_base|        in all parameters of the layers of the network

with the same draw, steps and shares on both sides. L_base is the velocity, the projection
and the forward kinematics as they count in the training. ``table`` has r by what a
prediction has begun with and by its step, and ``weights`` makes the weights of the losses
from r of whole draws. ``job.gradients`` measures the pilot.

A network without any training says little: its heads give their gradients to nothing below
them.
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import file_sha256

from ..features.inputs import Row
from ..models.feedback import LimbFK
from ..models.state import Statistics
from ..selfcorrect.run import averaged
from ..selfcorrect.weights import NEEDS
from ..training.data import Example
from .calibration import Calibration
from .config import Config, PlayerWeights
from .network import SceneNetwork
from .objective import Losses, Redraw, Scored, losses
from .schedule import Draw, draws, flow_time, role
from .tables import Tables
from .terms import View

# Losses that count the flow time, so that they are measured with it.
TIMED = {"reach", "velocity", "dynamics", "bounce", "contact", "floor"} | {
    f"player_{name}" for name in PlayerWeights.model_fields
}
# The rule for the likelihood: its usual share of the basic losses, and the most of it.
USUAL, MOST = 0.05, 0.30


def nothing_is_drawn(*_: object, **__: object) -> Tensor:
    raise RuntimeError("No draw of the measurement is drawn")


def base_of(cfg: Config, terms: dict[str, Tensor]) -> Tensor:
    """What the training has without any of the other losses."""
    velocity = torch.stack(
        [terms[k] for k in ("ball", "pelvis", "root", "body", "static")]
    ).sum()
    pixels = terms["projection_ball"] + terms["projection_pelvis"]
    return velocity + cfg.projection_weight * pixels + cfg.fk_weight * terms["fk"]


def losses_of(cfg: Config, x: Scored, counts: dict[str, float]) -> dict[str, Tensor]:
    """Every other loss that has targets here, before its weight."""
    there = {name for name, needs in NEEDS.items() if any(counts[k] > 0 for k in needs)}
    # The losses that E038 has of its own say so themselves, see ``terms.counted``.
    for name in x.terms:
        if (number := x.terms.get(f"{name}_targets")) is not None:
            (there.add if number > 0 else there.discard)(name)
    time = flow_time(x.step, cfg)
    return {
        name: loss * (time if name in TIMED else 1.0)
        for name, loss in x.terms.items()
        if name in there
    }


def pulls(network: SceneNetwork, found: Losses) -> Row:
    """Of an update with one draw. ``norm`` is that of the whole draw, with its shares.
    The heads of the velocity are beside it and not in it."""
    cfg, every = network.cfg, found.scored
    if any(x.draw is not every[0].draw for x in every):
        raise ValueError("Expected the losses of one draw")
    shared = list(network.layers.parameters())
    outputs = network.ball_out, network.player_out, network.static_out
    learned = [*shared, *(p for part in outputs for p in part.parameters())]

    def measured(values: Sequence[Tensor]) -> Row:
        total: list[Tensor | None] = [None] * len(shared)
        norms, heads = [], []
        for x, value in zip(every, values, strict=True):
            grads: Sequence[Tensor | None] = [None] * len(learned)
            if value.requires_grad:
                grads = torch.autograd.grad(
                    value, learned, retain_graph=True, allow_unused=True
                )
            heads.append(norm_of(grads[len(shared) :]))
            grads = grads[: len(shared)]
            norms.append(norm_of(grads))
            for i, grad in enumerate(grads):
                if grad is not None:
                    part, before = x.weight * grad, total[i]
                    total[i] = part if before is None else before + part
        return dict(
            loss=[float(v.detach()) for v in values],
            norm_by_step=norms,
            norm=norm_of(total),
            velocity_heads_by_step=heads,
        )

    others = [losses_of(cfg, x, found.counts) for x in every]
    draw = every[0].draw
    return dict(
        kind=draw.kind,
        step=draw.step,
        steps=[x.step for x in every],
        roles=[role(x.draw, x.step) for x in every],
        base=measured([base_of(cfg, x.terms) for x in every]),
        terms={name: measured([x[name] for x in others]) for name in others[0]},
        counts=found.counts,
        targets=[
            {k: float(v) for k, v in x.terms.items() if k.endswith("_targets")}
            for x in every
        ],
    )


def norm_of(grads: Sequence[Tensor | None]) -> float:
    there = [x for x in grads if x is not None]
    if not there:
        return 0.0
    return float(torch.stack(torch._foreach_norm(there)).double().norm())


def usable(pairs: Iterable[tuple[float, float]]) -> tuple[list[float], int]:
    """Ratios of (a loss, the basic ones), and how many have none: the basic gradient is
    zero there, or one of the two is not finite."""
    found, left_out = [], 0
    for own, base in pairs:
        if math.isfinite(own) and math.isfinite(base) and base > 0:
            found.append(own / base)
        else:
            left_out += 1
    return found, left_out


def percentiles(ratios: Sequence[float]) -> Row:
    if not ratios:
        return dict(p50=None, p95=None)
    return dict(
        p50=float(np.quantile(ratios, 0.5)), p95=float(np.quantile(ratios, 0.95))
    )


def weight_of(rows: Sequence[Row], name: str = "nll") -> Row:
    """min(0.05 / P50, 0.30 / P95) of the ratios of whole draws."""
    here = [r for r in rows if name in r["terms"]]
    ratios, left_out = usable(
        (r["terms"][name]["norm"], r["base"]["norm"]) for r in here
    )
    found: Row = dict(
        draws=len(rows),
        without_targets=len(rows) - len(here),
        left_out=left_out,
        used=len(ratios),
        **percentiles(ratios),
    )
    if not ratios or found["p50"] <= 0:
        return found | dict(weight=None, reason="no positive median of the ratios")
    usual, most = USUAL / found["p50"], MOST / found["p95"]
    return found | dict(
        weight=min(usual, most), by_median=usual, by_high=most, capped=most < usual
    )


def table(rows: Sequence[Row]) -> list[Row]:
    """By what a prediction has begun with, its step and the loss. One row for all steps
    together comes first."""
    pairs: dict[tuple[str, int | None, str], list[tuple[float, float]]] = defaultdict(
        list
    )
    for r in rows:
        for i, (name, step) in enumerate(zip(r["roles"], r["steps"], strict=True)):
            for term, found in r["terms"].items():
                pair = found["norm_by_step"][i], r["base"]["norm_by_step"][i]
                pairs[name, None, term].append(pair)
                pairs[name, step, term].append(pair)
    result = []
    for key in sorted(pairs, key=lambda k: (k[2], k[0], k[1] or 0)):
        ratios, left_out = usable(pairs[key])
        result.append(
            dict(begun=key[0], step=key[1], loss=key[2], used=len(ratios))
            | dict(left_out=left_out)
            | percentiles(ratios)
        )
    return result


class Look(NamedTuple):
    """Which draws of a view are measured. All looks have the same steps and noise."""

    rollout: float  # how much there is of their share at the end of the run
    drawn: bool  # only the rollouts, and each of them with its drawing
    every: int  # of so many views one
    last: bool  # only with the last weights


# The first one has the mix that the run ends its rise with, and gives the weights. The
# others are for comparison. The layers behind a drawing have not learned anything here.
RUN = "run"
LOOKS = {
    RUN: Look(1.0, False, 1, True),
    # Has this been the same earlier in the training? With some of the same draws.
    "settled": Look(1.0, False, 2, False),
    "basic": Look(0.0, False, 2, True),
    "drawn": Look(1.0, True, 2, True),
}


def chosen(cfg: Config, name: str, look: Look) -> list[Draw]:
    share = look.rollout * cfg.rollout
    found: list[Draw] = draws(cfg, f"gradients:{name}", share, float(look.drawn))
    return [d for d in found if d.visual] if look.drawn else found


def measure(
    network: SceneNetwork,
    fk: LimbFK,
    stats: Statistics,
    views: Iterable[tuple[Example, Tensor | None]],
    tables: Tables,
    look: Look,
    redraw: Redraw,
    save: Callable[[Row], None],
    calibration: Calibration,
) -> list[Row]:
    """Every draw by itself and without dropout. ``views`` have the frames of their video
    if something is drawn. The blocks are computed again for every gradient."""
    cfg = network.cfg
    device = next(network.parameters()).device
    rng = torch.Generator(device=device).manual_seed(cfg.seed)
    rows = []
    for example, frames in views:
        view = View.of(cfg, fk, tables, example, stats, device)
        for draw in chosen(cfg, example.name, look):
            start = time.monotonic()
            found = losses(
                network,
                fk,
                example,
                stats,
                [draw],
                rng,
                redraw,
                frames,
                tables,
                key=None,
                recompute_from=0,
            )
            row = dict(name=example.name, frames=example.frames) | pulls(network, found)
            row["seconds"] = time.monotonic() - start
            rows.append(row)
            save(row)
            for x in found.scored:
                calibration.add(view, x)
    return rows


def at_the_start(
    cfg: Config,
    fk: LimbFK,
    stats: Statistics,
    views: Iterable[Example],
    tables: Tables,
    device: torch.device,
) -> dict[str, float]:
    """The mean of every loss, with its flow time and before its weight, of the network
    that the run begins with, over the draws that it begins with."""
    torch.manual_seed(cfg.seed)
    network = SceneNetwork(cfg).to(device)
    rng = torch.Generator(device=device).manual_seed(cfg.seed)
    total: Counter[str] = Counter()
    number = 0
    for example in views:
        plan = chosen(cfg, example.name, LOOKS["basic"])
        with torch.no_grad():
            found = losses(
                network,
                fk,
                example,
                stats,
                plan,
                rng,
                nothing_is_drawn,
                None,
                tables,
                key=None,
            )
        number += len(found.scored)
        for x in found.scored:
            its = losses_of(cfg, x, found.counts) | dict(base=base_of(cfg, x.terms))
            total.update({k: float(v) for k, v in its.items()})
    return {k: v / number for k, v in total.items()}


def from_checkpoint(
    path: Path, cfg: Config, identity: Row, device: torch.device, step: int
) -> tuple[SceneNetwork, Statistics, Row]:
    """The averaged weights of a training with these settings and data."""
    decay = cfg.scored_ema
    network, stats, saved = averaged(
        SceneNetwork(cfg), path, cfg, identity, device, decay, step
    )
    about = dict(
        step=step,
        averaged_weights=f"ema {decay}",
        checkpoint_sha256=file_sha256(path),
        training_commit=saved["commit"],
    )
    return network.requires_grad_(True), stats, about
