"""How hard every loss pulls at the weights that all losses share, beside the basic ones.

For one draw at a time and every loss by itself, before its weight and after its time:

    r = |grad L| / |grad L_base|        in all parameters of the layers of the network

with the same draw, steps and shares on both sides. L_base is the velocity, the projection
and the forward kinematics as they count in the training. The report has r by what a
prediction has begun with and by its step, and for whole draws. The rule of #5081 §3.4
makes the weight of the likelihood from the latter, see ``weight_of``. What the other
weights follow is not decided, so they only get their ratios.

A network without any training says little: its heads give their gradients to nothing below
them. So the measurement needs a checkpoint, and ``--fresh`` is for trying this alone.
Features are made from the videos once, and stay as BF16. Nothing is drawn, so the draws
are those of an update before the drawings.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json

from ..allmatch.data import AllMatch
from ..allmatch.inputs import AllMatchInputs, media
from ..features import encoders
from ..features.backbones import backbone
from ..features.inputs import Row
from ..models.feedback import LimbFK
from ..models.state import Statistics
from ..selfcorrect.gradients import choose, encode, grid_file, viewed
from ..selfcorrect.run import saved_statistics
from ..selfcorrect.timing import training_views
from ..selfcorrect.weights import NEEDS
from ..training.data import Example, statistics
from .config import NAME, Config, PlayerWeights, little, load
from .network import SceneNetwork
from .objective import Losses, Scored, losses
from .schedule import draws, flow_time, role, rolled
from .tables import Tables, open_files, with_soles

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


def measure(
    network: SceneNetwork,
    fk: LimbFK,
    stats: Statistics,
    views: Iterable[Example],
    tables: Tables,
    rng: torch.Generator,
    number: int,
    save: Any = lambda row: None,
) -> list[Row]:
    """All draws that an update of this ``number`` could have, each by itself and without
    dropout. The blocks are computed again for every gradient."""
    cfg = network.cfg
    if number > cfg.visual_after:
        raise ValueError("No draw of the measurement is drawn")
    rows = []
    for example in views:
        found = draws(cfg, f"gradients:{example.name}", rolled(cfg, number), 0.0)
        for draw in found:
            result = losses(
                network,
                fk,
                example,
                stats,
                [draw],
                rng,
                nothing_is_drawn,
                None,
                tables,
                key=None,
                recompute_from=0,
            )
            row = dict(name=example.name, frames=example.frames) | pulls(
                network, result
            )
            rows.append(row)
            save(row)
    return rows


def from_checkpoint(
    path: Path, cfg: Config, device: torch.device
) -> tuple[SceneNetwork, Statistics, Row]:
    """The live weights of a run of E038, and what its settings have otherwise."""
    saved: Row = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved["config"]["name"] != NAME:
        raise ValueError(f"{path}: not a checkpoint of {NAME}")
    network = SceneNetwork(cfg)
    network.load_state_dict(saved["model"], strict=True)
    here = cfg.record()
    other = {k: v for k, v in saved["config"].items() if here.get(k) != v}
    about = dict(
        checkpoint_sha256=file_sha256(path), step=saved["step"], other_settings=other
    )
    return network.to(device), saved_statistics(saved).to(device), about


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="has teacher/")
    parser.add_argument("--inputs", type=Path, help="if they are not under ROOT")
    parser.add_argument("--views", type=int, default=60)
    parser.add_argument("--frames", type=int, default=320, help="of the longest view")
    parser.add_argument("--list", action="store_true", help="the videos, and stop")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--fresh", action="store_true", help="only to try this")
    parser.add_argument("--number", type=int, help="of the update with such draws")
    parser.add_argument("--events", type=Path, help="the table of the contacts")
    parser.add_argument("--feet", type=Path, help="the table of the feet")
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--encoder", type=Path, help="has encoders/ and encoder-code/")
    parser.add_argument("--cache", type=Path, help="for the features")
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--cpu", action="store_true", help="a little network, to try this"
    )
    args = parser.parse_args()
    source = AllMatchInputs(args.inputs or args.root / "inputs", args.videos)
    rows = choose(source.rows, args.views, args.frames)
    if args.list:
        print("\n".join(media(row) for row in rows))
        return
    needed = "events", "feet", "cache", "output"
    if missing := [name for name in needed if getattr(args, name) is None]:
        parser.error(f"all but --list need {', '.join(missing)}")
    if (args.checkpoint is None) != args.fresh:
        parser.error("either --checkpoint or --fresh")
    device, cfg = torch.device("cpu"), load()
    if args.cpu:
        cfg = little(cfg)
    else:
        from ..scripts.flow import gpu_device

        device = gpu_device()
    number = cfg.visual_after if args.number is None else args.number
    fk = LimbFK(args.ckpt).to(device)
    tables = with_soles(open_files(cfg, args.events, args.feet, source.manifest_sha), args.ckpt, fk)
    tables.require(rows)
    data = AllMatch(args.root, source)
    if unread := [row for row in rows if not grid_file(args.cache, row).is_file()]:
        if args.videos is None or args.encoder is None:
            parser.error(f"{len(unread)} views need --videos and --encoder")
        encoder, _ = encoders.load(backbone("vjepab"), args.encoder)
        encoder = encoder.eval().requires_grad_(False).to(device)
        encode(unread, data, encoder, args.cache, device)
        del encoder
        torch.cuda.empty_cache()

    torch.manual_seed(cfg.seed)
    about: Row = dict(fresh=True)
    if args.fresh:
        network = SceneNetwork(cfg).to(device)
        stats = statistics(training_views(args.root)).to(device)
    else:
        network, stats, about = from_checkpoint(args.checkpoint, cfg, device)
    args.output.mkdir(parents=True)

    def save(row: Row) -> None:
        line = json.dumps(row, allow_nan=False)
        with (args.output / "rows.jsonl").open("a") as f:
            print(line, file=f)

    fast = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    with nullcontext() if args.cpu else sdpa_kernel(fast):
        found = measure(
            network,
            fk,
            stats,
            (x.example for x in viewed(rows, data, tables.contacts, args.cache)),
            tables,
            torch.Generator(device=device).manual_seed(cfg.seed),
            number,
            save,
        )
    report = about | dict(
        config=cfg.record(),
        feet_sha256=tables.feet.sha256,
        draws_of_update=number,
        likelihood=weight_of(found),
        table=table(found),
        peak_allocated=None if args.cpu else torch.cuda.max_memory_allocated(device),
    )
    save_json(report, args.output / "gradients.json")
    print(json.dumps(report["likelihood"], indent=1))


if __name__ == "__main__":
    main()
