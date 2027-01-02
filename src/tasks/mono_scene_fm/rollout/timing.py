"""How long an update of E038 takes, by what it draws, and how much memory it needs.

Labels, cameras, lengths and contacts are the real ones. The video features and the
drawings are random, because their values change no time: ``redraw`` is the time of a copy
here, and ``redraw/timing.py`` has that of the real drawing and its encoder. Nothing is
read from a disk while the clock runs, either.

    rows.jsonl     every update as soon as it has ended: its parts, the attention to the
                   original video within them, the peak of the memory and the gradient
    timing.json    the same rows, and what follows from them, after the last one

Two ways to compute that attention run side by side, see ``WAYS``. They give the same
values, so each of them can take the place of the other without another training.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from statistics import fmean, median
from types import MethodType
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.utils.io import save_json_atomic

from ..features.inputs import Row
from ..models.feedback import LimbFK
from ..models.state import Statistics
from ..models.transformer import rotate
from ..selfcorrect.contacts import EventTable
from ..selfcorrect.network import rms_norm
from ..selfcorrect.objective import RECOMPUTE_FROM, clip_of
from ..selfcorrect.order import steps
from ..selfcorrect.timing import (
    Clock,
    RandomGrids,
    middle,
    players_of,
    training_views,
)
from ..training.data import Example, statistics
from .config import Config, load
from .network import Block, SceneNetwork
from .objective import Losses, losses
from .rope import BOUND, GridAttention, Keys, Look
from .sampler import sample
from .schedule import Draw, Kind, of_update, scored
from .updater import BEHIND_A_DRAWING, Updater

PARTS = ("quiet", "redraw", "main", "last", "loss", "backward", "optimizer")
REPEATS = 4  # the first one of them also gets its memory
UPDATES = 24  # of every period
# In the order of the run: before the rollouts, halfway to all of them, with all of them,
# and with drawings.
PERIODS = (10_000, 30_000, 40_000, 45_000)
# An update with four draws of one kind, at a step in the middle.
CASES: dict[str, tuple[Kind, int, bool, bool]] = {
    "first": ("first", 1, False, False),
    "basic": ("basic", 9, False, False),
    "basic_with_history": ("basic", 9, True, False),
    "rollout": ("rollout", 8, False, False),
    "rollout_with_drawing": ("rollout", 8, False, True),
}
DRAWINGS: tuple[tuple[int, ...], ...] = ((), (1,), (4, 8, 12))  # of the sampler


class Twice(GridAttention):
    """The bound heads once with turned and once with plain keys, of the usual size. They
    are attended to twice, and no product has wider keys than values."""

    def keys(self, context: Tensor, patches: Tensor) -> Keys:
        key = rms_norm(self.split(self.key(context)))
        bound = key[:, :BOUND]
        turned = rotate(bound[..., : self.turning], patches)
        bound = torch.cat((turned, bound[..., self.turning :]), -1)
        return Keys(bound, key, self.split(self.value(context)))

    def look(self, x: Tensor, seen: Keys, at: Look) -> Tensor:
        q = rms_norm(self.split(self.query(x)))
        q = q * self.gain.to(q.dtype)
        turn, rest = q[:, :BOUND].split(
            (self.turning, q.shape[-1] - self.turning), dim=-1
        )
        turned = torch.cat((rotate(turn, at.phase), rest), -1)
        plain = F.scaled_dot_product_attention(q, seen.free, seen.value)
        there = F.scaled_dot_product_attention(
            turned, seen.bound, seen.value[:, :BOUND]
        )
        bound = torch.where(at.valid, there, plain[:, :BOUND])
        found = torch.cat((bound, plain[:, BOUND:]), 1)
        result: Tensor = self.out(found.transpose(1, 2).flatten(-2))
        return result


WAYS: dict[str, type[GridAttention]] = {"split": GridAttention, "twice": Twice}


class Spans:
    """The time of some parts within others, without waiting for the GPU before the end.

    ``video_keys`` and ``video_look`` are of the attention to the original video, forward,
    also where a backward pass computes them again.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.pairs: dict[str, list[list[Any]]] = defaultdict(list)
        self.handles: list[Any] = []  # of the hooks that the weights have for it

    def now(self) -> Any:
        if self.device.type != "cuda":
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def begin(self, name: str) -> None:
        self.pairs[name].append([self.now()])

    def end(self, name: str) -> None:
        self.pairs[name][-1].append(self.now())

    def around(self, name: str, run: Callable[..., Any], *args: object) -> Any:
        self.begin(name)
        try:
            return run(*args)
        finally:  # To compute again ends with an exception as soon as all is there.
            self.end(name)

    def seconds(self) -> dict[str, float]:
        """After the GPU has come to its end. Of more than one end the last one counts."""
        cuda = self.device.type == "cuda"
        found = {
            name: sum(
                p[0].elapsed_time(p[-1]) / 1000 if cuda else p[-1] - p[0] for p in pairs
            )
            for name, pairs in self.pairs.items()
        }
        self.pairs.clear()
        return found


def go(network: SceneNetwork, way: type[GridAttention], spans: Spans) -> None:
    """From now on the ``network`` attends this way, and ``spans`` has its times."""
    for handle in spans.handles:
        handle.remove()
    spans.handles.clear()
    for layer in network.layers:
        assert isinstance(layer, Block)
        for attention in (layer.video, layer.redrawn):
            if attention is not None:
                for name in ("keys", "look"):
                    method = MethodType(getattr(way, name), attention)
                    setattr(attention, name, method)
        watch(layer.video, spans)


def watch(attention: GridAttention, spans: Spans) -> None:
    """The backward pass of ``look`` is between the gradients of its result and of its
    queries. That of ``keys`` begins with the first gradient of its results, after all
    passes have used them, and ends with those of its two weights."""
    run_keys, run_look = attention.keys, attention.look

    def keys(context: Tensor, patches: Tensor) -> Keys:
        found: Keys = spans.around("video_keys", run_keys, context, patches)
        begun: list[bool] = []

        def begin(_: Tensor) -> None:
            if not begun:
                spans.begin("video_keys_backward")
                begun.append(True)

        for x in found:
            if x.requires_grad:
                x.register_hook(begin)
        return found

    def look(x: Tensor, seen: Keys, at: Look) -> Tensor:
        found: Tensor = spans.around("video_look", run_look, x, seen, at)
        if found.requires_grad and x.requires_grad:
            found.register_hook(lambda _: spans.begin("video_look_backward"))
            x.register_hook(lambda _: spans.end("video_look_backward"))
        return found

    for weight in (attention.key.weight, attention.value.weight):
        spans.handles.append(
            weight.register_hook(lambda _: spans.end("video_keys_backward"))
        )
    for name, function in (("keys", keys), ("look", look)):
        setattr(attention, name, function)


def plan_of(cfg: Config, case: str, draws: int) -> list[Draw]:
    full = ((1.0,) * 4,) * cfg.layers
    return [Draw(*CASES[case], (full, full))] * draws


def work(cfg: Config, frames: float, plan: Sequence[Draw]) -> list[float]:
    """What the time of an update is a sum of. All but the start grow with the length,
    and from some length on the blocks are computed again."""
    quiet = sum(d.history + (d.kind == "rollout") for d in plan)
    with_loss = sum(len(scored(d, cfg)) for d in plan)
    return [
        1.0,
        frames,
        frames * quiet,
        frames * with_loss,
        frames * with_loss * (frames >= RECOMPUTE_FROM),
        frames * any(len(scored(d, cfg)) == 2 for d in plan),
        frames * any(d.visual for d in plan),
        frames * sum(d.visual for d in plan),
    ]


class Trial:
    """A throwaway network that updates as in the run, in the part of it with drawings."""

    def __init__(
        self,
        cfg: Config,
        fk: LimbFK,
        stats: Statistics,
        events: EventTable,
        grids: RandomGrids,
        device: torch.device,
        save: Callable[[Row], None],
    ):
        torch.manual_seed(cfg.seed)
        self.cfg, self.grids, self.device, self.save = cfg, grids, device, save
        self.network = SceneNetwork(cfg).to(device)
        self.updater = Updater(
            self.network,
            fk,
            stats.to(device),
            torch.Generator(device=device).manual_seed(cfg.seed),
            grids,
            events,
            cfg.visual_after + cfg.visual_warmup_updates,
        )
        self.spans = Spans(device)
        self.rows: list[Row] = []

    def update(
        self, example: Example, plan: Sequence[Draw], way: str, **about: Any
    ) -> Row:
        """What does not fit into the memory is a result too."""
        go(self.network, WAYS[way], self.spans)
        row: Row = about | dict(
            way=way,
            name=example.name,
            frames=example.frames,
            players=players_of(example),
        )
        clock = Clock(self.device, PARTS)
        try:
            found = self.updater.step(
                self.grids.of(example),
                lambda: self.grids.nothing,
                plan=plan,
                mark=clock,
            )
        except torch.OutOfMemoryError as error:
            row["too_large"] = str(error)
        else:
            within = self.spans.seconds()
            row |= dict(
                kinds=found["kinds"],
                calls=found["calls"],
                seconds=found["seconds"],
                parts=clock.seconds(),
                to_video=within,
                to_video_seconds=sum(within.values()),
                other_seconds=found["seconds"] - sum(within.values()),
                grad_norm_before_clip=found["grad_norm_before_clip"],
                loss=found["train"]["total"],
                allocated_after=clock.memory,
                **{
                    k: found[k]
                    for k in ("peak_allocated", "peak_reserved")
                    if k in found
                },
            )
        if "too_large" in row:  # out of the exception, which keeps its tensors
            self.updater.optimizer.zero_grad()
            self.spans.pairs.clear()
            gc.collect()
            torch.cuda.empty_cache()
        self.rows.append(row)
        self.save(row)
        return row


def groups_of(cfg: Config, found: Losses) -> dict[str, Tensor]:
    """The loss of an update in parts, each as it counts."""
    flight = ("velocity", "dynamics", "bounce", "contact", "floor")
    sums: dict[str, Tensor] = {}
    for x in found.scored:
        t = x.terms
        pixels = t["projection_ball"] + t["projection_pelvis"]
        groups = dict(
            velocity=t["ball"] + t["pelvis"] + t["root"] + t["body"] + t["static"],
            projection=cfg.projection_weight * pixels,
            fk=cfg.fk_weight * t["fk"],
            likelihood=t["weighted_nll"],
            contacts=t["weighted_heatmap"] + t["weighted_tte"],
            hitter=t["weighted_hitter"],
            reach=t["weighted_reach"],
            flight=torch.stack([t[f"weighted_{name}"] for name in flight]).sum(),
        )
        draws = sum(y.weight for y in found.scored)
        for name, value in groups.items():
            sums[name] = sums.get(name, 0) + x.weight * value / draws
    return sums


def part_of(name: str) -> str:
    """Which part of the network a parameter belongs to."""
    parts = name.split(".")
    if parts[0] in ("ball_out", "player_out", "static_out"):
        return "velocity_heads"
    if parts[0] in ("ball_spread", "player_spread"):
        return "variance_heads"
    if parts[0] == "heads":
        return "contact_heads"
    return "body" if BEHIND_A_DRAWING.isdisjoint(parts) else "drawing"


def gradients_by_loss(
    trial: Trial, fk: LimbFK, example: Example, case: str, events: EventTable
) -> Row:
    """The norm of the gradient of every part of the loss, before the clip, in every part
    of the network, for one draw without dropout.

    The network here has made some updates from random features. So this tells which parts
    are connected, and how to measure the rest after a training, and no weight of a loss.
    """
    cfg, updater = trial.cfg, trial.updater
    example = trial.grids.of(example)
    found = losses(
        trial.network,
        fk,
        example,
        updater.stats,
        plan_of(cfg, case, 1),
        torch.Generator(device=trial.device).manual_seed(cfg.seed),
        trial.grids,
        trial.grids.nothing,
        events.of(example),
        key=None,
    )
    names, weights = zip(*trial.network.named_parameters(), strict=True)
    rows = {}
    for group, value in groups_of(cfg, found).items():
        squares: dict[str, float] = defaultdict(float)
        if value.requires_grad:
            grads = torch.autograd.grad(
                value, weights, retain_graph=True, allow_unused=True
            )
            for name, grad in zip(names, grads, strict=True):
                if grad is not None:
                    squares[part_of(name)] += float(grad.double().square().sum())
        rows[group] = dict(
            value=float(value.detach()), norm={k: v**0.5 for k, v in squares.items()}
        )
    return dict(case=case, name=example.name, total=float(found.total.detach())) | rows


def fitted(cfg: Config, rows: Sequence[Row], plans: Sequence[Sequence[Draw]]) -> Row:
    """Seconds by ``work``: the numbers to multiply it with, and how far the updates are
    from that, as a share of their time."""
    chosen = [(r, p) for r, p in zip(rows, plans, strict=True) if "seconds" in r]
    x = np.array([work(cfg, r["frames"], p) for r, p in chosen])
    size = np.where(x.any(0), np.abs(x).max(0), 1.0)
    found = {}
    for name in ("seconds", "to_video_seconds"):
        y = np.array([r[name] for r, _ in chosen])
        factors = np.linalg.lstsq(x / size, y, rcond=None)[0] / size
        found[name] = dict(
            factors=factors.tolist(),
            median_error=float(np.median(np.abs(x @ factors / y - 1))),
        )
    return found


def over_the_run(cfg: Config, fit: Row, lengths: Sequence[int]) -> Row:
    """Mean seconds of an update in every quarter of interest, and hours of them all. The
    lengths are those of the views in the order of the run."""
    order = list(islice(steps(cfg, len(lengths), 0, of_update), cfg.total))
    x = np.array([work(cfg, lengths[step.view], step.draws) for step in order])
    rise, full = cfg.rollout_rise
    spans = {
        "before the rollouts": (0, rise),
        "while they rise": (rise, full),
        "with drawings": (cfg.visual_after, cfg.total),
        "all": (0, cfg.total),
    }
    return {
        name: {
            key: float((x[a:b] @ np.array(fit[key]["factors"])).mean()) for key in fit
        }
        | dict(updates=b - a)
        for name, (a, b) in spans.items()
    }


def time_sampler(
    trial: Trial, fk: LimbFK, views: Sequence[Example], stats: Statistics
) -> Iterator[Row]:
    """Sixteen steps, twice for each view and set of drawings. The second one counts."""
    device, cuda = trial.device, trial.device.type == "cuda"
    for view in views:
        clip = clip_of(trial.grids.of(view), stats, device)
        for drawing in DRAWINGS:
            taken = []
            for _ in range(2):
                if cuda:
                    torch.cuda.reset_peak_memory_stats(device)
                    torch.cuda.synchronize(device)
                start = time.monotonic()
                result = sample(
                    trial.network,
                    fk,
                    clip,
                    view.frames,
                    0,
                    drawing=drawing,
                    starts=(),
                    redraw=trial.grids,
                    film=lambda: trial.grids.nothing,
                )
                taken.append(time.monotonic() - start)
            yield dict(
                name=view.name,
                frames=view.frames,
                drawing=drawing,
                seconds=taken[-1],
                calls=result.calls,
                peak_allocated=torch.cuda.max_memory_allocated() if cuda else None,
            )
    trial.spans.seconds()


def time_updates(
    views: Sequence[Example],
    fk: LimbFK,
    events: EventTable,
    device: torch.device,
    cfg: Config,
    stats: Statistics,
    *,
    updates: int = UPDATES,
    repeats: int = REPEATS,
    save: Callable[[Row], None] = lambda row: None,
) -> Row:
    """``views`` are those of the training, without the mirrored ones."""
    fk = fk.to(device)
    # 1,140 times with four players take more than the longest view, 1,178 with two.
    largest = max(views, key=lambda e: e.frames * (1 + players_of(e)))
    lengths = [e.frames for e in views]
    grids = RandomGrids(cfg, max(lengths), device)
    trial = Trial(cfg, fk, stats, events, grids, device, save)
    plans: list[Sequence[Draw]] = []

    def update(view: Example, plan: Sequence[Draw], way: str, **about: Any) -> None:
        trial.update(view, plan, way, **about)
        plans.append(plan)

    # The very first update also sets up the GPU, so nothing counts it.
    update(middle(views), plan_of(cfg, "rollout", 1), "split", item="warmup")
    for size, view in (("middle", middle(views)), ("largest", largest)):
        for case in CASES:
            plan = plan_of(cfg, case, cfg.draws)
            for repeat in range(repeats):
                for way in WAYS:
                    update(
                        view,
                        plan,
                        way,
                        item="case",
                        case=case,
                        size=size,
                        repeat=repeat,
                    )
    for number in PERIODS:
        first = min(number, cfg.total - updates)
        order = steps(cfg, len(views), first, of_update)
        for step in islice(order, updates):
            about = dict(item="period", period=number, number=step.done + 1)
            update(views[step.view], step.draws, "split", **about)
    counted = [
        (r, p)
        for r, p in zip(trial.rows, plans, strict=True)
        if r["way"] == "split" and r["item"] != "warmup" and r.get("repeat") != 0
    ]
    fit = fitted(cfg, [r for r, _ in counted], [p for _, p in counted])
    gradients = [
        gradients_by_loss(trial, fk, middle(views), case, events) for case in CASES
    ]
    sampler = list(time_sampler(trial, fk, [middle(views), largest], stats.to(device)))
    return dict(
        config=cfg.record(),
        views=2 * len(views),
        mean_frames=fmean(lengths),
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        parameters=sum(p.numel() for p in trial.network.parameters()),
        cases=by_case(trial.rows),
        ways=side_by_side(trial.rows),
        fit=fit,
        run=over_the_run(cfg, fit, lengths),
        gradients=gradients,
        sampler=sampler,
        rows=trial.rows,
    )


def by_case(rows: Sequence[Row]) -> list[Row]:
    """The median of every case after its first time, and the highest peak of all."""
    groups: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for r in rows:
        if r["item"] == "case":
            groups[r["size"], r["case"], r["way"]].append(r)
    found = []
    for (size, case, way), every in groups.items():
        row: Row = dict(size=size, case=case, way=way, frames=every[0]["frames"])
        whole = [r for r in every if "seconds" in r]
        timed = [r for r in whole if r["repeat"]] or whole
        if timed:
            for key in ("seconds", "to_video_seconds", "other_seconds"):
                row[key] = median(r[key] for r in timed)
            row["parts"] = {p: median(r["parts"][p] for r in timed) for p in PARTS}
            row["grad_norm_before_clip"] = median(
                r["grad_norm_before_clip"] for r in timed
            )
            row["calls"] = timed[0]["calls"]
            for key in ("peak_allocated", "peak_reserved"):
                row[key] = max((r[key] for r in whole if key in r), default=None)
        row["too_large"] = len(every) - len(whole)
        found.append(row)
    return found


def side_by_side(rows: Sequence[Row]) -> list[Row]:
    """``twice`` over ``split``: the time and the peak of the same update."""
    cases = {(r["size"], r["case"], r["way"]): r for r in by_case(rows)}
    found = []
    for (size, case, way), split in cases.items():
        twice = cases[size, case, "twice"]
        if way == "split" and "seconds" in split and "seconds" in twice:
            row: Row = dict(size=size, case=case)
            for key in ("seconds", "to_video_seconds", "peak_allocated"):
                if split[key]:
                    row[key] = twice[key] / split[key]
            found.append(row)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("allmatch", "events", "checkpoints", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--longest", type=int, help="only views up to so many frames")
    parser.add_argument("--updates", type=int, default=UPDATES, help="of every period")
    parser.add_argument("--repeats", type=int, default=REPEATS, help="of every case")
    parser.add_argument(
        "--cpu", action="store_true", help="to try this, not to time it"
    )
    args = parser.parse_args()
    from ..allmatch.data import AllMatch
    from ..scripts.flow import gpu_device

    device = torch.device("cpu") if args.cpu else gpu_device()
    cfg = load()
    source = AllMatch(args.allmatch).source
    events = EventTable(args.events, cfg.events.table_sha256, source.manifest_sha)
    views = training_views(args.allmatch)
    stats = statistics(views)
    if args.longest is not None:
        views = [e for e in views if e.frames <= args.longest]
    args.output.mkdir(parents=True)

    def save(row: Row) -> None:
        line = json.dumps(row, allow_nan=False)
        with (args.output / "rows.jsonl").open("a") as f:
            print(line, file=f)
        print(line, flush=True)

    # As in training: never the plain attention, which would keep every weight of it.
    fast = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    with nullcontext() if args.cpu else sdpa_kernel(fast):
        found = time_updates(
            views,
            LimbFK(args.checkpoints),
            events,
            device,
            cfg,
            stats,
            updates=args.updates,
            repeats=args.repeats,
            save=save,
        )
    save_json_atomic(found, args.output / "timing.json")
    shown = ("cases", "ways", "run", "gradients", "sampler")
    print(json.dumps({k: found[k] for k in shown}, indent=1), flush=True)


if __name__ == "__main__":
    main()
