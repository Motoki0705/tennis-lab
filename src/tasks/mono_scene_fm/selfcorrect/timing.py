"""How long an update takes, part by part, and how much memory the largest view needs.

A stage of the first job on the GPU, see ``scripts/meiji/e035_timing.sh``. Labels, cameras
and lengths are the real ones. The video features are random, because their values change
nothing here. So is the drawing, unless ``time_network`` gets a renderer: ``redraw`` is
the time of a copy, and ``redraw/timing.py`` has that of the real one.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import fmean, median
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch._dynamo import lookup_backend
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.utils.io import save_json_atomic

from ..allmatch.data import AllMatch
from ..features.inputs import Row
from ..models.feedback import LimbFK
from ..models.state import Statistics
from ..models.transformer import PlayerSlots
from ..redraw.marks import Marks
from ..training.data import Example, statistics
from ..training.runner import order_at
from .config import Common, Config, load
from .geometry import Camera, PhysicalScene
from .network import SceneNetwork
from .objective import Redraw, clip_of
from .sampler import sample
from .schedule import (
    Draw,
    Kind,
    drawing_steps,
    drawn_kind,
    draws,
    draws_a_picture,
    last_drawing,
)
from .updater import Updater

UPDATES = 60  # in the order of the run, once as it is and once compiled
REPEATS = 3
COMPILER = "inductor"  # that of torch.compile
PARTS = ("first", "history", "redraw", "second", "loss", "backward", "optimizer")
WORST: tuple[Kind, ...] = ("redrawn",) * 4
# The mean update has 1 draw alone, 2.4 with the projection and 0.6 with a drawing.
USUAL: tuple[Kind, ...] = ("alone", "projected", "projected", "redrawn")
Planned = tuple[Example, list[Draw]]


class Clock:
    """The time and the memory at every mark, without waiting for the GPU before the end."""

    def __init__(self, device: torch.device, parts: Sequence[str] = PARTS):
        self.device, self.parts = device, parts
        self.marks: list[tuple[str, Any]] = []
        self.memory: dict[str, int] = {}
        self("start")

    def __call__(self, part: str) -> None:
        if self.device.type != "cuda":
            self.marks.append((part, time.perf_counter()))
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.marks.append((part, event))
        self.memory[part] = torch.cuda.memory_allocated(self.device)

    def seconds(self) -> dict[str, float]:
        """An update without feedback has no history, no drawing and no second part."""
        found = dict.fromkeys(self.parts, 0.0)
        if self.device.type == "cuda":
            self.marks[-1][1].synchronize()
        for (_, begin), (part, end) in zip(self.marks, self.marks[1:], strict=False):
            cuda = self.device.type == "cuda"
            found[part] += begin.elapsed_time(end) / 1000 if cuda else end - begin
        return found


class RandomGrids:
    """Features and drawings of any length from one storage, as large as the longest."""

    def __init__(self, cfg: Common, frames: int, device: torch.device):
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        shape = cfg.features.shape(frames)
        rng = torch.Generator(device=device).manual_seed(cfg.seed)
        self.video, self.drawing = (
            torch.randn(shape, generator=rng, device=device, dtype=dtype)
            for _ in range(2)
        )
        self.nothing = torch.zeros(1, dtype=torch.uint8, device=device)

    def of(self, example: Example) -> Example:
        return replace(example, features=self.video[: (example.frames + 1) // 2])

    def __call__(
        self,
        scene: PhysicalScene,
        camera: Camera,
        frames: Tensor,
        slots: PlayerSlots,
        marks: Marks | None = None,
    ) -> Tensor:
        return self.drawing[: (len(scene.ball) + 1) // 2].clone()


def compile_blocks(network: SceneNetwork, compiler: str) -> Row:
    """Compile what every state passes. The row counts the graphs from then on.

    All layers share the graphs. More than the limit is an error and not a silent return
    to the plain code.
    """
    found: Row = dict(graphs=0, seconds=0.0)
    backend = lookup_backend(compiler)

    def count(module: torch.fx.GraphModule, inputs: list[Tensor]) -> Callable[..., Any]:
        start = time.perf_counter()
        result: Callable[..., Any] = backend(module, inputs)
        found["graphs"] += 1
        found["seconds"] += time.perf_counter() - start
        return result

    for layer in network.layers:
        for owner, name in (
            (layer, "see"),
            (layer, "relate"),
            (layer, "think"),
            (layer.video, "read"),
        ):
            compiled = torch.compile(
                getattr(owner, name),
                backend=count,
                dynamic=True,
                fullgraph=True,
                recompile_limit=64,
            )
            setattr(owner, name, compiled)
    return found


class Trial:
    """A throwaway network that updates as in the run."""

    def __init__(
        self,
        cfg: Config,
        fk: LimbFK,
        stats: Statistics,
        grids: RandomGrids,
        redraw: Redraw | None,
        film: Callable[[Example], Tensor] | None,
        device: torch.device,
        compiler: str | None = None,
    ):
        # Only the warmup is used, so the number of updates does not matter here.
        cfg = cfg.model_copy(update=dict(updates=cfg.warmup_updates + 1))
        torch.manual_seed(cfg.seed)
        self.network = SceneNetwork(cfg).to(device)
        self.compiled = compile_blocks(self.network, compiler) if compiler else None
        self.grids, self.film, self.device = grids, film, device
        self.updater = Updater(
            self.network,
            fk,
            stats.to(device),
            torch.Generator(device=device).manual_seed(cfg.seed),
            redraw or grids,
        )

    def update(self, example: Example, plan: list[Draw]) -> Row:
        def frames() -> Tensor:
            return self.grids.nothing if self.film is None else self.film(example)

        graphs = self.compiled["graphs"] if self.compiled else 0
        clock = Clock(self.device)
        row = self.updater.step(self.grids.of(example), frames, plan=plan, mark=clock)
        found: Row = dict(
            name=example.name,
            frames=example.frames,
            players=players_of(example),
            kinds=[d.kind for d in plan],
            seconds=row["seconds"],
            parts=clock.seconds(),
            allocated_after=clock.memory,
            **{k: row[k] for k in ("peak_allocated", "peak_reserved") if k in row},
        )
        if self.compiled:
            found["new_graphs"] = self.compiled["graphs"] - graphs
        return found


def players_of(example: Example) -> int:
    return sum(example.player_slots or (True,) * 4)


def plan_of(cfg: Config, kinds: Sequence[Kind], s: float = 0.6) -> list[Draw]:
    """At a time after a first drawing, so that a projected draw looks back for it."""
    full = ((1.0,) * 4,) * cfg.layers
    kinds = [drawn_kind(cfg) if k == "redrawn" else k for k in kinds]
    return [Draw(0.0 if k == "alone" else s, k, full, full) for k in kinds]


def work(cfg: Config, frames: float, plan: Sequence[Draw]) -> list[float]:
    """What the time of an update is a sum of. All but the start grow with the length."""
    looks_back = [
        d.kind == "projected" and last_drawing(d.s, cfg) is not None for d in plan
    ]
    return [
        1.0,
        frames,
        frames * sum(d.kind != "alone" for d in plan),
        frames * sum(looks_back),
        frames * draws_a_picture(plan),
        frames * sum(d.kind == "redrawn" for d in plan),
    ]


def over_the_run(
    cfg: Config, planned: Sequence[Planned], rows: Sequence[Row], lengths: Sequence[int]
) -> dict[str, float]:
    """Mean seconds of an update and of its parts, for all views and many draws.

    A few updates are neither of the mean length nor of the mean number of drawings, so
    their times are fitted by ``work``.
    """
    x = np.array([work(cfg, view.frames, plan) for view, plan in planned])
    many = [draws(cfg, f"update:{n}") for n in range(20_000)]
    mean = np.mean([work(cfg, fmean(lengths), plan) for plan in many], 0)
    found = {}
    for part in ("seconds", *PARTS):
        y = [r["seconds"] if part == "seconds" else r["parts"][part] for r in rows]
        found[part] = float(mean @ np.linalg.lstsq(x, np.array(y), rcond=None)[0])
    return found


def peaks(rows: Sequence[Row]) -> Row:
    keys = ("peak_allocated", "peak_reserved")
    return {k: max((r[k] for r in rows if k in r), default=None) for k in keys}


def time_network(
    views: Sequence[Example],
    fk: LimbFK,
    device: torch.device,
    *,
    cfg: Config | None = None,
    redraw: Redraw | None = None,
    film: Callable[[Example], Tensor] | None = None,
    updates: int = UPDATES,
    compiler: str | None = COMPILER,
    save: Callable[[Row], None] = lambda found: None,
) -> Row:
    """``views`` are those of the training. Each counts twice, as it is and mirrored.

    ``film`` gives the frames of a view to ``redraw``. ``save`` gets every finished part,
    so that a job that ends early still leaves what it has measured.
    """
    cfg = cfg or load()
    fk = fk.to(device)
    stats = statistics(list(views))
    # 1,140 times with four players take more than the longest view, 1,178 with two.
    largest = max(views, key=lambda e: e.frames * (1 + players_of(e)))
    lengths = [e.frames for e in views]
    grids = RandomGrids(cfg, max(lengths), device)
    found: Row = dict(
        config=cfg.record(),
        views=2 * len(views),
        mean_frames=fmean(lengths),
        real_drawing=redraw is not None,
        torch=str(torch.__version__),
    )
    order = [order_at(i, 2 * len(views), cfg.seed) for i in range(updates)]
    # Each of them has its own draws, as in the run.
    planned = [
        (views[i % len(views)], draws(cfg, f"update:{n}")) for n, i in enumerate(order)
    ]

    def trial(compiler: str | None) -> Trial:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return Trial(cfg, fk, stats, grids, redraw, film, device, compiler)

    current = trial(None)
    found["parameters"] = sum(p.numel() for p in current.network.parameters())
    # The very first update also sets up the GPU, so it is left out.
    current.update(middle(views), plan_of(cfg, USUAL))
    rows = [current.update(view, plan) for view, plan in planned]
    mean = over_the_run(cfg, planned, rows, lengths)
    found["plain"] = dict(rows=rows, mean=mean, **peaks(rows))
    save(found)
    found["sampler"] = time_sampler(
        current.network, fk, stats, [largest, middle(views)], grids, redraw, film
    )
    save(found)
    for name, kinds in (("usual", USUAL), ("worst", WORST)):
        # What does not fit is a result too. The one after it starts from nothing.
        rows, too_large = [], None
        try:
            for _ in range(REPEATS):
                rows.append(current.update(largest, plan_of(cfg, kinds)))
        except torch.OutOfMemoryError as error:
            too_large = str(error)
        found[f"largest_{name}"] = dict(rows=rows, too_large=too_large, **peaks(rows))
        save(found)
        if too_large:
            del current
            gc.collect()
            current = trial(None)
    del current
    if compiler:
        gc.collect()
        found["compiled"] = time_compiled(
            trial(compiler), planned, found["plain"]["rows"]
        )
        save(found)
    return found


def middle(views: Sequence[Example]) -> Example:
    return sorted(views, key=lambda e: (e.frames, e.name))[len(views) // 2]


def time_compiled(
    trial: Trial, planned: Sequence[Planned], plain: Sequence[Row]
) -> Row:
    """The same updates twice. The second time shows what remains to be compiled."""
    assert trial.compiled is not None
    trial.update(planned[0][0], plan_of(trial.network.cfg, USUAL))
    first, second = ([trial.update(*item) for item in planned] for _ in range(2))
    ratios = [
        new["seconds"] / old["seconds"]
        for new, old in zip(second, plain, strict=True)
        if not new["new_graphs"]
    ]
    return dict(
        rows=[*first, *second],
        graphs=trial.compiled["graphs"],
        compile_seconds=trial.compiled["seconds"],
        updates_with_new_graphs=[
            sum(row["new_graphs"] > 0 for row in rows) for rows in (first, second)
        ],
        first_pass_seconds=sum(row["seconds"] for row in first),
        plain_seconds=sum(row["seconds"] for row in plain),
        median_ratio_without_new_graphs=median(ratios) if ratios else None,
        **peaks([*first, *second]),
    )


def time_sampler(
    network: SceneNetwork,
    fk: LimbFK,
    stats: Statistics,
    views: Sequence[Example],
    grids: RandomGrids,
    redraw: Redraw | None,
    film: Callable[[Example], Tensor] | None,
) -> list[Row]:
    """Sixteen steps with their drawings, twice for each view. The second one counts."""
    device = next(network.parameters()).device

    def frames(view: Example) -> Tensor:
        return grids.nothing if film is None else film(view)

    cfg, cuda = network.cfg, device.type == "cuda"
    rows: dict[str, Row] = defaultdict(dict)
    for _ in range(2):
        for view in views:
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            clip = clip_of(grids.of(view), stats, device)
            start = time.monotonic()
            result = sample(
                network,
                fk,
                clip,
                view.frames,
                0,
                cfg.steps,
                drawing_steps(cfg.steps, "every-4"),
                redraw or grids,
                partial(frames, view),
            )
            rows[view.name] = dict(
                name=view.name,
                frames=view.frames,
                seconds=time.monotonic() - start,
                calls=dict(result.calls),
                peak_allocated=torch.cuda.max_memory_allocated(device)
                if cuda
                else None,
            )
    return list(rows.values())


def training_views(allmatch: Path) -> list[Example]:
    """All views that train, as ``labelled``."""
    data = AllMatch(allmatch)
    return labelled(data, data.training_rows()[0])


def labelled(data: AllMatch, rows: Sequence[Row]) -> list[Example]:
    """With labels and cameras, but without their video."""
    return [
        Example(v.row, v.table, v.labels, torch.empty(0), player_slots=v.slots)
        for v in map(data.view, rows)
    ]


def summary(found: Row) -> Row:
    """What fits on a screen."""
    result = {
        k: found[k] for k in ("views", "mean_frames", "parameters", "real_drawing")
    }
    for name in ("largest_usual", "largest_worst"):
        last = found[name]["rows"][-1:]
        result[name] = {k: v for row in last for k, v in row.items() if k != "kinds"}
        result[name].update({k: v for k, v in found[name].items() if k != "rows"})
    result["mean_over_the_run"] = found["plain"]["mean"]
    result["sampler"] = found["sampler"]
    if "compiled" in found:
        result["compiled"] = {k: v for k, v in found["compiled"].items() if k != "rows"}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("allmatch", "checkpoints", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--compile", action="store_true", help="time that as well")
    args = parser.parse_args()
    from ..scripts.flow import gpu_device

    device = gpu_device()
    args.output.mkdir(parents=True)
    # As in training: never the plain attention, which would keep every weight of it.
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        found = time_network(
            training_views(args.allmatch),
            LimbFK(args.checkpoints),
            device,
            compiler=COMPILER if args.compile else None,
            save=lambda found: print(
                save_json_atomic(found, args.output / "network.json"), flush=True
            ),
        )
    print(json.dumps(summary(found), indent=1), flush=True)


if __name__ == "__main__":
    main()
