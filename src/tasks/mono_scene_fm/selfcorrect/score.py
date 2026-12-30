"""Generate every scored view, and see how its error changes with the steps.

The registered sampler has 16 steps and draws after every fourth one. Beside it, the same
network, views and first noise run with other numbers of steps, and with other intervals
between two drawings. Nothing here chooses among them, and nothing corrects a scene.

``GEOMETRY_ONLY`` is the registered one without its drawings: the projected points and
their displacements stay as they are, and the attention to a drawing is never called.
``none`` is something else. It has no displacements either.

``CAUSES`` are for the question why the gain of a drawing is lost in the next step. With
``last``, only the end of step 15 is drawn, for step 16, and the displacements start where
those of ``GEOMETRY_ONLY`` do. ``written`` puts the estimate of a step that has read a
drawing into the state, see ``sampler``, and without the drawings it does so after the same
steps.

Every sampler leaves its scenes, and for each view the errors, the seconds and the memory.
Those in ``WITH_STEPS`` also have the errors of the estimate of each of their steps. A network that
learns the contacts leaves what its last step said of them in ``events``, unscored.
The estimates themselves can stay too, see ``estimates``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from src.utils.io import save_json

from ..evaluation.body import Body, Motion
from ..evaluation.metrics import PRIMARY, Metrics, score
from ..evaluation.report import aggregate
from ..features.inputs import Row
from ..models.state import Scene, Statistics
from ..models.transformer import PlayerSlots
from ..training.data import Example
from . import estimates
from .network import Events, SceneNetwork, present
from .objective import Clip, clip_of
from .order import Step
from .run import Parts
from .sampler import Sample, in_slots, sample
from .schedule import Frequency, drawing_steps, every

SEED = 0
SHOWN = (*PRIMARY, "ball_px", "pelvis_px", "smpl22_px")


class Sampler(NamedTuple):
    steps: int
    drawings: Frequency
    # Off: nothing is drawn, and ``drawings`` only sets where the displacements start.
    visual: bool = True
    written: bool = False

    @property
    def name(self) -> str:
        kind = "draw" if self.visual else "geometry-only"
        end = "-written" if self.written else ""
        return f"steps-{self.steps}-{kind}-{self.drawings}{end}"

    @property
    def starts(self) -> tuple[int, ...]:
        """Where the displacements start, beside the steps that are drawn."""
        return every(self.steps, 4) if self.drawings == "last" else ()


REGISTERED = Sampler(16, "every-4")
GEOMETRY_ONLY = REGISTERED._replace(visual=False)
# In the order to run them. Those of a group share one read of the views, and a group is
# complete before the next one begins.
CAUSES = (
    (Sampler(16, "last"), GEOMETRY_ONLY._replace(written=True)),
    (REGISTERED._replace(written=True),),
)
WITH_STEPS = (REGISTERED, GEOMETRY_ONLY, *(s for group in CAUSES for s in group))
EVERY = Sampler(16, "every")
SOME = "views.jsonl"
# One of the two changes at a time.
OTHERS = (
    *(Sampler(steps, "every-4") for steps in (1, 2, 4, 8, 32)),
    *(Sampler(16, drawings) for drawings in ("none", "middle", "every")),
)


def scene_of(found: Scene, stats: Statistics, slots: PlayerSlots) -> Scene:
    """With four players. An empty slot gets the mean, and nothing scores it."""
    return in_slots(found, present(slots), stats.mean.to("cpu"))


def save_events(path: Path, found: Events, slots: PlayerSlots) -> None:
    """Logits by kind, seconds until the next one, and logits of the four slots as the
    hitter of a shot at that time. An empty slot has -inf there."""
    hitter = found.hitter.new_full((len(found.hitter), 4), -np.inf)
    hitter[:, list(present(slots))] = found.hitter
    named = dict(logits=found.logits, until=found.until, hitter=hitter)
    np.savez(path, **{k: v.float().numpy() for k, v in named.items()})


def shown(e: Example, truth: Motion, scene: Scene, body: Body) -> Metrics:
    found: Metrics = score(e, truth, body(scene))["metrics"]
    return {key: found[key] for key in SHOWN}


def run_sampler(
    sampler: Sampler,
    network: SceneNetwork,
    clip: Clip,
    times: int,
    frames: Tensor | None,
    parts: Parts,
) -> tuple[Sample, Row]:
    """The seconds are those of the steps and their drawings: the features and the frames
    of the video are on the GPU before them. Without a drawing there are no ``frames``."""
    device = clip.features.device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.monotonic()
    found = sample(
        network,
        parts.fk,
        clip,
        times,
        SEED,
        sampler.steps,
        drawing_steps(sampler.steps, sampler.drawings),
        parts.redraw,
        None if frames is None else lambda: frames,
        visual=sampler.visual,
        starts=sampler.starts,
        written=sampler.written,
    )
    # The scene is on the CPU, so the GPU has finished.
    row: Row = dict(seconds=time.monotonic() - start, calls=dict(found.calls))
    if cuda:
        row["peak_allocated"] = torch.cuda.max_memory_allocated(device)
    return found, row


def by_step(
    e: Example,
    truth: Motion,
    found: Sample,
    scenes: Sequence[Scene],
    body: Body,
) -> list[Row]:
    """The end of the path as every step saw it, and what the step had to see."""
    return [
        dict(
            step=step.number,
            s=step.s,
            projected=step.projected,
            redrawn=step.redrawn,
            metrics=shown(e, truth, scene, body),
        )
        for step, scene in zip(found.steps, scenes, strict=True)
    ]


def means(rows: Sequence[Row]) -> Row:
    """Views within a clip first, then clips, as in the tables."""
    result: Row = dict(
        views=len(rows),
        errors=aggregate(list(rows))["mean"],
        seconds=float(np.mean([r["seconds"] for r in rows])),
        seconds_per_frame=sum(r["seconds"] for r in rows)
        / sum(r["frames"] for r in rows),
        peak_allocated=max(r.get("peak_allocated", 0) for r in rows),
    )
    if "steps" in rows[0]:
        result["steps"] = [
            dict(
                {k: v for k, v in step.items() if k != "metrics"},
                errors=aggregate(
                    [
                        dict(clip=r["clip"], metrics=r["steps"][i]["metrics"])
                        for r in rows
                    ]
                )["mean"],
            )
            for i, step in enumerate(rows[0]["steps"])
        ]
    return result


def films_of(
    examples: Sequence[Example], parts: Parts, visual: bool
) -> Generator[Tensor | None]:
    """The original frames of every view, or nothing where nothing is drawn."""
    if not visual:
        yield from [None] * len(examples)
        return
    order = [Step(i, i, False, []) for i in range(len(examples))]
    with closing(parts.film([e.row for e in examples])(iter(order))) as films:
        yield from films


def saved(
    e: Example,
    truth: Motion,
    found: Sample,
    made: Row,
    stats: Statistics,
    body: Body,
    place: Path,
    with_steps: bool,
    seen: Path | None = None,
) -> Row:
    """The scene goes to ``place``, and all estimates to ``seen`` if that is given."""
    slots = e.player_slots or (True,) * 4
    scene = scene_of(found.scene, stats, slots)
    np.savez(place / f"predictions/{e.name}.npz", **scene.arrays())
    if found.events is not None:
        save_events(place / f"events/{e.name}.npz", found.events, slots)
    row = dict(
        clip=e.row["clip"],
        camera=e.row["camera"],
        frames=e.frames,
        players=sum(slots),
        **made,
        metrics=shown(e, truth, scene, body),
    )
    if with_steps:
        steps = [scene_of(x, stats, slots) for x in found.estimates]
        row["steps"] = by_step(e, truth, found, steps, body)
        if seen is not None:
            seen.mkdir(parents=True, exist_ok=True)
            estimates.save(seen / f"{e.name}.npz", steps, scene, slots)
    return row


def generate(
    network: SceneNetwork,
    stats: Statistics,
    sets: Mapping[str, Sequence[Example]],
    parts: Parts,
    body: Body,
    output: Path,
    samplers: Sequence[Sampler],
    seen: Path | None = None,
) -> Row:
    """All samplers of a view run on one read of it. The sets are never averaged.
    ``seen`` is the directory for the estimates, if they are to stay."""
    device = next(network.parameters()).device
    result: Row = {sampler.name: {} for sampler in samplers}
    for part, examples in sets.items():
        if any(e.row["split"] != "val" for e in examples):
            raise ValueError("Only views that train nothing are scored")
        rows: dict[Sampler, list[Row]] = {sampler: [] for sampler in samplers}
        places = {s: output / s.name / part for s in samplers}
        for place in places.values():
            (place / "predictions").mkdir(parents=True)
            if network.cfg.events is not None:
                (place / "events").mkdir()
        visual = network.cfg.visual and any(s.visual for s in samplers)
        with closing(films_of(examples, parts, visual)) as films:
            for e, frames in zip(examples, films, strict=True):
                clip = clip_of(e.loaded(), stats, device)
                truth = body(e.target())
                for sampler in samplers:
                    found, row = run_sampler(
                        sampler, network, clip, e.frames, frames, parts
                    )
                    kept = seen / sampler.name / part if seen else None
                    row = saved(
                        e,
                        truth,
                        found,
                        row,
                        stats,
                        body,
                        places[sampler],
                        sampler in WITH_STEPS,
                        kept,
                    )
                    rows[sampler].append(row)
                    print(sampler.name, e.name, f"{row['seconds']:.2f} s", flush=True)
        for sampler in samplers:
            save_json(rows[sampler], places[sampler] / "views.json")
            result[sampler.name][part] = means(rows[sampler])
        save_json(result, output / "samplers.json")
    return result


def generate_some(
    network: SceneNetwork,
    stats: Statistics,
    views: Sequence[tuple[str, Example]],
    parts: Parts,
    body: Body,
    output: Path,
    sampler: Sampler,
) -> None:
    """One sampler for chosen views, each with its set, and with the errors of all steps.
    What a view gives is written before the next one begins, so a job that ends early
    leaves the first of them. Nothing is averaged here."""
    device = next(network.parameters()).device
    place = output / sampler.name
    for part in {part for part, _ in views}:
        (place / part / "predictions").mkdir(parents=True)
    visual = network.cfg.visual and sampler.visual
    with (
        (place / SOME).open("x") as file,
        closing(films_of([e for _, e in views], parts, visual)) as films,
    ):
        for (part, e), frames in zip(views, films, strict=True):
            clip = clip_of(e.loaded(), stats, device)
            found, row = run_sampler(sampler, network, clip, e.frames, frames, parts)
            truth = body(e.target())
            row = saved(e, truth, found, row, stats, body, place / part, True)
            row = dict(set=part, view=e.row["file"], **row)
            file.write(json.dumps(row, allow_nan=False) + "\n")
            file.flush()
            print(sampler.name, e.name, f"{row['seconds']:.2f} s", flush=True)
