"""When and where E035 got worse: ten weights of one training on the same views.

The loss of its validation rose from 20,000 updates on, see E035.md. For the weights after
every 5,000 updates, each view gives

- the errors of ``GEOMETRY_ONLY`` with the averaged weights, of its first estimate and of
  its end,
- the parts of the loss at fixed times, of both predictions, with the averaged weights and
  with those that trained, and the errors in metres of the same estimates.

A view is read once, and all weights stay on the GPU. Every weight gets the same noise,
and nothing is drawn, dropped out or mirrored. Before all that, the weights that trained
have to give the losses that the log of the training holds.

What a view gives is written before the next one begins. The views come in an order that
mixes the sets, the clips and the cameras, so a job that ends early leaves a fair part.
"""

from __future__ import annotations

import copy
import json
import math
import time
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import json_object
from src.utils.io import save_json

from ..features.inputs import Row
from ..models.state import Scene, Statistics
from ..training.data import Example
from ..training.runner import same_statistics
from .config import CONFIGS, Config
from .data import Views
from .errors import errors, truth_of
from .network import SceneNetwork
from .objective import clip_of, described, each, losses
from .run import Parts, means_of, read, saved_statistics, watched
from .schedule import Draw
from .score import GEOMETRY_ONLY, run_sampler

PLAN = CONFIGS / "e035-curves.json"
TIMES = (0.0, 0.25, 0.5, 0.75, 0.9)
# How far a loss may be from that of the log, as a share of it, and at least so much. Its
# parts have changed by 1.4% or more from 20,000 to 50,000 updates. Other rounding in BF16
# alone moves those in ``LOOSER`` by up to 1%, and every other one by less than 0.1%.
LIMIT, LEAST = 0.005, 1e-6
LOOSER = {
    "second/ball": 0.03,
    "first/projection_ball": 0.03,
    "second/projection_ball": 0.03,
}
# Clips of the training by match, with one view each.
TAUGHT = dict(
    taught_001=dict(match_001=44),
    taught_others=dict(match_002=9, match_003=9, match_004=8, match_005=9, match_007=9),
)
VIEWS, CHECK = "views.jsonl", "check.json"
AHEAD = 2  # views that are read before their turn


class Kept(NamedTuple):
    """A checkpoint. ``taken_from`` is the whole one, if only its weights were kept."""

    updates: int
    sha256: str
    taken_from: str | None


@dataclass(frozen=True)
class Plan:
    training: str
    commit: str
    log_sha256: str
    weights: tuple[Kept, ...]


def planned(path: Path | None = None) -> Plan:
    values = json_object((path or PLAN).read_bytes(), "plan")
    return Plan(**values | dict(weights=tuple(Kept(**w) for w in values["weights"])))


class Weights(NamedTuple):
    updates: int
    ema: SceneNetwork
    raw: SceneNetwork  # those that trained


def load_weights(
    found: Iterable[tuple[Kept, Path]],
    commit: str,
    cfg: Config,
    identity: Row,
    device: torch.device,
) -> tuple[list[Weights], Statistics]:
    """``found`` are files with the right digests. Whatever else they hold has to be of
    the same training and of the update that they are for."""
    blank = SceneNetwork(cfg).to(device).requires_grad_(False)

    def network(values: Mapping[str, Tensor]) -> SceneNetwork:
        result = copy.deepcopy(blank)
        result.load_state_dict(values, strict=True)
        return result

    result: list[Weights] = []
    stats: Statistics | None = None
    for kept, path in found:
        saved = read(path, cfg, identity, device)
        expected = dict(step=kept.updates, commit=commit, taken_from=kept.taken_from)
        wrong = {k: saved.get(k) for k, v in expected.items() if saved.get(k) != v}
        if wrong:
            raise ValueError(f"{path.name}: {wrong}, and not as in {expected}")
        own = saved_statistics(saved)
        if stats is not None and not same_statistics(own, stats):
            raise ValueError(f"{path.name}: other statistics than the ones before it")
        stats = stats or own
        ema = network(saved["averages"][str(cfg.scored_ema)])
        result.append(Weights(kept.updates, ema, network(saved["model"])))
        print(f"{kept.updates:,} updates: {path.name}", flush=True)
    if stats is None:
        raise ValueError("No weights to compare")
    return result, stats.to(device)


def taught(rows: Sequence[Row], counts: Mapping[str, int]) -> list[Row]:
    """One view of each of so many clips of a match: the clips at even steps in the order
    of their names, and their cameras in turns."""
    result = []
    for match, count in counts.items():
        clips: dict[str, list[Row]] = defaultdict(list)
        for row in rows:
            if row["match"] == match:
                clips[row["clip"]].append(row)
        if len(clips) < count:
            raise ValueError(f"{match} has {len(clips)} clips to train, not {count}")
        places = np.linspace(0, len(clips) - 1, count).round().astype(int)
        for turn, name in enumerate(np.array(sorted(clips))[places].tolist()):
            views = sorted(clips[name], key=lambda r: str(r["camera"]))
            result.append(views[turn % len(views)])
    return result


def chosen(data: Views) -> dict[str, list[Row]]:
    """The scored sets, and views that trained, as they are. None of them is averaged
    with another one."""
    train, _ = data.original_rows()
    scored: dict[str, list[Row]] = data.scored_rows()
    return scored | {name: taught(train, counts) for name, counts in TAUGHT.items()}


def in_turns(rows: Sequence[Row]) -> list[Row]:
    """The views of a match. Every clip gives one before any gives its next, and
    neighbours give those of different cameras."""
    clips: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        clips[row["clip"]].append(row)
    return [
        views[(number + turn) % len(views)]
        for turn in range(max(map(len, clips.values())))
        for number, views in enumerate(clips.values())
        if turn < len(views)
    ]


def mixed(sets: Mapping[str, Sequence[Row]]) -> list[tuple[str, Row]]:
    """All views, so that any first part of them is fair. The matches of a set go on side
    by side, each at the pace that ends with the others."""
    placed = []
    for name, rows in sets.items():
        for match in dict.fromkeys(r["match"] for r in rows):
            turns = in_turns([r for r in rows if r["match"] == match])
            placed += [((i + 0.5) / len(turns), name, r) for i, r in enumerate(turns)]
    return [(name, row) for _, name, row in sorted(placed, key=lambda x: x[0])]


def ahead(examples: Iterable[Example]) -> Iterator[Example]:
    """With their grids. The next ones are read while the GPU works."""
    waiting: deque[Future[Example]] = deque()
    with ThreadPoolExecutor(1, thread_name_prefix="fm-ahead") as pool:
        try:
            for example in examples:
                waiting.append(pool.submit(example.loaded))
                if len(waiting) > AHEAD:
                    yield waiting.popleft().result()
            while waiting:
                yield waiting.popleft().result()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)


def on(example: Example, device: torch.device) -> Example:
    if not isinstance(example.features, Tensor):
        raise ValueError("Expected a single stream of video features")
    return replace(example, features=example.features.to(device))


def as_logged(
    weights: Sequence[Weights],
    examples: Iterable[Example],
    stats: Statistics,
    parts: Parts,
    device: torch.device,
) -> list[dict[str, float]]:
    """What ``run.monitor`` has logged after these updates, from one read of the views."""
    cfg = weights[0].raw.cfg
    rng = torch.Generator(device=device).manual_seed(cfg.seed)
    found: list[list[dict[str, Tensor]]] = [[] for _ in weights]
    for example in examples:
        here, plan, state = on(example, device), watched(cfg, example.name), None
        for own, rows in zip(weights, found, strict=True):
            # All of them drew the same noise: it was a new generator at every validation.
            state = rng.get_state() if state is None else state
            rng.set_state(state)
            result = losses(
                own.raw,
                parts.fk,
                here,
                stats,
                plan,
                rng,
                parts.redraw,
                None,
                regularized=False,
            )
            rows.append(described(result))
    return [means_of(rows) for rows in found]


def against_the_log(found: Mapping[int, Mapping[str, float]], log: Path) -> Row:
    """Both, and the largest difference as a share of what is allowed."""
    logged = {}
    for line in log.read_text().splitlines():
        row = json.loads(line)
        if "val" in row:
            logged[row["step"]] = row["val"]
    rows, worst = {}, 0.0
    for updates, own in found.items():
        its = logged.get(updates, {})
        if its.keys() != own.keys():
            raise ValueError(f"The log has other losses after {updates} updates")
        if not all(math.isfinite(x) for x in (*its.values(), *own.values())):
            raise FloatingPointError(f"A loss after {updates} updates is no number")
        allowed = {k: max(LOOSER.get(k, LIMIT) * abs(v), LEAST) for k, v in its.items()}
        share = {k: abs(own[k] - v) / allowed[k] for k, v in its.items()}
        name = max(share, key=lambda k: share[k])
        worst = max(worst, share[name])
        rows[str(updates)] = dict(
            found=dict(own),
            logged=its,
            allowed=allowed,
            worst=name,
            share_of_the_limit=share[name],
        )
    limit = dict(relative=LIMIT, relative_of=LOOSER, least=LEAST)
    return dict(passed=worst <= 1, share_of_the_limit=worst, limit=limit, updates=rows)


def probes() -> list[Draw]:
    """As in the validation: the estimate is projected and never drawn, and pure noise
    comes without any."""
    return [Draw(s, "projected" if s else "alone", (), ()) for s in TIMES]


def seed_of(example: Example) -> int:
    """Of the noise at all ``TIMES``, from the name of the view alone."""
    return int.from_bytes(sha256(example.name.encode()).digest()[:6], "big")


def digits(value: float) -> float:
    return float(f"{value:.7g}")


def listed(values: Mapping[str, Tensor], what: str = "") -> Row:
    """Lists or numbers. Without a label there is no error, and None. ``what`` names what
    is always a number."""
    result: Row = {}
    for key, tensor in values.items():
        found: Any = tensor.tolist()
        items = found if isinstance(found, list) else [found]
        if any(math.isinf(x) or (what and math.isnan(x)) for x in items):
            raise FloatingPointError(f"{what} {key}: {items}")
        plain = [None if math.isnan(x) else digits(x) for x in items]
        result[key] = plain if isinstance(found, list) else plain[0]
    return result


def of_view(
    example: Example,
    weights: Sequence[Weights],
    stats: Statistics,
    parts: Parts,
    device: torch.device,
) -> Row:
    """What every weight gives for one view, whose grid is on the ``device``."""
    clip = clip_of(example, stats, device)
    truth = truth_of(example, clip.slots, parts.fk, stats.mean, device)
    count = len(TIMES)

    def probed(network: SceneNetwork) -> Row:
        rng = torch.Generator(device=device).manual_seed(seed_of(example))
        found = losses(
            network,
            parts.fk,
            example,
            stats,
            probes(),
            rng,
            parts.redraw,
            None,
            regularized=False,
        )
        scenes = clip.stats.decode(each(lambda *x: torch.cat(x), *found.ends))
        apart = errors(parts.fk, scenes, truth)
        return {
            name: dict(
                loss=listed(
                    {k: torch.stack([row[k] for row in rows]) for k in rows[0]},
                    f"{example.name}, loss",
                ),
                error=listed({k: v[where] for k, v in apart.items()}),
            )
            for name, rows, where in (
                ("first", found.first, slice(0, count)),
                ("second", list(found.second.values()), slice(count, None)),
            )
        }

    result: Row = {}
    for own in weights:
        sample, _ = run_sampler(
            GEOMETRY_ONLY, own.ema, clip, example.frames, None, parts
        )
        both = Scene(
            *(
                torch.stack(x).to(device)
                for x in zip(sample.estimates[0], sample.scene, strict=True)
            )
        )
        apart = errors(parts.fk, both, truth)
        result[str(own.updates)] = dict(
            generation={
                name: listed({k: v[i] for k, v in apart.items()})
                for i, name in enumerate(("first", "end"))
            },
            ema=probed(own.ema),
            raw=probed(own.raw),
        )
    return result


def measure(
    watchers: Sequence[Example],
    views: Sequence[tuple[str, Example]],
    weights: Sequence[Weights],
    stats: Statistics,
    parts: Parts,
    log: Path,
    output: Path,
    device: torch.device,
) -> Row:
    """``watchers`` are the views that watched the training, in its order. ``views`` have
    the names of their sets and come in the order to measure them."""
    start = time.monotonic()
    loaded: dict[str, Example] = {}

    def remembered() -> Iterator[Example]:
        for example in ahead(watchers):
            loaded[example.name] = example
            yield example

    with torch.no_grad():
        again = as_logged(weights, remembered(), stats, parts, device)
        found = {w.updates: row for w, row in zip(weights, again, strict=True)}
        check = against_the_log(found, log)
        save_json(check, output / CHECK)
        share = check["share_of_the_limit"]
        print(f"The losses of the log: {share:.3g} of the limit", flush=True)
        if not check["passed"]:
            raise ValueError("The losses are not those of the log, see check.json")
        checked = time.monotonic()
        order = [loaded.get(e.name, e) for _, e in views]
        with (output / VIEWS).open("x") as file:
            for (name, _), example in zip(views, ahead(order), strict=True):
                begin = time.monotonic()
                row = dict(
                    set=name,
                    view=example.row["file"],
                    match=example.row["match"],
                    clip=example.row["clip"],
                    camera=example.row["camera"],
                    frames=example.frames,
                    updates=of_view(on(example, device), weights, stats, parts, device),
                )
                row["seconds"] = digits(time.monotonic() - begin)
                print(json.dumps(row, allow_nan=False), file=file, flush=True)
                print(name, example.name, f"{row['seconds']:.2f} s", flush=True)
    end = time.monotonic()
    return dict(check_seconds=checked - start, view_seconds=end - checked)
