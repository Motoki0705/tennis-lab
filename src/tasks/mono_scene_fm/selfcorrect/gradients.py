"""How hard every loss of the contacts pulls at the weights that all losses share.

From a checkpoint of E035, as D and E would go on from it. The heads are new, and a new
head hands no gradient to what is below it. So they learn alone first, from the tokens of
the network, which stays as it is. Then the gradient of every loss is taken by itself, for
times in each quarter of the path, beside that of all losses that E035 has. This is done
on other views than those the heads have learned from.

The weights that are in the settings change nothing here, and their scales do. ``weights``
is the rule that E036.md registered before the first measurement.

The reach loss can move the ball to the hand or the hand to the ball. The table also has
its gradient through each of the two outputs alone. No weight depends on these rows.

One draw at a time, with the projection of the first estimate and without a drawing, and
all blocks are computed again for every gradient. What is left are the keys and values of
the video and their gradients, 25 MB for a frame, so views of 320 frames fit on a GPU with
16 GB. ``--list`` prints the videos that are needed. Their features are made once.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from statistics import median
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json

from ..allmatch.data import AllMatch
from ..allmatch.inputs import AllMatchInputs, media, occupied
from ..features import encoders
from ..features.backbones import backbone
from ..features.inputs import Row
from ..models.feedback import LimbFK
from ..models.state import Statistics
from ..models.transformer import PlayerSlots
from ..training.data import Example
from .config import CONDITIONS, Config, load
from .contacts import EventTable, Known, Targets, of_view
from .geometry import Camera, PhysicalScene
from .network import SceneNetwork, present
from .objective import losses
from .physics import event_losses
from .run import saved_statistics
from .schedule import Draw

QUARTERS = 4
HEAD_TIMES = 8  # per view, for the heads to learn from
# These count ``s`` in the objective, see ``objective.contact_terms``.
LATE = (
    *("reach", "reach_by_ball", "reach_by_player"),
    *("velocity", "dynamics", "bounce", "contact", "floor"),
)
# A loss without any of these targets is zero, and no view of its row in the table.
NEEDS = dict(
    heatmap=("heat_times",),
    tte=("tte_times",),
    hitter=("hitters", "hitter_sides"),
    reach=("reaches",),
    velocity=("moves",),
    dynamics=("bends",),
    bounce=("bounces_from_both_sides",),
    contact=("contacts",),
    floor=("play_times",),
)
# The outputs behind the reach loss: the ball, and all that places the wrist.
REACH_BY = dict(reach_by_ball=("ball",), reach_by_player=("players", "static"))

# The rule for the weights. The losses of a group share this ratio to the gradient of the
# losses of E035 equally, and none has more than ``MOST`` where it is active.
GROUPS = (
    ("heatmap", "tte", "hitter", "reach"),
    ("velocity", "dynamics", "bounce", "contact", "floor"),
)
SHARE, MOST = 0.2, 0.3
FEWEST = 0.05  # of the rows. With less of them, their largest ratio alone counts
# No weight is larger, however small the ratio is. A run begins with fresh heads, which
# lose about 1 in each of these, and here they have learned: what they get right pulls at
# nothing. The other limit has no statistics behind it.
LIMITS = {name: 2.0 if name in ("heatmap", "tte", "hitter") else 10.0 for name in NEEDS}
STEP = 25_000  # of the checkpoint, registered with the rule


class Viewed(NamedTuple):
    example: Example
    known: Known


def choose(rows: Sequence[Row], count: int, frames: int) -> list[Row]:
    """Training views up to this length, of all matches alike, at even steps in each."""
    by_match: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        if row["split"] == "train" and row["frames"] <= frames:
            by_match[row["match"]].append(row)
    found = []
    for i, members in enumerate(by_match.values()):
        share = count // len(by_match) + (i < count % len(by_match))
        if share > len(members):
            raise ValueError(f"{members[0]['match']}: only {len(members)} such views")
        found += [members[k * len(members) // share] for k in range(share)]
    return found


def nothing_is_drawn(
    scene: PhysicalScene, camera: Camera, frames: Tensor, slots: PlayerSlots
) -> Tensor:
    raise RuntimeError("No draw of the measurement is drawn")


def draw_at(s: float) -> list[Draw]:
    return [Draw(s, "projected", (), ())]


def learn_heads(
    network: SceneNetwork,
    fk: LimbFK,
    stats: Statistics,
    views: Iterable[Viewed],
    updates: int,
    rng: torch.Generator,
) -> dict[str, list[float]]:
    """The mean of each loss at the first and at the last tenth of the updates."""
    heads, cfg = network.heads, network.cfg
    if heads is None or cfg.events is None:
        raise ValueError("No heads to learn")
    kept: list[Tensor] = []
    batches: list[tuple[Tensor, Targets]] = []
    hook = heads.register_forward_pre_hook(lambda _, args: kept.append(args[0]))
    with torch.no_grad():
        for example, known in views:
            who = present(example.player_slots or (True,) * 4)
            targets = of_view(known, example, who, cfg.events, None, rng.device)
            for i in range(HEAD_TIMES):
                kept.clear()
                draws = draw_at((i + 0.5) / HEAD_TIMES)
                arguments = network, fk, example, stats, draws, rng
                losses(*arguments, nothing_is_drawn, None, known, regularized=False)
                # The first estimate, and the one that has seen its projection.
                batches += [(x.float(), targets) for x in (kept[0], kept[-1])]
    hook.remove()

    seen: dict[str, list[float]] = defaultdict(list)
    optimizer = torch.optim.AdamW(heads.parameters(), lr=1e-3)
    order = torch.Generator().manual_seed(0)
    for _ in range(updates):
        tokens, targets = batches[int(torch.randint(len(batches), (), generator=order))]
        said = heads(tokens)
        terms = event_losses(type(said)(*(x[0] for x in said)), targets, cfg.events)
        optimizer.zero_grad()
        torch.stack(list(terms.values())).sum().backward()
        optimizer.step()
        for name, value in terms.items():
            seen[name].append(value.item())
    part = max(1, updates // 10)
    return {k: [sum(v[:part]) / part, sum(v[-part:]) / part] for k, v in seen.items()}


def pulls(
    network: SceneNetwork,
    fk: LimbFK,
    stats: Statistics,
    view: Viewed,
    s: float,
    rng: torch.Generator,
) -> Row:
    """Of one draw: every loss, and the norm of its gradient in the shared blocks."""
    cfg = network.cfg
    found = losses(
        network,
        fk,
        view.example,
        stats,
        draw_at(s),
        rng,
        nothing_is_drawn,
        None,
        view.known,
        regularized=False,
        recompute_from=0,
    )
    first, second, counts = found.first[0], found.second[0], found.counts
    if counts is None:
        raise ValueError("Expected the losses of the contacts")

    def both(name: str) -> Tensor:
        w = cfg.first_weight
        return w * first[name] + (1 - w) * second[name]

    names = [name for name in NEEDS if name in first]
    added = torch.stack([both(f"weighted_{name}") for name in names]).sum()
    shared = list(network.layers.parameters())

    def norm(
        values: Tensor | list[Tensor], pull: Sequence[Tensor] | None = None
    ) -> float:
        grads = torch.autograd.grad(
            values, shared, pull, retain_graph=True, allow_unused=True
        )
        return math.sqrt(sum(float(g.square().sum()) for g in grads if g is not None))

    own = both("total") - added
    terms = {
        name: dict(loss=both(name).item(), norm=norm(both(name)))
        for name in names
        if any(counts[k] > 0 for k in NEEDS[name])
    }
    if "reach" in terms:
        for name, parts in REACH_BY.items():
            outputs = [getattr(end, part) for end in found.ends for part in parts]
            pull = torch.autograd.grad(
                both("reach"), outputs, retain_graph=True, materialize_grads=True
            )
            terms[name] = dict(loss=both("reach").item(), norm=norm(outputs, pull))
    return dict(
        name=view.example.name,
        frames=view.example.frames,
        s=s,
        e035=dict(loss=own.item(), norm=norm(own)),
        terms=terms,
        reach_m=both("reach_m").item() if "reach" in terms else None,
        counts=counts,
    )


def measure(
    network: SceneNetwork,
    fk: LimbFK,
    stats: Statistics,
    views: Iterable[Viewed],
    rng: torch.Generator,
) -> list[Row]:
    """A time in every quarter of the path for every view."""
    times = torch.Generator().manual_seed(0)
    rows = []
    for view in views:
        for quarter in range(QUARTERS):
            s = (quarter + float(torch.rand((), generator=times))) / QUARTERS
            found = pulls(network, fk, stats, view, max(s, 1e-3), rng)
            rows.append(dict(quarter=quarter, **found))
            print(json.dumps({k: rows[-1][k] for k in ("name", "s")}), flush=True)
    return rows


def ratio(row: Row, name: str) -> float:
    """The gradient of a loss as it counts, over that of the losses of E035."""
    norm: float = row["terms"][name]["norm"] / row["e035"]["norm"]
    return norm * (row["s"] if name in LATE else 1.0)


def weights(rows: Sequence[Row]) -> dict[str, Row]:
    """A loss is active in a row if it has targets there and its gradient is not zero.

    One that is active in too few rows for its median keeps weight 1, or less if that is
    more than ``MOST`` in one of them. ``reached`` is the ratio over all rows that the
    weight gives, beside its ``target``.
    """
    found: dict[str, Row] = {}
    for group in GROUPS:
        for name in group:
            here = [ratio(r, name) for r in rows if name in r["terms"]]
            active = [x for x in here if x > 0]
            row: Row = dict(rows=len(rows), active=len(active), at_limit=False)
            weight = 1.0
            if active and len(active) >= FEWEST * len(rows):
                usual, high = median(active), float(np.quantile(active, 0.95))
                target, part = SHARE / len(group), len(active) / len(rows)
                even = target / (part * usual)
                weight = min(even, MOST / high)
                row |= dict(median=usual, high=high, capped=weight < even)
                row["at_limit"] = weight > LIMITS[name]
                weight = min(weight, LIMITS[name])
                row |= dict(target=target, reached=weight * part * usual)
            elif active:
                weight = min(1.0, MOST / max(active))
                row |= dict(high=max(active), capped=weight < 1)
            found[name] = row | dict(weight=float(f"{weight:.2g}"))
    # In the settings the time until a contact counts within the event loss.
    share = found["tte"]["weight"] / found["heatmap"]["weight"]
    found["tte"]["within_event"] = float(f"{share:.2g}")
    return found


def at_limit(found: dict[str, Row]) -> list[str]:
    return [
        f"{name}: {row['weight']:g} is the largest weight that it may have. It reaches a "
        f"ratio of {row['reached']:.2g} over all rows, and not its {row['target']:g}"
        for name, row in found.items()
        if row["at_limit"]
    ]


def table(rows: Sequence[Row]) -> dict[str, list[Row]]:
    """By loss and quarter. ``ratio`` is the median over the views of its norm over that
    of the losses of E035, and ``counted`` the same after ``w(s)``."""
    found: dict[str, list[Row]] = defaultdict(list)
    for quarter in range(QUARTERS):
        here = [r for r in rows if r["quarter"] == quarter]
        found["e035"].append(
            dict(
                views=len(here),
                loss=median(r["e035"]["loss"] for r in here),
                norm=median(r["e035"]["norm"] for r in here),
            )
        )
        for name in (*NEEDS, *REACH_BY):
            own = [r for r in here if name in r["terms"]]
            if not own:
                found[name].append(dict(views=0))
                continue
            found[name].append(
                dict(
                    views=len(own),
                    loss=median(r["terms"][name]["loss"] for r in own),
                    norm=median(r["terms"][name]["norm"] for r in own),
                    ratio=median(
                        r["terms"][name]["norm"] / r["e035"]["norm"] for r in own
                    ),
                    counted=median(ratio(r, name) for r in own),
                )
            )
    return dict(found)


def as_text(found: dict[str, list[Row]]) -> str:
    lines = ["| loss | " + " | ".join(f"s {i}/4–{i + 1}/4" for i in range(4)) + " |"]
    lines.append("|---" * (QUARTERS + 1) + "|")
    for name, cells in found.items():
        shown = [
            "–"
            if not c["views"]
            else f"norm {c['norm']:.3g}, loss {c['loss']:.3g}"
            + (f", ratio {c['ratio']:.3g} ({c['counted']:.3g})" if "ratio" in c else "")
            + f", n={c['views']}"
            for c in cells
        ]
        lines.append(f"| {name} | " + " | ".join(shown) + " |")
    return "\n".join(lines)


def from_checkpoint(
    path: Path, cfg: Config, device: torch.device
) -> tuple[SceneNetwork, Statistics, int]:
    """The live weights of a run of E035, with new heads."""
    saved: Row = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved["config"] != load().record():
        raise ValueError(f"{path}: not a checkpoint of {load().name}")
    network = SceneNetwork(cfg)
    missing, unknown = network.load_state_dict(saved["model"], strict=False)
    if unknown or not missing or any(not k.startswith("heads.") for k in missing):
        raise ValueError(f"{path}: other weights than expected: {missing}, {unknown}")
    # No dropout: the same views and noise give the same table.
    return network.eval().to(device), saved_statistics(saved).to(device), saved["step"]


def encode(
    rows: Iterable[Row],
    data: AllMatch,
    encoder: nn.Module,
    cache: Path,
    device: torch.device,
) -> None:
    """The features of the videos, once."""
    config = backbone("vjepab")
    cache.mkdir(parents=True, exist_ok=True)
    for row in rows:
        path = grid_file(cache, row)
        if path.exists():
            continue
        rgb = data.source.decode(row, data.source.read(row))
        frames = torch.from_numpy(rgb).to(device)

        def part(i: int, j: int, frames: Tensor = frames) -> Tensor:
            result: Tensor = encoders.forward(config, encoder, frames[i:j])
            return result

        with (
            torch.no_grad(),
            torch.autocast(device.type, torch.bfloat16, cache_enabled=False),
        ):
            grid, _ = encoders.encode_video(
                config, len(frames), part, device=device, seams=False
            )
        pending = path.with_suffix(".tmp")
        torch.save(grid.cpu(), pending)
        pending.replace(path)
        print(f"features: {path.name}", flush=True)


def grid_file(cache: Path, row: Row) -> Path:
    return cache / f"{Path(row['file']).stem}.pt"


def viewed(
    rows: Iterable[Row], data: AllMatch, table: EventTable, cache: Path
) -> Iterator[Viewed]:
    for row in rows:
        view = data.view(row)
        grid = torch.load(grid_file(cache, row), weights_only=True)
        e = Example(row, view.table, view.labels, grid, player_slots=occupied(row))
        yield Viewed(e, table.of(e))


def chosen_table(cfg: Config) -> str | None:
    if cfg.events is None:
        raise ValueError(f"{cfg.name}: no settings for the contacts")
    chosen: str | None = cfg.events.table_sha256
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="has teacher/")
    parser.add_argument("--inputs", type=Path, help="if they are not under ROOT")
    parser.add_argument("--views", type=int, default=60, help="half for the heads")
    parser.add_argument("--frames", type=int, default=320, help="of the longest view")
    parser.add_argument("--list", action="store_true", help="the videos, and stop")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--events", type=Path, help="the table of the contacts")
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--encoder", type=Path, help="has encoders/ and encoder-code/")
    parser.add_argument("--cache", type=Path, help="for the features")
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    parser.add_argument("--head-updates", type=int, default=3000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = AllMatchInputs(args.inputs or args.root / "inputs", args.videos)
    rows = choose(source.rows, args.views, args.frames)
    if args.list:
        print("\n".join(media(row) for row in rows))
        return
    needed = "checkpoint", "events", "videos", "encoder", "cache", "output"
    if missing := [name for name in needed if getattr(args, name) is None]:
        parser.error(f"all but --list need {', '.join(missing)}")

    device, cfg = torch.device(args.device), load(CONDITIONS["e036-e"])
    digest, chosen = file_sha256(args.events), chosen_table(cfg)
    if chosen is None:
        print(f"No table is in the settings yet. This one is {digest}", flush=True)
    elif digest != chosen:
        raise ValueError(f"{args.events}: {digest}, and the settings name {chosen}")
    contacts = EventTable(args.events, digest, source.manifest_sha)
    contacts.require(rows)
    data = AllMatch(args.root, source)
    encoder, _ = encoders.load(backbone("vjepab"), args.encoder)
    encoder = encoder.eval().requires_grad_(False).to(device)
    encode(rows, data, encoder, args.cache, device)
    del encoder
    torch.cuda.empty_cache()
    of_heads, measured = (
        viewed(half, data, contacts, args.cache) for half in (rows[::2], rows[1::2])
    )

    torch.manual_seed(cfg.seed)
    network, stats, step = from_checkpoint(args.checkpoint, cfg, device)
    if step != STEP:
        raise ValueError(f"The checkpoint is of update {step}, not {STEP}")
    fk = LimbFK(args.ckpt).to(device)
    rng = torch.Generator(device=device).manual_seed(cfg.seed)
    learned = learn_heads(network, fk, stats, of_heads, args.head_updates, rng)
    print(json.dumps(dict(heads=learned)), flush=True)
    found = measure(network, fk, stats, measured, rng)
    report = dict(
        checkpoint_sha256=file_sha256(args.checkpoint),
        step=step,
        config=cfg.record(),
        events_sha256=digest,
        events_sha256_in_settings=chosen,
        heads=learned,
        table=table(found),
        weights=weights(found),
        rows=found,
        peak_allocated=torch.cuda.max_memory_allocated()
        if args.device == "cuda"
        else 0,
    )
    save_json(report, args.output)
    print(as_text(report["table"]))
    print(json.dumps(report["weights"], indent=1))
    print("\n".join(at_limit(report["weights"])))


if __name__ == "__main__":
    main()
