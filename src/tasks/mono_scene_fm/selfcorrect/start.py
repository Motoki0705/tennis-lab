"""What every loss of the contacts and of the flights is before a network has learned.

All outputs of a new network begin at zero, whatever it sees. So the velocity is zero, the
estimate is the noisy state itself, both predictions of an update are the same, and the
heads say their prior. That needs no video and no GPU: ``Fresh`` says it, and the losses
are those of the training.

Every training view counts as it is, with the draws of the update that takes it in the
first epoch. The noise is of the same seed, and of another generator than on a GPU.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator, Sequence
from itertools import islice
from pathlib import Path
from statistics import mean

import torch
from torch import Tensor, nn

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json

from ..allmatch.data import AllMatch
from ..allmatch.inputs import AllMatchInputs
from ..features.inputs import Row
from ..models.feedback import LimbFK
from ..models.state import Scene, Statistics
from ..models.transformer import PlayerSlots
from ..training.data import Example
from .config import CONDITIONS, Config, load
from .contacts import EventTable
from .gradients import Viewed, chosen_table, nothing_is_drawn
from .network import EventHeads, Prediction, SceneNetwork, Video
from .objective import losses
from .order import steps
from .run import saved_statistics
from .schedule import Draw
from .weights import LATE, NEEDS


class Fresh(SceneNetwork):
    """What ``SceneNetwork`` says before its first update, without its weights."""

    def __init__(self, cfg: Config):
        nn.Module.__init__(self)
        if cfg.events is None:
            raise ValueError(f"{cfg.name}: no settings for the contacts")
        self.cfg = cfg
        self.heads = EventHeads(1, cfg.events)

    def video(self, features: Tensor, *, recompute: bool = False) -> Video:
        return Video(features, ())

    def forward(
        self,
        state: Scene,
        s: Tensor,
        video: Video,
        slots: PlayerSlots,
        **others: object,
    ) -> Prediction:
        assert self.heads is not None
        draws, frames, players, _ = state.players.shape
        tokens = state.ball.new_ones(draws, frames, 1 + players, 1)
        return Prediction(Scene(*map(torch.zeros_like, state)), self.heads(tokens))


def first_draws(cfg: Config, views: int) -> dict[int, list[Draw]]:
    """By view, those of the first update that takes it as it is, all without feedback:
    the second prediction would be the first one again."""
    return {
        step.view: [d._replace(kind="alone") for d in step.draws]
        for step in islice(steps(cfg, views), 2 * views)
        if not step.mirrored
    }


def at_start(
    network: Fresh,
    fk: LimbFK,
    stats: Statistics,
    view: Viewed,
    draws: Sequence[Draw],
    rng: torch.Generator,
) -> Row:
    """The mean over the draws of every loss that has targets, with ``s`` where it counts,
    and that of all losses of E035."""
    with torch.no_grad():
        found = losses(
            network,
            fk,
            view.example,
            stats,
            draws,
            rng,
            nothing_is_drawn,
            None,
            view.known,
            regularized=False,
        )
    counts = found.counts
    if counts is None:
        raise ValueError("Expected the losses of the contacts")

    def average(name: str) -> float:
        return mean(
            float(terms[name]) * (d.s if name in LATE else 1.0)
            for terms, d in zip(found.first, draws, strict=True)
        )

    own = [
        float(x["total"] - sum(x[f"weighted_{name}"] for name in NEEDS))
        for x in found.first
    ]
    return dict(
        name=view.example.name,
        frames=view.example.frames,
        e035=mean(own),
        terms={
            name: average(name)
            for name, targets in NEEDS.items()
            if any(counts[k] > 0 for k in targets)
        },
    )


def summary(rows: Sequence[Row]) -> dict[str, Row]:
    found = {}
    for name in NEEDS:
        own = [r["terms"][name] for r in rows if name in r["terms"]]
        found[name] = dict(views=len(own), mean=mean(own), largest=max(own))
    return found


def training_views(
    data: AllMatch, rows: Iterable[Row], table: EventTable
) -> Iterator[Viewed]:
    for row in rows:
        v = data.view(row)
        e = Example(v.row, v.table, v.labels, torch.empty(0), player_slots=v.slots)
        yield Viewed(e, table.of(e))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="has teacher/")
    parser.add_argument("--inputs", type=Path, help="if they are not under ROOT")
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="of E035, for its statistics"
    )
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg, digest = load(CONDITIONS["e036-e"]), file_sha256(args.events)
    if digest != chosen_table(cfg):
        raise ValueError(f"{args.events}: not the table of the settings")
    source = AllMatchInputs(args.inputs or args.root / "inputs")
    data = AllMatch(args.root, source)
    rows, _ = data.training_rows()
    contacts = EventTable(args.events, digest, source.manifest_sha)
    contacts.require(rows)
    saved = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True, mmap=True
    )
    if saved["config"] != load().record():
        raise ValueError(f"{args.checkpoint}: not a checkpoint of {load().name}")
    stats, network, fk = saved_statistics(saved), Fresh(cfg), LimbFK(args.ckpt)
    rng = torch.Generator().manual_seed(cfg.seed)
    draws = first_draws(cfg, len(rows))
    found = [
        at_start(network, fk, stats, view, draws[i], rng)
        for i, view in enumerate(training_views(data, rows, contacts))
    ]
    report = dict(
        config=cfg.record(),
        events_sha256=digest,
        losses=summary(found),
        e035=mean(r["e035"] for r in found),
        rows=found,
    )
    save_json(report, args.output)
    print(json.dumps({k: report[k] for k in ("losses", "e035")}, indent=1))


if __name__ == "__main__":
    main()
