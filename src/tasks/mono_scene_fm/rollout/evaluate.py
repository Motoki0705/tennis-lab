"""The evaluation of E038 on the server.

    generate steps RUN --rule RULE                          stage A, from which S is chosen
    generate seeds RUN --rule RULE --drawn S --second S     other noise, after the choice
    generate report RUN --rule RULE --drawn S               stage B, both matches
    score NAME                                              what these have left, on CPUs

``generate`` is a job of the GPU. Its files are too large for the outputs. They stay on the
server in a directory of their own, whose name is among the outputs, and a job that has
ended early goes on from them: submit the same commit with the same words again. ``score``
reads them and leaves numbers only. Neither of them chooses anything, see ``results``.

Stages A and its seeds are of match_001 alone. match_006 is generated after the choice.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from collections.abc import Collection, Mapping, Sequence
from contextlib import ExitStack
from hashlib import sha256
from multiprocessing.synchronize import Lock
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import get_args

import torch
from torch.nn.attention import sdpa_kernel

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.io import save_json, save_json_atomic

from ..allmatch.data import load_scored
from ..allmatch.tables import MATCH001
from ..evaluation.body import Body
from ..features.inputs import Row
from ..models.feedback import LimbFK
from ..selfcorrect import job
from ..selfcorrect.data import Views
from ..selfcorrect.packed import open_grids
from ..selfcorrect.run import averaged
from ..training.disk import MB_PER_S, SharedDisk
from ..training.ending import guard
from .conditions import (
    Condition,
    Drawn,
    other_seeds,
    to_choose,
    to_report,
)
from .config import NAME, PILOT, Config, load
from .generations import (
    IDENTITY,
    generate,
    open_directory,
    record_of,
    statistics_in,
)
from .network import SceneNetwork
from .readings import Scorer
from .sampler import Displacements
from .study import Study
from .tables import open_files, with_soles

STAGES = ("steps", "seeds", "report")
SUMMARY = "summary.json"
SCORES = "scores"


def conditions_of(
    stage: str,
    steps: int,
    rule: Displacements,
    drawn: Drawn | None,
    second: Drawn | None,
) -> list[Condition]:
    """And that a stage has got all that it needs, and nothing that it would ignore."""
    wanted = dict(steps=(False, False), seeds=(True, True), report=(True, False))[stage]
    if (drawn is not None, second is not None) != wanted:
        raise ValueError(f"{stage}: not with these sets of drawings")
    found: list[Condition]
    if drawn is None:
        found = to_choose(steps, rule)
    elif second is None:
        found = to_report(rule, drawn)
    else:
        found = other_seeds(rule, drawn, second)
    return found


def directories() -> Path:
    shared: Path = job.shared()
    return shared / "data/mono_scene_fm/e038-generations"


def named(stage: str, identity: Row) -> str:
    text = json.dumps(identity, sort_keys=True)
    return f"{stage}-{sha256(text.encode()).hexdigest()[:12]}"


def ends(rows: Sequence[Row]) -> list[Row]:
    """The longest view and the shortest one, for a trial."""
    found = sorted(rows, key=lambda r: (-r["frames"], r["file"]))
    return [found[0], found[-1]]


def on_the_gpu(
    output: Path,
    training: str,
    run: str,
    stage: str,
    conditions: Sequence[Condition],
    trial: bool,
    resources: ExitStack,
) -> None:
    from ..scripts.flow import fetch_from, gpu_device, run_directory

    start, device, study = time.monotonic(), gpu_device(), Study(training)
    (scope,) = study.scopes()
    cfg, disk = scope.cfg, SharedDisk()
    resources.enter_context(guard(disk.progress, job.tell_stuck(disk)))
    resources.enter_context(sdpa_kernel(job.BACKENDS))
    data = scope.views(job.versions())
    data.require_all()
    grids = open_grids(data, cfg)
    scored = data.scored_rows()
    parts = list(scored) if stage == "report" else [MATCH001]
    chosen = {
        p: {r["file"] for r in (ends(scored[p]) if trial else scored[p])} for p in parts
    }
    sets = {
        p: [
            e
            for e in load_scored(data, grids, p, disk).open().val
            if e.row["file"] in files
        ]
        for p, files in chosen.items()
    }
    identity = data.identity(grids)
    temp = resources.enter_context(TemporaryDirectory(dir=run_directory()))
    place = study.places()[cfg.name]
    checkpoint = fetch_from(Path(temp), run, study.outputs(), place, disk.progress)
    network, stats, saved = averaged(
        SceneNetwork(cfg), checkpoint, cfg, identity, device, cfg.scored_ema
    )
    made_of = json.loads(
        json.dumps(
            dict(
                stage=stage,
                trial=trial,
                training=training,
                run=run,
                commit=job.commit(),
                training_commit=saved["commit"],
                checkpoint_sha256=file_sha256(checkpoint),
                updates=saved["step"],
                weights=f"ema {cfg.scored_ema}",
                config=cfg.record(),
                dataset=identity,
                views={p: sorted(files) for p, files in chosen.items()},
                conditions={c.name: c._asdict() for c in conditions},
            )
        )
    )
    name = named(stage, made_of)
    about = made_of | dict(name=name, job=os.environ["LSB_JOBID"], result=None)
    save_json(about, output / SUMMARY)
    print(f"Directory: {name}", flush=True)
    where = directories() / name
    open_directory(where, made_of, stats)
    visual = any(c.visual and c.drawn for c in conditions)
    opened = job.open_parts(identity, device, disk, visual)
    about["result"] = generate(network, stats, sets, opened, conditions, where)
    about["seconds"] = time.monotonic() - start
    save_json(about, output / SUMMARY)


# The scores


def settings(made_of: Row) -> Config:
    """Those that the training had, as long as this commit still has them."""
    cfg = load(made_of["training"])
    if json.loads(json.dumps(cfg.record())) != made_of["config"]:
        raise ValueError("This commit has other settings than the training had")
    return cfg


def open_scorer(
    made_of: Row,
    place: Path,
    data: Views,
    checkpoints: Path,
    contacts: Path,
    feet: Path,
) -> Scorer:
    cpu = torch.device("cpu")
    cfg, fk = settings(made_of), LimbFK(checkpoints)
    if data.source.manifest_sha != made_of["dataset"]["inputs_sha256"] or (
        data.teacher.sha256 != made_of["dataset"]["teacher_sha256"]
    ):
        raise ValueError("The views are not those of the generations")
    files = open_files(cfg, contacts, feet, data.source.manifest_sha)
    body, _ = Body.load(checkpoints, cpu)
    tables = with_soles(files, checkpoints, fk)
    return Scorer(cfg, data, tables, fk, body, statistics_in(place))


class Worker:
    """A process that scores one view after another."""

    scorer: Scorer
    place: Path
    output: Path
    reported: Collection[str]
    lock: Lock

    @classmethod
    def begin(
        cls,
        lock: Lock,
        place: Path,
        output: Path,
        reported: Collection[str],
        opens: Row,
    ) -> None:
        torch.set_num_threads(1)
        made_of = json_object((place / IDENTITY).read_bytes(), "identity")
        inputs = Views(opens["inputs"], frames=opens["frames"])
        cls.scorer = open_scorer(
            made_of,
            place,
            inputs,
            opens["checkpoints"],
            opens["contacts"],
            opens["feet"],
        )
        cls.place, cls.output, cls.lock = place, output, lock
        cls.reported = reported

    @classmethod
    def score(cls, view: tuple[str, Row]) -> str:
        part, row = view
        with cls.lock:  # one file at a time, and not faster than the disk may be read
            began = time.monotonic()
            record, kept = cls.scorer.read(cls.place, part, row)
            least = record["bytes"] / 1e6 / MB_PER_S
            time.sleep(max(0.0, least - (time.monotonic() - began)))
        e = cls.scorer.example(row)
        found = cls.scorer.score(part, e, record, kept, cls.reported)
        path = (cls.output / SCORES / part / row["file"]).with_suffix(".json")
        save_json_atomic(found, path, indent=0)
        return f"{part} {e.name}"


def on_cpus(place: Path, output: Path, workers: int, opens: Row) -> None:
    """All views of a directory, which has to be complete."""
    made_of = json_object((place / IDENTITY).read_bytes(), "identity")
    data = Views(opens["inputs"], frames=opens["frames"])
    scored: Mapping[str, Sequence[Row]] = data.scored_rows()
    views = [
        (part, row)
        for part, files in made_of["views"].items()
        for row in scored[part]
        if row["file"] in files
    ]
    missing = [r["file"] for p, r in views if record_of(place, p, r["file"]) is None]
    if missing or len(views) != sum(map(len, made_of["views"].values())):
        raise ValueError(f"{place.name} is not complete: {len(missing)} views missing")
    views.sort(key=lambda v: -v[1]["frames"])
    reported = list(made_of["conditions"]) if made_of["stage"] == "report" else []
    save_json(
        made_of | dict(name=place.name, scored_by=job.commit()),
        output / SCORES / IDENTITY,
    )
    context = multiprocessing.get_context("spawn")
    shared = (context.Lock(), place, output, reported, opens)
    with context.Pool(workers, Worker.begin, shared) as pool:
        for i, name in enumerate(pool.imap_unordered(Worker.score, views), 1):
            print(f"{i}/{len(views)} {name}", flush=True)


def drawn(text: str) -> Drawn:
    found = tuple(int(x) for x in text.split(","))
    if list(found) != sorted(set(found)):
        raise argparse.ArgumentTypeError("Expected steps in order, as in 4,8,12")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="command", required=True)
    make = stages.add_parser("generate")
    make.add_argument("stage", choices=STAGES)
    make.add_argument("run", metavar="RUN")
    make.add_argument("--training", choices=(NAME, PILOT), required=True)
    make.add_argument("--rule", choices=get_args(Displacements), required=True)
    make.add_argument("--drawn", type=drawn)
    make.add_argument("--second", type=drawn)
    make.add_argument(
        "--trial", action="store_true", help="the longest and the shortest view alone"
    )
    score = stages.add_parser("score")
    score.add_argument("name", help="of the directory of the generations")
    score.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])
    if args.command == "score":
        root = job.versions()
        opens = dict(
            inputs=root,
            frames=None,
            checkpoints=job.shared() / "ckpt",
            contacts=root / "events.json",
            feet=root / "feet.json",
        )
        on_cpus(directories() / args.name, output, args.workers, opens)
        return
    steps = load(args.training).steps
    found = conditions_of(args.stage, steps, args.rule, args.drawn, args.second)
    with ExitStack() as resources:
        on_the_gpu(
            output, args.training, args.run, args.stage, found, args.trial, resources
        )


if __name__ == "__main__":
    main()
