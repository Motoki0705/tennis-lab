"""The jobs of E035 and E036: the training with the check before it, and the evaluation.

To train, this process reads the grids once and holds them for its children. The first
child tries the real thing with a throwaway network, see ``allmatch.job``. The run starts
in the second one, and only if the first one has found nothing against it.

``smoke`` does both with few views, see ``scope``.

A training may hold several conditions, see ``config.TOGETHER``. All of them pass the
check, start and go on together, and each has a directory of its own among the outputs,
that reads like the outputs of a run of it alone. If one of them breaks down, a training
of another one alone goes on from there, with ``--trained-in``.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import shutil
import subprocess
import time
import traceback
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import replace
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.artifact_store import ArtifactStore
from src.utils.io import save_json

from ..allmatch.data import load_scored, load_views
from ..allmatch.inputs import AllMatchInputs
from ..allmatch.job import (
    REPORT,
    UPDATES,
    Kind,
    check_first,
    checked,
    job_end,
    job_memory,
    tell_stuck,
    time_the_run,
)
from ..allmatch.placement import HEADROOM, PLANNED, place
from ..evaluation.body import Body
from ..features import encoders
from ..features.backbones import backbone
from ..features.inputs import Row
from ..features.paths import shared_feature_directory
from ..models.feedback import LimbFK
from ..models.transformer import PlayerSlots
from ..redraw import raster
from ..redraw import scene as drawing
from ..redraw.body import Bodies
from ..redraw.film import VERSION as FRAMES
from ..redraw.film import Film, Frames
from ..redraw.marks import Marks
from ..training.data import Dataset, Example
from ..training.disk import SharedDisk, digest
from ..training.ending import RECORD_SECONDS, end_failed, guard, publish
from ..training.pinned import GB
from ..training.placement import PreparedData, spawn_and_join
from ..training.recovery import (
    VIDEO_RULES,
    Run,
    Subject,
    check_recovery,
    short_settings,
)
from ..training.runner import weights_finite
from ..training.saving import LAST, LOG
from ..training.snapshot import Watched, failures
from ..training.usage import watch
from . import curves as over_updates
from .config import (
    CONDITIONS,
    NAME,
    SMOKE,
    TOGETHER,
    Config,
    conditions_of,
    leading,
)
from .contacts import EventTable, all_views
from .data import Grids
from .geometry import Camera, PhysicalScene
from .network import SceneNetwork
from .objective import Redraw
from .order import Step, steps
from .packed import open_grids
from .pictures import draw_again, to_look_at
from .reading import measure
from .run import (
    WAITS,
    Condition,
    Learner,
    Parts,
    finished,
    monitor,
    require_same_update,
    resumable,
    train,
    updates,
)
from .schedule import Draw
from .scope import BUFFERS, Scope, compared, largest, scope_of
from .score import (
    CAUSES,
    EVERY,
    GEOMETRY_ONLY,
    LASTING,
    REGISTERED,
    Sampler,
    generate,
    generate_some,
)
from .some import planned as some_views
from .stored import LIMIT, compare
from .supply import OpenFilm
from .timing import USUAL, WORST, plan_of, players_of, work

# The largest update, with the encoder, the body, the frames and two grids beside it, and
# the weights, averages and optimizer state of another condition (2.3 GB).
GPU_FOR_THE_RUN = 72 * GB
# Two views and a packed one, see ``redraw.film``, and the copy of a checkpoint (2.2 GB).
BESIDE_THE_GRIDS = 7 * GB
ANOTHER_CONDITION = 3 * GB  # the copy of its checkpoint, and its modules
# Of every condition on the disk at a time. The check has the two whole runs, the one that
# it stops, and the one that goes on from there. The training has two on the way, the last
# one, and that of Drive from which it goes on.
CHECKPOINTS = 4
SAVING_RUNS = 3  # of the check: the two whole ones, and the one that it stops
BACKENDS = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
SUMMARY = "summary.json"
# Beside the outputs of an evaluation, see there.
ESTIMATES, PICTURES = "estimates", "pictures"
PEAKS = "peak_allocated", "peak_reserved"
DRAWN = (
    "step",
    "name",
    "flipped",
    "frames",
    "learning_rate",
    "draws",
    "redrawn",
    "updates_with_drawing",
    "tensors_without_gradient",
)


def trained_in(name: str) -> str:
    """The directory of the outputs of such trainings, see ``submit.sh``."""
    return "e035-train" if name in (NAME, SMOKE) else f"{name}-train"


def places(training: str) -> dict[str, str]:
    """Where the outputs of a training have the files of each of its conditions."""
    return {
        name: name if training in TOGETHER else "" for name in conditions_of(training)
    }


def configured(training: str) -> list[Config]:
    """The settings of its conditions. The first one leads, see ``config.leading``."""
    return [scope_of(name).cfg for name in conditions_of(training)]


def checkpoint_bytes(cfg: Config) -> int:
    """At most: the weights, their averages, and two states of an optimizer for each."""
    with torch.device("meta"):
        network = SceneNetwork(cfg)
    size: int = sum(p.numel() * p.element_size() for p in network.parameters())
    return (1 + len(cfg.ema_decays) + 2) * size


def shared() -> Path:
    return Path("/hpc_share") / os.environ["USER"]


def versions() -> Path:
    return shared() / "data/mono_scene_fm/allmatch-v1"


def drawn_by(real: Callable[..., Tensor]) -> Redraw:
    """Both sides call the same values by the same names."""

    def redraw(
        scene: PhysicalScene,
        camera: Camera,
        frames: Tensor,
        slots: PlayerSlots,
        marks: Marks | None = None,  # of the contacts, for ``rollout`` alone
    ) -> Tensor:
        result: Tensor = real(
            drawing.DrawnScene(**scene._asdict()),
            raster.Camera(*camera),
            frames,
            slots,
            marks,
        )
        return result

    return redraw


def nothing_is_drawn(*_: Any, **__: Any) -> Tensor:
    raise RuntimeError("This condition draws no estimate and encodes no frames")


def open_parts(
    identity: Row, device: torch.device, disk: SharedDisk, visual: bool = True
) -> Parts:
    """``identity`` is that of the dataset, which names the frames. Without ``visual``,
    neither the encoder nor the renderer is loaded."""
    checkpoints = shared() / "ckpt"
    frames = Frames(
        AllMatchInputs(versions() / "inputs"), shared_feature_directory(FRAMES)
    )
    if frames.identity() != identity["frames"]:
        raise ValueError("The frames are not those of the dataset")

    def film(rows: Sequence[Row]) -> Film:
        return Film(frames, rows, disk, device)

    if not visual:
        fk = LimbFK(checkpoints).to(device)
        return Parts(fk, nothing_is_drawn, film, nothing_is_drawn)
    return parts_from(checkpoints, shared() / "qwen4-4891/cache", film, device)


def parts_from(
    checkpoints: Path, cache: Path, film: OpenFilm, device: torch.device
) -> Parts:
    """``cache`` has the encoder and its code."""
    fk = LimbFK(checkpoints).to(device)
    config = backbone("vjepab")
    encoder, _ = encoders.load(config, cache)
    bodies = Bodies(checkpoints).to(device)
    faces, vertices = bodies.faces, len(bodies.model.v_template)
    real = drawing.Redraw(
        config,
        encoder.eval().requires_grad_(False).to(device),
        bodies,
        raster.CudaRasterizer(faces, vertices, device),
    )
    return Parts(fk, drawn_by(real), film, real.encode)


def frames_only(device: torch.device) -> Redraw:
    """The renderer of ``open_parts``, that leaves the drawn frames as they are."""
    bodies = Bodies(shared() / "ckpt").to(device)
    faces, vertices = bodies.faces, len(bodies.model.v_template)
    rasterizer = raster.CudaRasterizer(faces, vertices, device)
    nothing = nn.Identity().eval()
    real = drawing.Redraw(backbone("vjepab"), nothing, bodies, rasterizer)
    return drawn_by(real.draw)


def events_of(cfg: Config, identity: Row) -> EventTable | None:
    """For the conditions that learn the contacts: the version that their settings name."""
    if cfg.events is None:
        return None
    if cfg.events.table_sha256 is None:
        raise ValueError(f"{cfg.name}: no table of the contacts has been chosen")
    path = versions() / "events.json"
    return EventTable(path, cfg.events.table_sha256, identity["inputs_sha256"])


def to_train(
    training: str, data: Dataset, device: torch.device, resume: Sequence[Path] = ()
) -> list[Condition]:
    """The conditions, with the encoder in memory once. ``resume`` has a checkpoint of
    every one of them, or none."""
    cfgs = configured(training)
    parts = open_parts(data.identity, device, disk_of(data), leading(cfgs).visual)
    blind = replace(parts, redraw=nothing_is_drawn, encode=nothing_is_drawn)
    found = []
    for i, cfg in enumerate(cfgs):
        if (events := events_of(cfg, data.identity)) is not None:
            for part, views in dict(train=data.train, val=data.val).items():
                counts = all_views(events, views, cfg)
                print(f"Contacts of {part}: {json.dumps(counts)}", flush=True)
        own = replace(parts if cfg.visual else blind, events=events)
        where = places(training)[cfg.name]
        found.append(Condition(cfg, own, where, resume[i] if resume else None))
    return found


def disk_of(data: Dataset) -> SharedDisk:
    """The one of this process: every read of the job has to pass it."""
    disk: SharedDisk
    (disk,) = {e.disk.disk for e in [*data.train, *data.val] if e.disk is not None}
    return disk


def hardest(cfg: Config, views: Sequence[Example]) -> list[Step]:
    """The largest updates, with all draws redrawn and with a usual mix of them."""
    found = largest([(e.frames, players_of(e)) for e in views])
    return [
        Step(0, view, mirrored, plan_of(cfg, kinds))
        for view in found
        for mirrored, kinds in ((False, WORST), (True, USUAL))
    ]


def estimate(
    cfg: Config,
    data: Dataset,
    films: Sequence[int],
    rows: Sequence[Row],
    seconds: float,
) -> Row:
    """Mean seconds of an update of the run, from its first ones.

    These have other lengths and another share of drawings than all updates of the run,
    which are known. So their seconds are fitted by ``timing.work``, for which every kind
    of draw and the length count, and the fit is asked for all updates.

    The reads go on beside the updates. If their bytes need longer at the speed that was
    measured, they decide. ``films`` are the stored bytes of the frames of every view.
    """
    count = len(data.train) // 2
    x, y = [], []
    for row in rows:
        plan = [Draw(d["s"], d["kind"], (), ()) for d in row["draws"]]
        x.append(work(cfg, row["frames"], plan))
        y.append(row["seconds"])
    fitted = np.linalg.lstsq(np.array(x), np.array(y), rcond=None)[0]
    between = (seconds - sum(y)) / len(y)  # updates: the log of the check

    total, size, redrawn = np.zeros(len(fitted)), 0, 0
    for step in islice(steps(cfg, count), cfg.total):
        example = data.train[step.view + count * step.mirrored]
        total += work(cfg, example.frames, step.draws)
        size += 0 if example.disk is None else example.disk.nbytes
        size += films[step.view] * step.redrawn
        redrawn += step.redrawn
    by_work = float(fitted @ total) / cfg.total + between

    first, last = rows[0], rows[-1]
    read = last["read_bytes"] - first["read_bytes"]
    busy = last["read_busy_seconds"] - first["read_busy_seconds"]
    if size and not (read > 0 and busy > 0):
        raise ValueError("No read between the first updates to measure the disk by")
    by_reads = size / cfg.total * busy / read if size else 0.0
    if not 0 < max(by_work, by_reads) < np.inf:
        raise ValueError(f"No usable estimate: {by_work} and {by_reads} seconds")
    return dict(
        update_seconds=max(by_work, by_reads),
        update_seconds_by_work=by_work,
        update_seconds_by_reads=by_reads,
        disk_bytes_per_update=size / cfg.total,
        read_mb_per_s=read / 1e6 / busy if busy else None,
        redrawn_share=dict(
            timed=sum(row["redrawn"] for row in rows) / len(rows),
            run=redrawn / cfg.total,
        ),
    )


def as_one(rows: Sequence[Row]) -> Row:
    """An update of all conditions, with its whole time. Each of ``rows`` has the wait."""
    first, *others = rows
    waited = sum(first[key] for key in WAITS)
    peaks = {k: max(r[k] for r in rows) for k in PEAKS if k in first}
    seconds = first["seconds"] + sum(row["seconds"] - waited for row in others)
    return first | peaks | dict(seconds=seconds, beside=others)


def attempt(
    conditions: Sequence[Condition], data: Dataset, device: torch.device
) -> tuple[Row, list[Row]]:
    """The time that the run needs, and every update of the throwaway networks."""
    count, disk = len(data.train) // 2, disk_of(data)
    cfg = leading([c.cfg for c in conditions])
    learners = [Learner(c.cfg, data, device, c.parts) for c in conditions]
    film = conditions[0].parts.film([e.row for e in data.train[:count]])
    if not isinstance(film, Film):
        raise TypeError("The estimate needs the stored sizes of the frames")
    sizes = [sum(film.frames.record(row)["sizes"]) for row in film.rows]

    def advance(order: Iterable[Step]) -> Iterator[Row]:
        # Its own numbers, but the views and the draws of the run.
        done = learners[0].updater.done
        planned = [s._replace(done=done + i) for i, s in enumerate(order)]
        for rows in updates(learners, data, lambda: planned, film):
            yield as_one(rows) | dict(
                read_bytes=disk.bytes, read_busy_seconds=disk.busy_seconds()
            )

    first = list(islice(steps(cfg, count), UPDATES))
    timing, rows = time_the_run(
        cfg,
        data,
        advance,
        hardest(cfg, data.train[:count]),
        first.__getitem__,
        lambda: all(weights_finite(x.updater.network) for x in learners),
        lambda: monitor(learners, data.val),
        functools.partial(estimate, cfg, data, sizes),
    )
    waited = sum(row["film_wait_seconds"] for row in rows)
    return timing | dict(film=dict(film.totals, wait_seconds=waited)), rows


def fixed_state(state: Row) -> Row:
    """The parts of a checkpoint that must be the same bit for bit."""
    muon, adamw = state["optimizer"]["muon"], state["optimizer"]["adamw"]
    return {
        "update number": state["step"],
        "updates with a drawing": state["updates_with_drawing"],
        "noise generator": state["rng"],
        "dropout generator": state["dropout_rng"],
        "optimizer settings": [muon["param_groups"], adamw["param_groups"]],
        "optimizer update numbers": [float(s["step"]) for s in adamw["state"].values()],
    }


def measured_state(run: Run) -> dict[str, list[Tensor]]:
    """The parts that a GPU may not repeat exactly."""
    optimizer = run.state["optimizer"]
    muon, adamw = (list(optimizer[k]["state"].values()) for k in ("muon", "adamw"))
    return dict(
        loss=[torch.tensor(row["train"]["total"]).double() for row in run.rows],
        model=list(run.state["model"].values()),
        muon_momentum=[s["momentum_buffer"] for s in muon],
        adamw_mean=[s["exp_avg"] for s in adamw],
        adamw_square=[s["exp_avg_sq"] for s in adamw],
        **{
            f"average_{name}": list(copy.values())
            for name, copy in run.state["averages"].items()
        },
    )


def recover(
    conditions: Sequence[Condition],
    data: Dataset,
    device: torch.device,
    directory: Path,
) -> Row:
    """``check_recovery`` chooses among the views as they are. Each comes twice then.

    Three of its runs save a checkpoint on the way. It must hold its own update.
    """
    count = len(data.train) // 2
    mirrored = {e.name: e for e in data.train[count:]}
    changes = short_settings()
    checkpoints: list[Row] = []

    def short(
        _: Config,
        chosen: Dataset,
        store: ArtifactStore,
        commit: str,
        device: torch.device,
        *resume: Path,
    ) -> None:
        both = [*chosen.train, *(mirrored[e.name] for e in chosen.train)]
        shortened = [
            replace(
                c,
                cfg=c.cfg.model_copy(update=changes),
                resume=resume[i] if resume else None,
            )
            for i, c in enumerate(conditions)
        ]
        saving = functools.partial(Watched, found=checkpoints)
        train(shortened, replace(chosen, train=both), store, commit, device, saving)

    subject = Subject(
        short,
        changes,
        VIDEO_RULES,
        lambda row: {key: row[key] for key in DRAWN},
        fixed_state,
        measured_state,
        tuple(c.place for c in conditions),
    )
    data = replace(data, train=data.train[:count])
    cfg = leading([c.cfg for c in conditions])
    found = check_recovery(cfg, data, device, directory, subject)
    reasons = [*found["failures"], *failures(checkpoints, SAVING_RUNS)]
    return found | dict(failed=bool(reasons), failures=reasons, checkpoints=checkpoints)


def kind(training: str) -> Kind:
    """For the process of the check. It loads the encoder once."""
    made: list[Condition] = []

    def conditions(data: Dataset, device: torch.device) -> list[Condition]:
        if not made:
            made.extend(to_train(training, data, device))
        return made

    # The settings that the check itself reads are the same for all of the conditions.
    return Kind(
        lambda name, data: leading(configured(name)),
        lambda cfg, data, device: attempt(conditions(data, device), data, device),
        lambda cfg, data, device, directory: recover(
            conditions(data, device), data, device, directory
        ),
    )


def compare_stored(output: Path, name: str, disk: SharedDisk) -> None:
    """A process of its own, so that its encoder leaves the GPU. See ``stored``."""
    from ..scripts.flow import gpu_device

    found: list[Row] = []

    def save(reasons: list[str]) -> None:
        save_json(
            dict(
                passed=not reasons,
                reasons=reasons,
                stored_features_limit=LIMIT,
                stored_features=found,
            ),
            output / REPORT,
        )

    save(["the comparison with the stored features did not reach its end"])
    try:
        device, scope = gpu_device(), scope_of(name)
        data = scope.views(versions())
        grids = Grids(data, scope.cfg)
        rows = compared(data.original_rows()[0], scope.compare_longest)
        with sdpa_kernel(BACKENDS):
            parts = open_parts(data.identity(grids), device, disk)
            found.extend(compare(data, grids, rows, parts, disk, device))
    except Exception as exc:
        save([why(exc)])
        raise
    save(
        [
            f"stored features: {row['name']}, flipped={row['flipped']}: "
            f"{row['largest_relative_difference']}, and the limit is {LIMIT}"
            for row in found
            if not row["passed"]
        ]
    )


def commit() -> str:
    found = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)
    return str(found.strip())


def about(
    stage: str, cfg: Config, identity: Row, run: str | None, began_in: str
) -> Row:
    """``run`` was one of ``began_in``, if this one needs a checkpoint."""
    return dict(
        experiment=cfg.name,
        stage=stage,
        commit=commit(),
        config=cfg.record(),
        dataset=identity,
        job=os.environ["LSB_JOBID"],
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
        source_run=run,
        source_training=began_in if run is not None else None,
    )


def run_the_training(
    output: Path,
    prepared: PreparedData,
    name: str,
    resume: str | None,
    began_in: str,
    checkpoints: Sequence[Path],
) -> None:
    """The process of the run. ``checkpoints`` are those of the run ``resume``."""
    from ..scripts.flow import gpu_device, store

    start, device = time.monotonic(), gpu_device()
    cfgs, scope = configured(name), scope_of(conditions_of(name)[0])
    with ExitStack() as stack:
        data, placement = stack.enter_context(prepared.worker(device))
        stack.enter_context(sdpa_kernel(BACKENDS))
        usage = stack.enter_context(watch(device))
        found = [
            about("train", cfg, data.identity, resume, began_in)
            | dict(placement=placement)
            for cfg in cfgs
        ]
        for info in found:
            print(json.dumps(info), flush=True)
        remote = os.environ["TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT"]
        archive = store(output, remote, scope.archive)
        conditions = to_train(name, data, device, checkpoints)
        results = train(conditions, data, archive, found[0]["commit"], device)
        shared = dict(memory=dict(usage), seconds=time.monotonic() - start)
        for info, c, result in zip(found, conditions, results, strict=True):
            save_json(info | dict(result=result, **shared), output / c.place / SUMMARY)


def why(exc: Exception) -> str:
    return "".join(traceback.format_exception_only(exc)).strip()


def planned(scope: Scope, memory: int) -> int:
    ram: int = memory - HEADROOM if scope.ram is None else scope.ram
    return ram


def training(
    output: Path,
    name: str,
    resume: str | None,
    began_in: str,
    resources: ExitStack,
) -> None:
    """To go on from the run ``resume``, which was one of ``began_in``: of ``name`` itself,
    or of several conditions with this one among them."""
    from ..scripts.flow import fetch_from, gpu_device, run_directory

    cfgs, scope = configured(name), scope_of(conditions_of(name)[0])
    cfg = leading(cfgs)
    for each in cfgs:
        print(f"{each.name}: {each.total} updates", flush=True)  # else nothing is read
    device, start, ends = gpu_device(), time.monotonic(), job_end()
    disk = SharedDisk()
    # For the children too, until ``resources`` are closed.
    resources.enter_context(guard(disk.progress, tell_stuck(disk)))
    data = scope.views(versions())
    data.require_all()
    grids = open_grids(data, cfg)

    def end(reason: str, check: Row | None = None, **found: object) -> None:
        """``check`` replaces the report of a check that had found nothing by then."""

        def records() -> None:
            if check is not None:
                save_json(check, output / REPORT)
            report = dict(stage="train", failed=True, reason=reason, **found)
            publish([*checked(output), save_json(report, output / "failed.json")])

        end_failed(records, reason, RECORD_SECONDS)

    # What can stop the job comes before it reads the grids, which takes half an hour.
    needed = CHECKPOINTS * sum(map(checkpoint_bytes, cfgs))
    free = shutil.disk_usage(run_directory()).free
    room = f"{needed / 1e9:.1f} GB for checkpoints, {free / 1e9:.1f} GB are free"
    print(room, flush=True)
    if free < needed:
        end(f"{name} did not start: it needs {room}")
    for each in cfgs:
        if (events := events_of(each, data.identity(grids))) is not None:
            train_rows, val_rows = data.original_rows()
            events.require([*train_rows, *val_rows])
    checkpoints = []
    if resume is not None:
        temp = resources.enter_context(TemporaryDirectory(dir=run_directory()))
        began = places(began_in)
        for own in (began[each.name] for each in cfgs):
            path = fetch_from(
                Path(temp) / own, resume, trained_in(began_in), own, disk.progress
            )
            print(f"Checkpoint: {path}", flush=True)
            checkpoints.append(path)
        try:
            done = [
                resumable(path, each, data.identity(grids), commit(), device)["step"]
                for path, each in zip(checkpoints, cfgs, strict=True)
            ]
            require_same_update(list(zip(cfgs, done, strict=True)))
        except ValueError as exc:
            end(f"{name} did not go on: {exc}")
    code = spawn_and_join(compare_stored, output, conditions_of(name)[0], disk)
    report: Row = dict(passed=False, reasons=["the comparison did not begin"])
    if (output / REPORT).exists():
        report = json_object((output / REPORT).read_bytes(), "check")
    if code or not report["passed"]:
        reasons = [*report["reasons"], *([f"exit code {code}"] if code else [])]
        end(f"{name} did not start: {'; '.join(reasons)}")

    memory, held = job_memory()
    try:
        prepared = place(
            data,
            grids,
            disk,
            device,
            resources,
            start=start,
            ends=ends,
            gpu=0,
            ram=planned(scope, memory),
            beside=BESIDE_THE_GRIDS + ANOTHER_CONDITION * (len(cfgs) - 1),
            job=memory,
            held=held,
            gpu_for_the_run=GPU_FOR_THE_RUN,
            buffers=BUFFERS,
        )
    except Exception as exc:
        traceback.print_exc()
        failed = report | dict(passed=False, reasons=[why(exc)])
        end(f"{name} did not get its grids: {why(exc)}", failed)
    print(json.dumps(prepared.summary()), flush=True)

    # A run that goes on has passed the rest of the check already.
    if resume is None:
        known = {k: v for k, v in report.items() if k.startswith("stored_")}
        own_kind = functools.partial(kind, name)
        check = check_first(name, output, prepared, own_kind, known)
        if not check["passed"]:
            end(f"{name} did not start: {'; '.join(check['reasons'])}")
    if code := spawn_and_join(
        run_the_training, output, prepared, name, resume, began_in, checkpoints
    ):
        end(f"{name} ended early", returncode=code)


def kept_at(run: str, updates: int) -> Path:
    """A checkpoint that ``run`` has replaced since. It was brought back by hand."""
    return versions().parent / "kept-checkpoints" / run / f"step-{updates}.ckpt"


def on_the_way(run: str, updates: int, sha256: str) -> Path:
    path = kept_at(run, updates)
    if (found := file_sha256(path)) != sha256:
        raise ValueError(f"{path.name}: {found}, not {sha256}")
    return path


def evaluation(
    output: Path,
    name: str,
    run: str,
    which: str,
    began_in: str,
    resources: ExitStack,
    beside: str | None = None,
    at: tuple[int, str] | None = None,
    generation: str | None = None,
) -> None:
    """``which`` samplers: the first one of the scope (``main``), ``all`` of them, or
    ``geometry``: ``GEOMETRY_ONLY`` and the first one again. That has to come out as in
    the evaluation that ``geometry`` is compared with, see ``visual``. ``beside`` is the
    run of that evaluation. Of its views to look at, the drawn frames stay as well.
    ``causes`` are those of ``CAUSES``, and then ``EVERY`` for the views of ``some``. What
    one of them has made is among the outputs before the next one begins. ``lasting`` are
    those of ``LASTING``, and ``chosen`` is the one of them with the name ``generation``.

    ``run`` was one of ``began_in``: of the condition itself, or of several with it
    among them. ``at`` takes its weights after fewer updates, with their digest.

    The estimates of every step stay, see ``score``. What is among the outputs goes to
    Drive before the job gives the GPU back. The estimates would take minutes, and the
    drawn frames show the players. Both stay in the directory of the run on the server."""
    from ..scripts.flow import fetch_from, gpu_device, run_directory

    start, device, scope = time.monotonic(), gpu_device(), scope_of(name)
    cfg = scope.cfg
    disk = SharedDisk()
    resources.enter_context(guard(disk.progress, tell_stuck(disk)))
    resources.enter_context(sdpa_kernel(BACKENDS))
    data = scope.views(versions())
    data.require_all()
    # What is missing or wrong here should not wait for the grids.
    runs = run_directory().parent
    shown = to_look_at(runs / beside / output.name, run) if beside else set()
    some = some_views(data.scored_rows()) if which == "causes" else []
    early = on_the_way(run, *at) if at else None
    grids = open_grids(data, cfg)
    sets = {
        part: load_scored(data, grids, part, disk).open().val
        for part in data.scored_rows()
    }
    identity = data.identity(grids)
    temp = resources.enter_context(TemporaryDirectory(dir=run_directory()))
    place = places(began_in)[name]
    checkpoint = early or fetch_from(
        Path(temp), run, trained_in(began_in), place, disk.progress
    )
    network, stats, saved = finished(
        checkpoint, cfg, identity, device, cfg.scored_ema, at[0] if at else None
    )
    if at:
        path = runs / run / output.name / place / "config.json"
        trained = json_object(path.read_bytes(), "config")["commit"]
        if saved["commit"] != trained:
            raise ValueError(f"{checkpoint.name}: of {saved['commit']}, not {trained}")
    body, body_sha256 = Body.load(shared() / "ckpt", device)
    info = about("evaluate", cfg, identity, run, began_in) | dict(
        source_sha256=file_sha256(checkpoint),
        training_commit=saved["commit"],
        updates=saved["step"],
        generation_weights=f"ema {cfg.scored_ema}",
        body_sha256=body_sha256,
    )
    print(json.dumps(info), flush=True)
    parts = open_parts(identity, device, disk, cfg.visual)
    if which == "causes":
        info |= dict(planned=[s.name for group in CAUSES for s in group], result={})
        info["some"] = dict(sampler=EVERY.name, views=[file for _, file in some])
        for group in CAUSES:
            info["result"] |= generate(network, stats, sets, parts, body, output, group)
            save_json(info["result"], output / "samplers.json")
            info["seconds"] = time.monotonic() - start
            save_json(info, output / SUMMARY)
        views = {e.row["file"]: e for own in sets.values() for e in own}
        chosen = [(part, views[file]) for part, file in some]
        generate_some(network, stats, chosen, parts, body, output, EVERY)
        save_json(info | dict(seconds=time.monotonic() - start), output / SUMMARY)
        return
    samplers: tuple[Sampler, ...] = dict(
        main=scope.samplers[:1],
        all=scope.samplers,
        geometry=(REGISTERED, GEOMETRY_ONLY),
        lasting=LASTING,
        chosen=tuple(s for s in LASTING if s.name == generation),
    )[which]
    if which in ("lasting", "chosen"):
        # The generations of match_001 are complete, and can be read, long before the end.
        info |= dict(planned=[s.name for s in samplers], result={})
        save_json(info, output / SUMMARY)
    seen = run_directory() / ESTIMATES
    info["result"] = generate(network, stats, sets, parts, body, output, samplers, seen)
    info["seconds"] = time.monotonic() - start
    save_json(info, output / SUMMARY)
    if beside:  # The scores are complete, whatever happens to the movies.
        few = {k: [e for e in v if e.row["file"] in shown] for k, v in sets.items()}
        drawn = draw_again(
            few,
            parts,
            frames_only(device),
            device,
            seen / REGISTERED.name,
            run_directory() / PICTURES,
        )
        save_json(drawn, output / f"{PICTURES}.json")


def curves(output: Path, name: str, run: str, resources: ExitStack) -> None:
    """Why the validation of ``run`` got worse, from its weights on the way and its last
    ones, see ``curves``. Leaves numbers only."""
    from ..scripts.flow import fetch_from, gpu_device, run_directory

    start, device, scope = time.monotonic(), gpu_device(), scope_of(name)
    cfg, plan = scope.cfg, over_updates.planned()
    if (run, name) != (plan.training, NAME):
        raise ValueError(f"The kept weights are those of {plan.training}, {NAME}")
    disk = SharedDisk()
    resources.enter_context(guard(disk.progress, tell_stuck(disk)))
    resources.enter_context(sdpa_kernel(BACKENDS))
    usage = resources.enter_context(watch(device))
    trained = run_directory().parent / run / output.name
    commit_then = json_object((trained / "config.json").read_bytes(), "config")[
        "commit"
    ]
    log_sha256 = file_sha256(trained / LOG)
    if (commit_then, log_sha256) != (plan.commit, plan.log_sha256):
        raise ValueError(f"{run} has another commit or log: {commit_then} {log_sha256}")
    absent = [
        str(w.updates)
        for w in plan.weights
        if w.updates != cfg.total and not kept_at(run, w.updates).is_file()
    ]
    if absent:
        raise FileNotFoundError(f"No weights of {run} after {', '.join(absent)}")
    data = scope.views(versions())
    data.require_all()
    sets = over_updates.chosen(data)
    grids = open_grids(data, cfg)
    identity = data.identity(grids)
    temp = resources.enter_context(TemporaryDirectory(dir=run_directory()))

    def files() -> Iterator[tuple[over_updates.Kept, Path]]:
        for kept in plan.weights:
            if kept.updates == cfg.total:
                path = fetch_from(
                    Path(temp), run, trained_in(name), None, disk.progress
                )
            else:
                path = kept_at(run, kept.updates)
            if (found := digest(path, disk)) != kept.sha256:
                raise ValueError(f"{path.name}: {found}, not {kept.sha256}")
            yield kept, path

    weights, stats = over_updates.load_weights(
        files(), plan.commit, cfg, identity, device
    )
    examples = {
        e.row["file"]: e
        for rows in sets.values()
        for e in load_views(data, grids, rows, disk).open().val
    }
    order = over_updates.mixed(sets)
    info = about("curves", cfg, identity, run, name) | dict(
        plan=json_object(over_updates.PLAN.read_bytes(), "plan"),
        training_commit=plan.commit,
        averaged_weights=f"ema {cfg.scored_ema}",
        views={k: [r["file"] for r in rows] for k, rows in sets.items()},
        order=[row["file"] for _, row in order],
    )
    save_json(info, output / "about.json")
    print(json.dumps({k: len(rows) for k, rows in sets.items()}), flush=True)
    prepared = time.monotonic() - start
    _, watchers = data.original_rows()
    took = over_updates.measure(
        [examples[row["file"]] for row in watchers],
        [(part, examples[row["file"]]) for part, row in order],
        weights,
        stats,
        open_parts(identity, device, disk, visual=False),
        trained / LOG,
        output,
        device,
    )
    info |= dict(
        prepared_seconds=prepared,
        **took,
        seconds=time.monotonic() - start,
        memory=dict(usage),
        disk=disk.totals(),
    )
    save_json(info, output / SUMMARY)


def reading_speed(output: Path, resources: ExitStack) -> None:
    """Of what the run leaves on the disk and the trial has not read."""
    from ..scripts.flow import gpu_device

    disk = SharedDisk()
    resources.enter_context(guard(disk.progress, tell_stuck(disk)))
    few = scope_of(SMOKE).views(versions())
    known = [*few.training_rows(), *few.scored_rows().values()]
    run = scope_of(NAME)
    found = measure(
        run.cfg,
        run.views(versions()),
        PLANNED - BESIDE_THE_GRIDS,
        {row["file"] for rows in known for row in rows},
        disk,
        gpu_device(),
    )
    save_json(dict(rounds=found), output / "reading.json")


def alone(stage: Callable[..., None], *arguments: Any) -> None:
    """The process of a stage of the trial."""
    with ExitStack() as resources:
        stage(*arguments, resources)


def trial(output: Path) -> None:
    """The training with few views. Then the speed of the disk, and the evaluation.

    Neither of these two needs the other, so both run, and the trial fails if one does.
    The supervisor of the job sends what is left here after a success only. The weights
    go before that.
    """
    with ExitStack() as resources:
        training(output, SMOKE, None, SMOKE, resources)
    stages: dict[Callable[..., None], tuple[Any, ...]] = {
        reading_speed: (output,),
        evaluation: (output / "evaluation", SMOKE, output.parent.name, "all", SMOKE),
    }
    codes = {
        stage.__name__: spawn_and_join(alone, stage, *arguments)
        for stage, arguments in stages.items()
    }
    for path in (output / LAST.parent).glob(f"*{LAST.suffix}"):
        path.unlink()
    failed = {name: code for name, code in codes.items() if code}
    if failed:
        reason = f"the trial failed, exit codes {failed}"

        def records() -> None:
            save_json(dict(failed=True, reason=reason), output / "failed.json")
            publish(sorted(output.iterdir()))

        end_failed(records, reason, RECORD_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    begin_or_go_on = stages.add_parser("train")
    begin_or_go_on.add_argument("name", choices=(*CONDITIONS, *TOGETHER))
    begin_or_go_on.add_argument("--resume", metavar="RUN_ID")
    evaluate = stages.add_parser("evaluate")
    evaluate.add_argument("name", choices=CONDITIONS)
    evaluate.add_argument("run", metavar="RUN_ID")
    evaluate.add_argument(
        "samplers",
        choices=("main", "all", "geometry", "causes", "lasting", "chosen"),
        help="the registered sampler alone, or also other steps and drawings, or that "
        "without its drawings, or those that ask where the gain of a drawing goes, or "
        "those that try to keep it, or the one of these that E035 has chosen",
    )
    evaluate.add_argument(
        "--generation",
        choices=[s.name for s in LASTING],
        help="with chosen: which one. The rule for it is in E036.md",
    )
    evaluate.add_argument(
        "--beside",
        metavar="RUN_ID",
        help="with geometry: the evaluation of the same weights with all samplers",
    )
    evaluate.add_argument(
        "--at",
        nargs=2,
        metavar=("UPDATES", "SHA256"),
        help="with main: the weights that were kept after fewer updates",
    )
    for stage in (begin_or_go_on, evaluate):
        stage.add_argument(
            "--trained-in",
            choices=TOGETHER,
            help="the training of RUN_ID, if it had other conditions beside this one",
        )
    get_worse = stages.add_parser("curves", help="see curves.py")
    get_worse.add_argument("name", choices=CONDITIONS)
    get_worse.add_argument("run", metavar="RUN_ID")
    stages.add_parser("smoke")
    args = parser.parse_args()
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])
    if args.stage == "smoke":
        trial(output)
        return
    if args.stage == "curves":
        with ExitStack() as resources:
            curves(output, args.name, args.run, resources)
        return
    began_in = args.trained_in or args.name
    if args.trained_in and args.name not in conditions_of(began_in):
        parser.error(f"{began_in} does not train {args.name}")
    with ExitStack() as resources:
        if args.stage == "train":
            if args.trained_in and args.resume is None:
                parser.error("--trained-in needs --resume")
            training(output, args.name, args.resume, began_in, resources)
        else:
            if args.samplers != "main" and not scope_of(args.name).cfg.visual:
                parser.error(f"{args.name} draws nothing: main is all that there is")
            if (args.samplers == "geometry") != (args.beside is not None):
                parser.error("geometry and --beside belong together")
            if args.at and args.samplers != "main":
                parser.error("--at goes with main")
            if (args.samplers == "chosen") != (args.generation is not None):
                parser.error("chosen and --generation belong together")
            if args.samplers == "chosen" and args.name == NAME:
                parser.error(f"{NAME} makes all of them at once, with lasting")
            at = (int(args.at[0]), args.at[1]) if args.at else None
            which = args.samplers
            evaluation(
                output,
                args.name,
                args.run,
                which,
                began_in,
                resources,
                args.beside,
                at,
                args.generation,
            )


if __name__ == "__main__":
    main()
