"""The jobs of E035 and E036: the training with the check before it, and the evaluation.

To train, this process reads the grids once and holds them for its children. The first
child tries the real thing with a throwaway network, see ``allmatch.job``. The run starts
in the second one, and only if the first one has found nothing against it.

``smoke`` does both with few views, see ``scope``.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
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
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.io import save_json

from ..allmatch.data import load_scored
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
from ..training.data import Dataset, Example
from ..training.disk import SharedDisk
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
from ..training.saving import LAST
from ..training.usage import watch
from .config import CONDITIONS, NAME, SMOKE, Config
from .contacts import EventTable, all_views
from .data import Grids
from .geometry import Camera, PhysicalScene
from .objective import Redraw
from .order import Step, steps
from .reading import measure
from .run import Parts, begin, finished, monitor, resumable, train, updates
from .schedule import Draw
from .scope import BUFFERS, Scope, compared, largest, scope_of
from .score import generate
from .stored import LIMIT, compare
from .timing import USUAL, WORST, plan_of, players_of, work

# The largest update, with the encoder, the body, the frames and two grids beside it.
GPU_FOR_THE_RUN = 72 * GB
# Two views and a packed one, see ``redraw.film``, and the copy of a checkpoint (2.2 GB).
BESIDE_THE_GRIDS = 7 * GB
BACKENDS = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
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


def shared() -> Path:
    return Path("/hpc_share") / os.environ["USER"]


def versions() -> Path:
    return shared() / "data/mono_scene_fm/allmatch-v1"


def drawn_by(real: drawing.Redraw) -> Redraw:
    """Both sides call the same values by the same names."""

    def redraw(
        scene: PhysicalScene, camera: Camera, frames: Tensor, slots: PlayerSlots
    ) -> Tensor:
        result: Tensor = real(
            drawing.DrawnScene(**scene._asdict()),
            raster.Camera(*camera),
            frames,
            slots,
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

    fk = LimbFK(checkpoints).to(device)
    if not visual:
        return Parts(fk, nothing_is_drawn, film, nothing_is_drawn)
    config = backbone("vjepab")
    encoder, _ = encoders.load(config, shared() / "qwen4-4891/cache")
    bodies = Bodies(checkpoints).to(device)
    faces, vertices = bodies.faces, len(bodies.model.v_template)
    real = drawing.Redraw(
        config,
        encoder.eval().requires_grad_(False).to(device),
        bodies,
        raster.CudaRasterizer(faces, vertices, device),
    )
    return Parts(fk, drawn_by(real), film, real.encode)


def events_of(cfg: Config, identity: Row) -> EventTable | None:
    """For the conditions that learn the contacts: the version that their settings name."""
    if cfg.events is None:
        return None
    if cfg.events.table_sha256 is None:
        raise ValueError(f"{cfg.name}: no table of the contacts has been chosen")
    path = versions() / "events.json"
    return EventTable(path, cfg.events.table_sha256, identity["inputs_sha256"])


def to_train(cfg: Config, data: Dataset, device: torch.device) -> Parts:
    if (events := events_of(cfg, data.identity)) is not None:
        for part, views in dict(train=data.train, val=data.val).items():
            found = all_views(events, views, cfg)
            print(f"Contacts of {part}: {json.dumps(found)}", flush=True)
    parts = open_parts(data.identity, device, disk_of(data), cfg.visual)
    return replace(parts, events=events)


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


def attempt(
    cfg: Config, data: Dataset, device: torch.device, parts: Parts
) -> tuple[Row, list[Row]]:
    """The time that the run needs, and every update of the throwaway network."""
    count, disk = len(data.train) // 2, disk_of(data)
    updater, _ = begin(cfg, data, device, parts)
    film = parts.film([e.row for e in data.train[:count]])
    if not isinstance(film, Film):
        raise TypeError("The estimate needs the stored sizes of the frames")
    sizes = [sum(film.frames.record(row)["sizes"]) for row in film.rows]

    def advance(order: Iterable[Step]) -> Iterator[Row]:
        # Its own numbers, but the views and the draws of the run.
        planned = [s._replace(done=updater.done + i) for i, s in enumerate(order)]
        for row in updates(updater, data, lambda: planned, film):
            yield row | dict(
                read_bytes=disk.bytes, read_busy_seconds=disk.busy_seconds()
            )

    first = list(islice(steps(cfg, count), UPDATES))
    timing, rows = time_the_run(
        cfg,
        data,
        advance,
        hardest(cfg, data.train[:count]),
        first.__getitem__,
        lambda: weights_finite(updater.network),
        lambda: monitor(updater.network, updater.stats, data.val, device, parts),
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
    cfg: Config, data: Dataset, device: torch.device, directory: Path, parts: Parts
) -> Row:
    """``check_recovery`` chooses among the views as they are. Each comes twice then."""
    count = len(data.train) // 2
    mirrored = {e.name: e for e in data.train[count:]}

    def short(cfg: Config, chosen: Dataset, *args: Any, **kwargs: Any) -> Row:
        both = [*chosen.train, *(mirrored[e.name] for e in chosen.train)]
        return train(cfg, replace(chosen, train=both), *args, parts=parts, **kwargs)

    subject = Subject(
        short,
        short_settings(),
        VIDEO_RULES,
        lambda row: {key: row[key] for key in DRAWN},
        fixed_state,
        measured_state,
    )
    data = replace(data, train=data.train[:count])
    return check_recovery(cfg, data, device, directory, subject)


def kind() -> Kind:
    """For the process of the check. It loads the encoder once."""
    made: list[Parts] = []

    def parts(cfg: Config, data: Dataset, device: torch.device) -> Parts:
        if not made:
            made.append(to_train(cfg, data, device))
        return made[0]

    return Kind(
        lambda name, data: scope_of(name).cfg,
        lambda cfg, data, device: attempt(cfg, data, device, parts(cfg, data, device)),
        lambda cfg, data, device, directory: recover(
            cfg, data, device, directory, parts(cfg, data, device)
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


def about(stage: str, cfg: Config, identity: Row, run: str | None) -> Row:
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
    )


def run_the_training(
    output: Path,
    prepared: PreparedData,
    name: str,
    resume: str | None,
    checkpoint: Path | None,
) -> None:
    """The process of the run. ``checkpoint`` is that of the run ``resume``."""
    from ..scripts.flow import gpu_device, store

    start, device, scope = time.monotonic(), gpu_device(), scope_of(name)
    cfg = scope.cfg
    with ExitStack() as stack:
        data, placement = stack.enter_context(prepared.worker(device))
        stack.enter_context(sdpa_kernel(BACKENDS))
        usage = stack.enter_context(watch(device))
        info = about("train", cfg, data.identity, resume) | dict(placement=placement)
        print(json.dumps(info), flush=True)
        remote = os.environ["TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT"]
        archive = store(output, remote, scope.archive)
        parts = to_train(cfg, data, device)
        info["result"] = train(
            cfg, data, archive, info["commit"], device, checkpoint, parts=parts
        )
        info.update(memory=dict(usage), seconds=time.monotonic() - start)
        save_json(info, output / "summary.json")


def why(exc: Exception) -> str:
    return "".join(traceback.format_exception_only(exc)).strip()


def planned(scope: Scope, memory: int) -> int:
    ram: int = memory - HEADROOM if scope.ram is None else scope.ram
    return ram


def training(output: Path, name: str, resume: str | None, resources: ExitStack) -> None:
    from ..scripts.flow import fetch_from, gpu_device, run_directory

    scope = scope_of(name)
    cfg = scope.cfg
    print(f"{name}: {cfg.total} updates", flush=True)  # else nothing is read
    device, start, ends = gpu_device(), time.monotonic(), job_end()
    disk = SharedDisk()
    # For the children too, until ``resources`` are closed.
    resources.enter_context(guard(disk.progress, tell_stuck(disk)))
    data = scope.views(versions())
    data.require_all()
    grids = Grids(data, cfg)

    def end(reason: str, check: Row | None = None, **found: object) -> None:
        """``check`` replaces the report of a check that had found nothing by then."""

        def records() -> None:
            if check is not None:
                save_json(check, output / REPORT)
            report = dict(stage="train", failed=True, reason=reason, **found)
            publish([*checked(output), save_json(report, output / "failed.json")])

        end_failed(records, reason, RECORD_SECONDS)

    # What can stop the job comes before it reads the grids, which takes half an hour.
    if (events := events_of(cfg, data.identity(grids))) is not None:
        train_rows, val_rows = data.original_rows()
        events.require([*train_rows, *val_rows])
    checkpoint = None
    if resume is not None:
        temp = resources.enter_context(TemporaryDirectory(dir=run_directory()))
        checkpoint = fetch_from(
            Path(temp), resume, trained_in(name), progress=disk.progress
        )
        print(f"Checkpoint: {checkpoint}", flush=True)
        try:
            resumable(checkpoint, cfg, data.identity(grids), commit(), device)
        except ValueError as exc:
            end(f"{name} did not go on: {exc}")
    code = spawn_and_join(compare_stored, output, name, disk)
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
            beside=BESIDE_THE_GRIDS,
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
        check = check_first(name, output, prepared, kind, known)
        if not check["passed"]:
            end(f"{name} did not start: {'; '.join(check['reasons'])}")
    if code := spawn_and_join(
        run_the_training, output, prepared, name, resume, checkpoint
    ):
        end(f"{name} ended early", returncode=code)


def evaluation(
    output: Path, name: str, run: str, samplers: int | None, resources: ExitStack
) -> None:
    """With the first ``samplers`` of the scope, or with all of them."""
    from ..scripts.flow import fetch_from, gpu_device, run_directory

    start, device, scope = time.monotonic(), gpu_device(), scope_of(name)
    cfg = scope.cfg
    disk = SharedDisk()
    resources.enter_context(guard(disk.progress, tell_stuck(disk)))
    resources.enter_context(sdpa_kernel(BACKENDS))
    data = scope.views(versions())
    data.require_all()
    grids = Grids(data, cfg)
    sets = {
        part: load_scored(data, grids, part, disk).open().val
        for part in data.scored_rows()
    }
    identity = data.identity(grids)
    temp = resources.enter_context(TemporaryDirectory(dir=run_directory()))
    checkpoint = fetch_from(Path(temp), run, trained_in(name), progress=disk.progress)
    network, stats, saved = finished(checkpoint, cfg, identity, device, cfg.scored_ema)
    body, body_sha256 = Body.load(shared() / "ckpt", device)
    info = about("evaluate", cfg, identity, run) | dict(
        source_sha256=file_sha256(checkpoint),
        training_commit=saved["commit"],
        generation_weights=f"ema {cfg.scored_ema}",
        body_sha256=body_sha256,
    )
    print(json.dumps(info), flush=True)
    parts = open_parts(identity, device, disk, cfg.visual)
    chosen = scope.samplers[:samplers]
    info["result"] = generate(network, stats, sets, parts, body, output, chosen)
    info["seconds"] = time.monotonic() - start
    save_json(info, output / "summary.json")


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
        training(output, SMOKE, None, resources)
    stages: dict[Callable[..., None], tuple[Any, ...]] = {
        reading_speed: (output,),
        evaluation: (output / "evaluation", SMOKE, output.parent.name, None),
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
    begin_or_go_on.add_argument("name", choices=CONDITIONS)
    begin_or_go_on.add_argument("--resume", metavar="RUN_ID")
    evaluate = stages.add_parser("evaluate")
    evaluate.add_argument("name", choices=CONDITIONS)
    evaluate.add_argument("run", metavar="RUN_ID")
    evaluate.add_argument(
        "samplers",
        choices=("main", "all"),
        help="the registered sampler alone, or also other steps and drawings",
    )
    stages.add_parser("smoke")
    args = parser.parse_args()
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])
    if args.stage == "smoke":
        trial(output)
        return
    with ExitStack() as resources:
        if args.stage == "train":
            training(output, args.name, args.resume, resources)
        else:
            count = 1 if args.samplers == "main" else None
            if count is None and len(scope_of(args.name).samplers) == 1:
                parser.error(f"{args.name} draws nothing: main is all that there is")
            evaluation(output, args.name, args.run, count, resources)


if __name__ == "__main__":
    main()
