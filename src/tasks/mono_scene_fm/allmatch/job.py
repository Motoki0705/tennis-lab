"""What the job of the run on all matches does before the run starts.

A process of its own first tries the real thing with a throwaway model: the longest
examples, the first updates of the run from the same places, and a short run
that stops and starts again. The run starts in a new process after that one has ended, so
its model, optimizer, random numbers and order of examples come from its seed alone.

Values that are not finite, too little memory, a restart that goes on differently and a
time estimate over the limit keep the run from starting. Nothing here changes its updates.
"""

from __future__ import annotations

import json
import math
import os
import signal
import time
import traceback
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.tennis_scene.analytics.ingest.input_files import json_object
from src.utils.io import save_json

from ..configuration.experiments import experiments
from ..configuration.flow import FlowConfig
from ..features.inputs import Row
from ..training.data import Dataset, Example
from ..training.disk import SharedDisk, reading
from ..training.ending import publish
from ..training.pinned import GB
from ..training.placement import PreparedData, spawn_and_join
from ..training.recovery import check_recovery
from ..training.runner import (
    Updater,
    example_index,
    monitor,
    network,
    updates,
    weights_finite,
)
from ..training.timing import train_statistics
from ..training.usage import process_memory, watch

UPDATES = 300  # of the throwaway model, the restart comes on top
MARGIN = 1.1  # the checkpoints and their upload are not in the estimate
# Of the run, from its first update. The job has 48 for everything, and what is left of
# them is the limit if the grids and the check took longer than three and a half.
LIMIT_HOURS = 44.0
LAST_HOURS = 0.5
CHECK_MINUTES = 60.0  # of the check, after the grids are read. A stuck one never ends.
SHOWN = 50  # updates of the throwaway model between two lines of output
REPORT = "check.json"
ROWS = "check-updates.jsonl"
STUCK = "stuck.json"
MEMORY = ("name", "frames", "seconds", "peak_allocated", "peak_reserved")

KINDS: dict[str, Callable[[Example], bool]] = {
    "all": lambda e: True,
    "on the GPU": lambda e: e.on_device,
    "in RAM": lambda e: e.disk is None and not e.on_device,
    "on disk": lambda e: e.disk is not None,
    "doubles": lambda e: e.player_slots is None or all(e.player_slots),
    "singles": lambda e: e.player_slots is not None and not all(e.player_slots),
}


def longest_of_each(examples: Sequence[Example]) -> list[int]:
    """Positions of the longest example of every kind, that of all kinds first."""
    found = []
    for kind, belongs in KINDS.items():
        members = [i for i, e in enumerate(examples) if belongs(e)]
        if not members:
            raise ValueError(f"No example to try: {kind}")
        found.append(max(members, key=lambda i: examples[i].frames))
    return list(dict.fromkeys(found))


def at_all_lengths(rows: Sequence[Row], seconds: float, frames: Sequence[int]) -> float:
    """Mean seconds of an update over ``frames``, from ``rows`` that took ``seconds``.

    The timed examples are longer or shorter than all of them on average. A line through
    their times corrects the mean for that difference.
    """
    lengths = np.array([row["frames"] for row in rows], np.float64)
    slope, _ = np.polyfit(lengths, [row["seconds"] for row in rows], 1)
    mean = seconds / len(rows) + slope * (np.mean(frames) - lengths.mean())
    if not 0 < mean < math.inf:
        raise ValueError(f"No usable estimate: {mean} seconds for an update")
    return float(mean)


def update_seconds(
    rows: Sequence[Row], seconds: float, examples: Sequence[Example]
) -> Row:
    """Mean seconds of an update of the run, from its first ones.

    While the updates wait for the shared disk, their time follows the bytes from there.
    These have nothing to do with the length: the longest views are not on that disk. The
    larger of the two estimates counts.
    """
    length = at_all_lengths(rows, seconds, [e.frames for e in examples])
    timed = sum(row.get("disk_bytes", 0) for row in rows) / len(rows)
    whole = sum(e.disk.nbytes for e in examples if e.disk is not None) / len(examples)
    reads = seconds / len(rows) * whole / timed if timed else 0.0
    return dict(
        update_seconds=max(length, reads),
        update_seconds_by_length=length,
        update_seconds_by_reads=reads,
        disk_bytes_per_update=whole,
    )


def job_record() -> tuple[float, Row]:
    """``time.time`` at the start of this job, and what it asked LSF for."""
    run = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"]).parent
    doc = json_object((run / "record/status.json").read_bytes(), "job")
    began = next(h["at"] for h in doc["history"] if h["state"] == "preflight")
    return datetime.fromisoformat(began).timestamp(), doc["resources"]


def job_end() -> float:
    """``time.time`` at which LSF ends this job, from the record of its supervisor."""
    began, resources = job_record()
    return began + 60 * float(resources["wall_minutes"])


def job_memory() -> tuple[int, float]:
    """The bytes that LSF reserves for this job, and until when (``time.time``).

    A GiB counts as a GB here. The rest is for what no plan knows of.
    """
    began, resources = job_record()
    later = resources["memory_later"]
    until = math.inf if later is None else began + 60 * float(later["after_minutes"])
    return resources["memory_mb"] // 1024 * GB, until


def hours_for_the_run(ends: float) -> float:
    return min(LIMIT_HOURS, (ends - time.time()) / 3600 - LAST_HOURS)


def tell_stuck(disk: SharedDisk) -> Callable[[str], None]:
    """The last records of a job that ``guard`` ends."""
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])

    def records(reason: str) -> None:
        found = dict(failed=True, reason=reason, reads=disk.totals())
        publish([*checked(output), save_json(found, output / STUCK)])

    return records


def say(text: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} check: {text}", flush=True)


def try_updates(
    cfg: FlowConfig, data: Dataset, device: torch.device
) -> tuple[Row, list[Row]]:
    """The time that the run needs, and every update of the throwaway model."""
    torch.manual_seed(cfg.seed)
    rng = torch.Generator(device=device).manual_seed(cfg.seed)
    stats = train_statistics(cfg, data, data.train).to(device)
    model = network(cfg, device).to(device)
    updater = Updater(model, stats, rng)
    sizes = len(data.train), 0, 0
    return time_the_run(
        cfg,
        data,
        lambda order: updates(
            updater, data.train, order, pinned=True, staging=data.staging
        ),
        longest_of_each(data.train),
        lambda i: example_index(i, sizes, None, cfg.seed),
        lambda: weights_finite(model),
        lambda: monitor(model, stats, data.val, device),
        lambda rows, seconds: update_seconds(rows, seconds, data.train),
    )


def time_the_run(
    cfg: Any,
    data: Dataset,
    advance: Callable[[Iterable[Any]], Iterable[Row]],
    hardest: Sequence[Any],
    nth: Callable[[int], Any],
    finite: Callable[[], bool],
    validate: Callable[[], object],
    estimate: Callable[[list[Row], float], Row],
) -> tuple[Row, list[Row]]:
    """``advance`` makes the updates of an order. ``nth`` is that of the run itself.

    ``estimate`` gives the mean ``update_seconds`` of the run, from its first updates and
    the seconds that all of them took.
    """
    begin = time.monotonic()

    def run(order: Iterable[Any]) -> list[Row]:
        done = []
        for row in advance(order):
            done.append(row)
            if row["step"] % SHOWN == 0:
                passed = time.monotonic() - begin
                say(f"{row['step']} of {UPDATES} updates in {passed:.0f} s")
        return done

    # The first pass has no state of the optimizer in memory yet, so each comes twice.
    rows = run([*hardest, *hardest])

    # Then what the run does first. No read leaves its file in the page cache of this
    # host, but the NFS server may answer from its own: then the run will be slower.
    count = min(UPDATES - len(rows), cfg.updates)
    start = time.monotonic()
    timed = run(nth(i) for i in range(count))
    seconds = time.monotonic() - start
    if not finite():
        raise FloatingPointError(f"Weights non-finite after {timed[-1]['name']}")
    start = time.monotonic()
    validate()
    validation = time.monotonic() - start

    frames = [e.frames for e in data.train]
    update = estimate(timed, seconds)
    validations = math.ceil(cfg.updates / cfg.validate_every)
    found = dict(
        updates=len(rows) + count,
        longest=[{k: row[k] for k in MEMORY if k in row} for row in rows],
        timed_updates=count,
        timed_seconds=seconds,
        timed_mean_frames=sum(row["frames"] for row in timed) / count,
        mean_frames=sum(frames) / len(frames),
        feature_bytes=sum(row["feature_bytes"] for row in timed),
        transfer_seconds=sum(row["transfer_seconds"] for row in timed),
        prefetch_wait_seconds=sum(row["prefetch_wait_seconds"] for row in timed),
        disk=reading(timed),
        **update,
        validation_seconds=validation,
        validations=validations,
        train_hours=(cfg.updates * update["update_seconds"] + validations * validation)
        / 3600,
    )
    return found, rows + timed


def updates_within(limit_hours: float, timing: Row, cfg: Any) -> int:
    """For whoever registers the next number. Nothing is lowered here."""
    validation = timing["validation_seconds"]
    # Of the seconds that the limit leaves, the last validation comes off first.
    usable = limit_hours * 3600 / MARGIN - validation
    each = timing["update_seconds"] + validation / cfg.validate_every
    return max(0, int(usable / each))


def time_reasons(
    timing: Row, cfg: Any, ends: float | None, save: Callable[..., None]
) -> list[str]:
    """Why the run does not fit into what the job has left now, if so."""
    limit = LIMIT_HOURS if ends is None else hours_for_the_run(ends)
    timing["updates_within_limit"] = updates_within(limit, timing, cfg)
    save(timing=timing, limit_hours=limit)
    hours = timing["train_hours"]
    if hours * MARGIN <= limit:
        return []
    return [
        f"time: {hours:.2f} h for the run, {hours * MARGIN:.2f} h with the margin, "
        f"and the limit is {limit:.3g} h. "
        f"At most {timing['updates_within_limit']} updates fit"
    ]


class Kind(NamedTuple):
    """The training code of a run: what the check has to know of it."""

    configure: Callable[[str, Dataset], Any]
    try_updates: Callable[[Any, Dataset, torch.device], tuple[Row, list[Row]]]
    recovery: Callable[[Any, Dataset, torch.device, Path], Row]


def flow_kind() -> Kind:
    return Kind(
        lambda name, data: data.bind(experiments()[name]), try_updates, check_recovery
    )


def _check(
    name: str,
    output: Path,
    prepared: PreparedData,
    temp: Path,
    kind: Callable[[], Kind] = flow_kind,
    known: Row | None = None,
) -> None:
    """The process of the check. Whatever stops it, ``REPORT`` holds what it found."""
    from ..scripts.flow import gpu_device

    report: Row = dict(
        **(known or {}),
        passed=False,
        reasons=["the check did not reach its end"],
        limit_hours=LIMIT_HOURS,
        margin=MARGIN,
    )

    def save(**found: object) -> None:
        report.update(found)
        save_json(report, output / REPORT)

    save()
    try:
        device = gpu_device()
        with ExitStack() as stack:
            data, _ = stack.enter_context(prepared.worker(device))
            backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
            stack.enter_context(sdpa_kernel(backends))
            usage = stack.enter_context(watch(device))
            configure, attempt, recover = kind()
            cfg = configure(name, data)
            timing, rows = attempt(cfg, data, device)
            text = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
            (output / ROWS).write_text(text)
            save(config=cfg.model_dump(), memory=dict(usage))
            reasons = time_reasons(timing, cfg, prepared.ends, save)
            if not reasons:
                say("a short run that stops and starts again")
                recovery = recover(cfg, data, device, temp)
                save(recovery=recovery)
                reasons = [f"restart: {failure}" for failure in recovery["failures"]]
                reasons += time_reasons(timing, cfg, prepared.ends, save)
        reads = {} if data.staging is None else data.staging.disk.totals()
        save(memory=dict(usage, **process_memory()), reads=reads)
    except Exception as exc:
        # The notes name the example of a non-finite update.
        save(reasons=["".join(traceback.format_exception_only(exc)).strip()])
        raise
    save(passed=not reasons, reasons=reasons)
    if reasons:
        raise SystemExit(1)


def check_first(
    name: str,
    output: Path,
    prepared: PreparedData,
    kind: Callable[[], Kind] = flow_kind,
    known: Row | None = None,
) -> Row:
    """``passed`` in the report says whether the run may start. It begins with ``known``."""
    stuck = []
    # This process removes the checkpoints of the restart, also after a killed check. A
    # check that survived that may still write there.
    with TemporaryDirectory(
        dir=output.parent, prefix="check-", ignore_cleanup_errors=True
    ) as temp:
        arguments = name, output, prepared, Path(temp), kind, known
        try:
            code = spawn_and_join(_check, *arguments, limit=CHECK_MINUTES * 60)
        except TimeoutError as exc:
            code, stuck = -signal.SIGKILL, [f"time of the check: {exc}"]
    path = output / REPORT
    report: Row = dict(passed=False, reasons=["the check did not begin"])
    if path.exists():
        report = json_object(path.read_bytes(), "check")
    # A killed process leaves its last report behind.
    if code:
        reasons = [*report["reasons"], *stuck, f"exit code {code}"]
        report.update(passed=False, reasons=reasons)
    report["returncode"] = code
    save_json(report, path)
    print(json.dumps(report), flush=True)
    return report


def checked(output: Path) -> list[Path]:
    return [path for path in (output / REPORT, output / ROWS) if path.exists()]
