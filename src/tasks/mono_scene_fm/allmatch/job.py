"""What the job of the run on all matches does before the run starts.

A process of its own first tries the real thing with a throwaway model: the longest
examples, the first updates of the run from the same RAM and local disk, and a short run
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
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.tennis_scene.analytics.ingest.input_files import json_object
from src.utils.io import save_json

from ..configuration.experiments import experiments
from ..configuration.flow import FlowConfig
from ..features.inputs import Row
from ..training.data import Dataset, Example
from ..training.disk import forget, reading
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
LIMIT_HOURS = 44.0  # of the run, from its first update. The job has 48 for everything.
CHECK_MINUTES = 60.0  # of the check. It takes about ten, and a stuck one never ends.
SHOWN = 50  # updates of the throwaway model between two lines of output
REPORT = "check.json"
ROWS = "check-updates.jsonl"
MEMORY = ("name", "frames", "feedback", "seconds", "peak_allocated", "peak_reserved")

KINDS: dict[str, Callable[[Example], bool]] = {
    "all": lambda e: True,
    "on disk": lambda e: e.disk is not None,
    "in RAM": lambda e: e.disk is None,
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
    begin = time.monotonic()

    def run(order: Iterable[int]) -> list[Row]:
        done = []
        for row in updates(
            updater, data.train, order, pinned=True, staging=data.staging
        ):
            done.append(row)
            if row["step"] % SHOWN == 0:
                passed = time.monotonic() - begin
                say(f"{row['step']} of {UPDATES} updates in {passed:.0f} s")
        return done

    # The random feedback pass takes more memory, so the longest one needs both cases.
    first = longest_of_each(data.train)
    longest = data.train[first[0]].name
    rows = run(first)
    while len({row["feedback"] for row in rows if row["name"] == longest}) < 2:
        rows += run(first)

    # Then what the run does first. Its files must come from the disk, as they mostly will.
    sizes = len(data.train), 0, 0
    count = min(UPDATES - len(rows), cfg.updates)
    forget(e.disk for e in data.train if e.disk is not None)
    start = time.monotonic()
    timed = run(example_index(i, sizes, None, cfg.seed) for i in range(count))
    seconds = time.monotonic() - start
    if not weights_finite(model):
        raise FloatingPointError(f"Weights non-finite after {timed[-1]['name']}")
    start = time.monotonic()
    monitor(model, stats, data.val, device)
    validation = time.monotonic() - start

    frames = [e.frames for e in data.train]
    update = at_all_lengths(timed, seconds, frames)
    validations = math.ceil(cfg.updates / cfg.validate_every)
    # Of the seconds that the limit leaves, the last validation comes off first.
    usable = LIMIT_HOURS * 3600 / MARGIN - validation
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
        update_seconds=update,
        validation_seconds=validation,
        validations=validations,
        train_hours=(cfg.updates * update + validations * validation) / 3600,
        # For whoever registers the next number. Nothing is lowered here.
        updates_within_limit=int(usable / (update + validation / cfg.validate_every)),
    )
    return found, rows + timed


def _check(name: str, output: Path, prepared: PreparedData) -> None:
    """The process of the check. Whatever stops it, ``REPORT`` holds what it found."""
    from ..scripts.flow import gpu_device

    report: Row = dict(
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
            temp = stack.enter_context(
                TemporaryDirectory(dir=os.environ["TENNIS_MEIJI_IA_INPUT_DIR"])
            )
            cfg = data.bind(experiments()[name])
            timing, rows = try_updates(cfg, data, device)
            text = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
            (output / ROWS).write_text(text)
            save(config=cfg.model_dump(), timing=timing, memory=dict(usage))
            say("a short run that stops and starts again")
            recovery = check_recovery(cfg, data, device, Path(temp))
        save(recovery=recovery, memory=dict(usage, **process_memory()))
    except Exception as exc:
        # The notes name the example of a non-finite update.
        save(reasons=["".join(traceback.format_exception_only(exc)).strip()])
        raise
    reasons = [f"restart: {failure}" for failure in recovery["failures"]]
    hours = timing["train_hours"]
    if hours * MARGIN > LIMIT_HOURS:
        reasons.append(
            f"time: {hours:.2f} h for the run, {hours * MARGIN:.2f} h with the margin, "
            f"and the limit is {LIMIT_HOURS:g} h. "
            f"At most {timing['updates_within_limit']} updates fit"
        )
    save(passed=not reasons, reasons=reasons)
    if reasons:
        raise SystemExit(1)


def check_first(name: str, output: Path, prepared: PreparedData) -> Row:
    """``passed`` in the report says whether the run may start."""
    stuck = []
    try:
        code = spawn_and_join(_check, name, output, prepared, limit=CHECK_MINUTES * 60)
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
