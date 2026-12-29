"""Does a run that stops and starts again end like one that does not, on this machine?

Three short runs from the same start use the training code at its real size. A and B go
through. C stops after its checkpoint, and a new run continues from the file. A and B
differ only by what the GPU does not repeat, so their difference is the scale for the
difference of A and C. Only the 8 chosen train views and one validation view are read.

The checkpoints cannot start a training run: other settings, dataset and commit are in
them, they stay in a temporary directory, and are deleted once they were compared.
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import Any, NamedTuple

import torch
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import FileRef, json_object
from src.utils.artifact_store import LocalArtifactStore

from ..configuration.flow import FlowConfig
from ..features.inputs import Row
from .data import Dataset, Example
from .runner import train
from .saving import LAST, LOG, MANIFEST, RECOVERY

UPDATES, SAVED, WARMUP = 32, 16, 8
COMMIT = "recovery-check"
# What the seed and the update number fix, on every machine.
DRAWN = (
    "step",
    "name",
    "frames",
    "learning_rate",
    "example_kind",
    "feedback",
    "video_dropped",
    "hidden_times",
    "valid_detections",
    "hidden_detections",
)


class View(NamedTuple):
    example: Example
    reason: str
    value: float


def detections(example: Example) -> tuple[Tensor, Tensor]:
    if example.pose is None or example.ball_2d is None:
        raise ValueError("The views are chosen by their detections")
    return example.pose.joints, example.ball_2d


def ball_step(example: Example) -> float:
    """Median pixels between ball detections at consecutive times, zero without any."""
    _, points = detections(example)
    seen = points[:, 3] > 0
    steps = (points[1:, :2] - points[:-1, :2]).norm(dim=-1)[seen[1:] & seen[:-1]]
    return float(steps.median()) if len(steps) else 0.0


def ball_missing(example: Example) -> float:
    return 1 - float((detections(example)[1][:, 3] > 0).float().mean())


def joints_missing(example: Example) -> float:
    return 1 - float((detections(example)[0][..., 3] > 0).float().mean())


def players(example: Example) -> list[bool]:
    return list(example.player_slots or (True,) * 4)


def ball_unlabelled(example: Example) -> float:
    return 1 - float((example.teacher["ball_weight"] > 0).mean())


def poses_unlabelled(example: Example) -> float:
    posed = example.teacher["player_weight"][:, players(example)] > 0
    return 1 - float(posed.mean())


# Reason, number of views, 1 for the largest value or -1 for the smallest, value.
# An infinite value is that of a view that the rule cannot take.
Rules = tuple[tuple[str, int, int, Callable[[Example], float]], ...]
RULES: Rules = (
    ("longest, times", 1, 1, lambda e: e.frames),
    ("shortest, times", 1, -1, lambda e: e.frames),
    ("fastest ball, median px per time", 2, 1, ball_step),
    ("ball undetected, share of times", 2, 1, ball_missing),
    ("joints undetected, share", 2, 1, joints_missing),
)
# Without 2D inputs the gaps are those of the labels. Two views of doubles come before
# them: the statistics of the short run need a player in every slot, and two bodies there
# for a spread.
VIDEO_RULES: Rules = (
    *RULES[:2],
    (
        "longest with two players on a side, times",
        2,
        1,
        lambda e: e.frames if all(players(e)) else -math.inf,
    ),
    (
        "longest with one player on a side, times",
        1,
        1,
        lambda e: -math.inf if all(players(e)) else e.frames,
    ),
    ("ball unlabelled, share of times", 2, 1, ball_unlabelled),
    ("poses unlabelled, share", 1, 1, poses_unlabelled),
)


def choose_views(examples: Sequence[Example], rules: Rules = RULES) -> list[View]:
    """Eight clips by length and by gaps in what is given, in the order of the rules.

    The first name wins a tie. A clip is taken once.
    """
    left = sorted(examples, key=lambda e: e.name)
    views = []
    for reason, count, sign, value in rules:
        for _ in range(count):
            if not left:
                raise ValueError("Expected at least 8 train clips")
            values = [value(e) for e in left]
            i = max(range(len(left)), key=lambda i: sign * values[i])
            best = left[i]
            if math.isinf(values[i]):
                raise ValueError(f"No train clip for: {reason}")
            views.append(View(best, reason, values[i]))
            left = [e for e in left if e.row["clip"] != best.row["clip"]]
    return views


class Stopped(Exception):
    """The simulated end of a job."""


class StoppingStore(LocalArtifactStore):
    """The job ends as soon as its first checkpoint is published."""

    def publish_file(self, path: Path) -> None:
        super().publish_file(path)
        if path.name == MANIFEST:
            raise Stopped


class Run(NamedTuple):
    rows: list[Row]
    state: Row


class Subject(NamedTuple):
    """The training code to check, and how to read what a run of it leaves."""

    # As ``runner.train``. With several ``places`` it gets a checkpoint of each to go on.
    train: Callable[..., object]
    changes: Row  # the settings of the short runs
    rules: Rules
    drawn: Callable[[Row], Row]  # of a row of the log: fixed by seed and number
    fixed: Callable[[Row], Row]  # of a checkpoint: the same bit for bit
    measured: Callable[[Run], dict[str, list[Tensor]]]  # may differ on a GPU
    # The directories of the networks that train in one process, each with files of its
    # own. One alone has all of the outputs.
    places: tuple[str, ...] = ("",)


def _log(root: Path) -> list[Row]:
    text = (root / LOG).read_text()
    return [json.loads(line) for line in text.splitlines()]


def _release(device: torch.device) -> None:
    # The updater has reference cycles. A real run starts with an empty GPU.
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def fixed_state(state: Row) -> Row:
    """The parts of a checkpoint that must be the same bit for bit."""
    optimizer = state["optimizer"]
    return {
        "update number": state["step"],
        "scheduler": state["scheduler"],
        "noise generator": state["rng"],
        "dropout generator": state["dropout_rng"],
        "optimizer settings": optimizer["param_groups"],
        "optimizer update numbers": [
            float(s["step"]) for s in optimizer["state"].values()
        ],
    }


def measured_state(run: Run) -> dict[str, list[Tensor]]:
    """The parts that a GPU may not repeat exactly."""
    moments = list(run.state["optimizer"]["state"].values())
    result = dict(
        loss=[torch.tensor(row["train"]["total"]).double() for row in run.rows],
        model=list(run.state["model"].values()),
        optimizer_mean=[s["exp_avg"] for s in moments],
        optimizer_square=[s["exp_avg_sq"] for s in moments],
    )
    if "ema" in run.state:
        result["ema"] = list(run.state["ema"].values())
    return result


def same(x: object, y: object) -> bool:
    if isinstance(x, Tensor) and isinstance(y, Tensor):
        return bool(torch.equal(x, y))
    return type(x) is type(y) and x == y


def distance(x: Iterable[Tensor], y: Iterable[Tensor]) -> dict[str, float]:
    largest, total, count = 0.0, 0.0, 0
    # Only the losses can differ in number, which ``compare`` reports.
    for a, b in zip(x, y, strict=False):
        error = (a.double() - b.double()).abs()
        largest = max(largest, float(error.max()))
        total += float(error.square().sum())
        count += error.numel()
    return dict(max=largest, rms=math.sqrt(total / count))


def drawn_values(row: Row) -> Row:
    return {
        **{key: row[key] for key in DRAWN if key in row},
        "flow_time": row["train"]["flow_time"],
    }


def short_settings() -> Row:
    return dict(
        updates=UPDATES,
        warmup_updates=WARMUP,
        checkpoint_every=SAVED,
        validate_every=UPDATES,
    )


def flow_subject(cfg: FlowConfig) -> Subject:
    return Subject(
        train,
        dict(short_settings(), train_clips=None),
        RULES if cfg.skeleton or cfg.ball_2d else VIDEO_RULES,
        drawn_values,
        fixed_state,
        measured_state,
    )


def compare(subject: Subject, a: Run, b: Run, c: Run) -> Row:
    """Everything drawn must agree in all runs. The rest is measured against A and B."""
    failures = []
    drawn = [[subject.drawn(row) for row in run.rows] for run in (a, b, c)]
    if [row["step"] for row in a.rows] != list(range(1, a.state["step"] + 1)):
        failures.append("A: the log does not hold every update once")
    for name, run, rows in (("B", b, drawn[1]), ("C", c, drawn[2])):
        if len(rows) != len(drawn[0]):
            failures.append(f"{name}: {len(rows)} updates, {len(drawn[0])} in A")
        for i, (x, y) in enumerate(zip(drawn[0], rows, strict=False), 1):
            wrong = [key for key in x.keys() | y.keys() if x.get(key) != y.get(key)]
            if wrong:
                failures.append(f"{name}: update {i} differs in {sorted(wrong)}")
                break
        expected, found = subject.fixed(a.state), subject.fixed(run.state)
        failures.extend(
            f"{name}: {key} differs"
            for key in expected
            if not same(expected[key], found[key])
        )
    parts = [subject.measured(run) for run in (a, b, c)]
    for name, values in zip("ABC", parts, strict=True):
        for key, tensors in values.items():
            if not all(bool(t.isfinite().all()) for t in tensors):
                last = a.rows[-1]["name"]
                raise FloatingPointError(
                    f"{name}: non-finite {key}, last update {last}"
                )
    differences = {}
    for key, reference in parts[0].items():
        width, after = (distance(reference, p[key]) for p in parts[1:])
        if width["max"] == 0 and after["max"] != 0:
            failures.append(f"C: {key} differs, and A and B are equal")
        differences[key] = dict(
            a_b=width,
            a_c=after,
            # Null without a width: then C must be equal too.
            ratio={k: after[k] / width[k] if width[k] else None for k in width},
        )
    return dict(failed=bool(failures), failures=failures, differences=differences)


def together(reports: dict[str, Row]) -> Row:
    """By place. That of a network alone is the report itself."""
    if reports.keys() == {""}:
        return reports[""]
    failures = [f"{p}: {f}" for p, found in reports.items() for f in found["failures"]]
    return dict(failed=bool(failures), failures=failures, places=reports)


def check_recovery(
    cfg: Any,
    data: Dataset,
    device: torch.device,
    directory: Path,
    subject: Subject | None = None,
) -> Row:
    """``directory`` must be temporary. The report says whether the check failed.

    ``subject`` belongs to the class of ``cfg``. Without it, both are of ``runner``.
    """
    start = time.monotonic()
    examples = data.train
    if subject is None:
        subject = flow_subject(cfg)
        examples = data.update_examples(cfg)
    views = choose_views(examples, subject.rules)
    names = [view.example.name for view in views]
    # The longest validation view: training reads it outside the train storage, on top of
    # the memory of an update.
    val = max(data.val, key=lambda e: (e.frames, e.name))
    cfg = cfg.model_copy(update=subject.changes)
    data = replace(
        data,
        train=[view.example for view in views],
        val=[val],
        identity=dict(data.identity, recovery_check=names),
    )

    def finish(name: str, resume: Sequence[Path] = ()) -> None:
        root = directory / name
        subject.train(cfg, data, LocalArtifactStore(root), COMMIT, device, *resume)
        for path in (
            root / place / file for place in subject.places for file in RECOVERY
        ):
            path.unlink(missing_ok=True)
        _release(device)

    def stop(name: str) -> tuple[list[Path], list[list[Row]]]:
        root = directory / name
        try:
            subject.train(cfg, data, StoppingStore(root), COMMIT, device)
        except Stopped:
            pass
        else:
            raise RuntimeError("The run went past its first checkpoint")
        _release(device)
        paths, logs = [], []
        for own in (root / place for place in subject.places):
            saved = json_object((own / MANIFEST).read_bytes(), "checkpoint")
            path = own / LAST.parent / saved["file"]
            if saved["step"] != SAVED or path.name not in {p.name for p in RECOVERY}:
                raise RuntimeError(f"Expected a recovery file after update {SAVED}")
            FileRef(path, saved["sha256"]).verify()
            paths.append(path)
            # Updates go on until the run has seen that its store has stopped it.
            logs.append([row for row in _log(own) if row["step"] <= SAVED])
        return paths, logs

    def report(
        place: str, checkpoint: Path, before: list[Row]
    ) -> tuple[Row, list[Row]]:
        """Only here are checkpoints in RAM, those of one network at a time."""

        def read(path: Path) -> Row:
            state: Row = torch.load(path, map_location="cpu", weights_only=True)
            return state

        a, b, resumed = (
            Run(_log(root), read(root / LAST))
            for root in (directory / name / place for name in ("a", "b", "c-resumed"))
        )
        c = Run(before + resumed.rows, resumed.state)
        found = compare(subject, a, b, c)
        # How far the weights go from there, for reading the differences.
        old = read(checkpoint)["model"]
        change = distance(old.values(), c.state["model"].values())
        return found | dict(model_change_after_restart=change), a.rows + b.rows + c.rows

    _release(device)
    finish("a")
    finish("b")
    checkpoints, before = stop("c")
    finish("c-resumed", checkpoints)
    reports: dict[str, Row] = {}
    rows: list[Row] = []
    for place, checkpoint, log in zip(subject.places, checkpoints, before, strict=True):
        reports[place], own = report(place, checkpoint, log)
        rows += own
    for name in ("a", "b", "c", "c-resumed"):
        shutil.rmtree(directory / name)
    peaks = {
        key: max((row[key] for row in rows if key in row), default=None)
        for key in ("peak_allocated", "peak_reserved")
    }
    return dict(
        **together(reports),
        updates=len(rows),
        saved_after=SAVED,
        settings=subject.changes,
        views=[
            dict(
                name=view.example.name,
                frames=view.example.frames,
                reason=view.reason,
                value=view.value,
                median_update_seconds=median(
                    row["seconds"] for row in rows if row["name"] == view.example.name
                ),
            )
            for view in views
        ],
        validation_view=dict(name=val.name, frames=val.frames),
        **peaks,
        seconds=time.monotonic() - start,
    )
