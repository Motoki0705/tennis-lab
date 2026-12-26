"""Errors on data that the fit never saw. Every job is one resumable file."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from src.utils.atomic_rename import RENAME_NOREPLACE, renameat2

from .ball3d import reconstruct
from .checks import bounce_heights, paint_error, slow_falls
from .lens import Array, LensCamera
from .paint import KINDS, Paint, court_paint
from .solve import Rig, aligned, fit, leave_one_out
from .source import RECORDINGS, Clip

FOLDS = 4
# Consecutive files of one uninterrupted shoot; video_002 is a later one, same day.
SESSION = ("video_000", "video_001")


@dataclass(frozen=True)
class Job:
    """Cameras come from the ``train`` recordings without fold ``fold`` (if any)."""

    name: str
    train: tuple[str, ...]
    test: tuple[str, ...]
    fold: int | None = None
    omit: str | None = None

    @property
    def transfer(self) -> bool:
        return not set(self.test) <= set(self.train)


def jobs() -> list[Job]:
    result = []
    for fold in range(FOLDS):
        for r in RECORDINGS:
            result.append(Job(f"recording-{r}-{fold}", (r,), (r,), fold))
        result.append(Job(f"session-{fold}", SESSION, SESSION, fold))
        result.append(Job(f"all-{fold}", RECORDINGS, RECORDINGS, fold))
    for r in RECORDINGS:
        others = tuple(o for o in RECORDINGS if o != r)
        result.append(Job(f"transfer-{r}", others, (r,)))
        result += [Job(f"omit-{kind}-{r}", (r,), (r,), omit=kind) for kind in KINDS]
    return result


def fold_of(clips: Sequence[Clip], fold: int) -> set[str]:
    """Every fourth clip of each recording."""
    return {
        name
        for r in RECORDINGS
        for name in sorted(c.name for c in clips if c.recording == r)[fold::FOLDS]
    }


def pooled(
    paint: Paint, clips: Sequence[Clip], omit: str | None = None
) -> dict[str, list[tuple[Array, ...]]]:
    names = {r: [c.name for c in clips if c.recording == r] for r in RECORDINGS}
    return {r: paint.pool(n, omit) for r, n in names.items() if n}


def held_out(rig: Rig, paint: Paint, clip: Clip) -> dict[str, Array]:
    """Everything the clip can say about a rig that was fitted without it."""
    result, _ = reconstruct(rig, clip, 0)
    ball = result.positions.astype(np.float64)
    return {
        f"{clip.name}|ball": leave_one_out(rig.cameras, aligned(rig, clip)),
        f"{clip.name}|paint": paint_error(rig.cameras, paint, clip.name),
        f"{clip.name}|bounce": np.array(bounce_heights(ball, result.valid)),
        f"{clip.name}|fall": np.array(slow_falls(ball, result.valid)),
    }


def run(
    clips: Sequence[Clip],
    paint: Paint,
    start: Sequence[LensCamera],
    directory: Path,
    job: Job,
) -> None:
    held = set() if job.fold is None else fold_of(clips, job.fold)
    train = [c for c in clips if c.recording in job.train and c.name not in held]
    rig, _ = fit(train, pooled(paint, train, job.omit), start)
    center = np.stack([c.pinhole.center for c in rig.cameras])
    result: dict[str, Array] = {f"{job.name}|center": center}
    tested = [c for c in clips if c.recording in job.test]
    if job.transfer:
        # Clocks belong to a recording; they too come from the other folds.
        for fold in range(FOLDS):
            test = fold_of(clips, fold)
            rest = [c for c in tested if c.name not in test]
            timed, _ = fit(rest, pooled(paint, rest), rig.cameras, fixed_cameras=True)
            for clip in tested:
                if clip.name in test:
                    result |= held_out(timed, paint, clip)
    elif job.omit is not None:
        # The clips were fitted, only this kind of line was not.
        lines = np.isin(court_paint()[1], KINDS[job.omit])
        for clip in tested:
            error = paint_error(rig.cameras, paint, clip.name)
            result[f"{clip.name}|paint"] = np.where(lines, error, np.nan)
    else:
        for clip in tested:
            if clip.name in held:
                result |= held_out(rig, paint, clip)
    pending = directory / f"{job.name}.tmp.npz"
    np.savez(pending, **result)
    renameat2(pending, directory / f"{job.name}.npz", flags=RENAME_NOREPLACE)


def run_missing(
    clips: Sequence[Clip],
    paint: Paint,
    start: Sequence[LensCamera],
    directory: Path,
    workers: int,
) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    missing = [j for j in jobs() if not (directory / f"{j.name}.npz").exists()]
    with ProcessPoolExecutor(workers) as pool:
        for _ in pool.map(partial(run, clips, paint, start, directory), missing):
            pass
    return len(missing)
