"""The shared prediction format: one NPZ per view plus a provenance manifest."""

from __future__ import annotations

import logging
import os
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.checkpoints.provenance import git_commit
from src.tasks.ball_detection.evaluation.top_point.cases import (
    MATCH_001,
    SOURCE_SIZE,
    Case,
    Key,
    Pins,
)
from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    sha256_value,
)
from src.utils.atomic_rename import RENAME_NOREPLACE, renameat2
from src.utils.io import load_json, save_json
from src.utils.paths import PROJECT_ROOT

_LOGGER = logging.getLogger(__name__)
SCHEMA = "ball_top_point_predictions.v1"
ARRAYS = ("frame", "score", "valid", "xy")


@dataclass(frozen=True)
class TopPoints:
    """The most likely point of every 30 Hz frame, never removed by a threshold.

    ``valid`` is false only where the detector produced no candidate at all;
    such frames carry NaN coordinates and score 0 and are scored as misses.
    """

    frame: NDArray[np.int64]
    xy: NDArray[np.float32]  # source pixels, 1920x1080
    score: NDArray[np.float32]
    valid: NDArray[np.bool_]

    def __post_init__(self) -> None:
        n = len(self.frame)
        dtypes = (self.frame.dtype, self.xy.dtype, self.score.dtype, self.valid.dtype)
        if dtypes != (np.int64, np.float32, np.float32, np.bool_) or (
            self.frame.shape, self.xy.shape, self.score.shape, self.valid.shape
        ) != ((n,), (n, 2), (n,), (n,)):
            raise ValueError("Predictions need int64 frame, float32 xy/score and bool valid on one axis")
        if n == 0 or np.any(np.diff(self.frame) <= 0) or self.frame[0] < 0:
            raise ValueError("Prediction frames must increase from a nonnegative frame")
        located, limit = self.xy[self.valid], np.array(SOURCE_SIZE) - 0.5
        if not np.isfinite(located).all() or np.any(located < -0.5) or np.any(located >= limit):
            raise ValueError("Predicted points must be finite source pixels inside the image")
        if not np.isfinite(self.score).all() or np.any((self.score < 0) | (self.score > 1)):
            raise ValueError("Prediction scores must be in [0, 1]")
        if not np.isnan(self.xy[~self.valid]).all() or np.any(self.score[~self.valid]):
            raise ValueError("A frame without a candidate needs NaN coordinates and score 0")


def top_candidates(
    xy: NDArray[np.float32], score: NDArray[np.float32], valid: NDArray[np.bool_],
    frame: NDArray[np.int64],
) -> TopPoints:
    """Highest-scoring candidate of each selected source frame, without a threshold.

    Arrays are [T, K, 2], [T, K] and [T, K] on the complete source timeline.
    Equal scores keep the detector's own candidate order.
    """
    if score.ndim != 2 or xy.shape != (*score.shape, 2) or valid.shape != score.shape:
        raise ValueError("Candidate arrays must share [T, K]")
    best = np.where(valid, score, -1.0).argmax(axis=1)[frame]
    found = valid[frame].any(axis=1)
    return TopPoints(
        frame,
        np.where(found[:, None], xy[frame, best], np.nan).astype(np.float32),
        np.where(found, score[frame, best], 0.0).astype(np.float32),
        found,
    )


def file_name(key: Key) -> str:
    return "-".join(key) + ".npz"


def write_predictions(
    output: Path, points: Iterable[tuple[Case, TopPoints]], *, model: str,
    checkpoint: dict[str, str] | None, settings: dict[str, Any], pins: Pins = MATCH_001,
) -> None:
    """Publish a complete directory at once. An existing one is never overwritten.

    ``checkpoint`` is ``{"path", "sha256"}``, or None for a reference without weights.
    """
    if checkpoint is not None:
        sha256_value(checkpoint["sha256"], "checkpoint")
    if output.exists():
        raise FileExistsError(output)
    status = subprocess.check_output(
        ["git", "-C", str(PROJECT_ROOT), "status", "--porcelain", "--", "src"], text=True
    )
    commit = git_commit()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as parent:
        pending = Path(parent) / output.name
        pending.mkdir()
        rows = []
        for case, prediction in points:
            if not np.array_equal(prediction.frame, case.frame):
                raise ValueError(f"{case.key}: predictions are not on the 30 Hz axis")
            path = pending / file_name(case.key)
            np.savez(path, **{name: getattr(prediction, name) for name in ARRAYS})
            rows.append(dict(clip=case.clip, camera=case.camera, file=path.name,
                             frames=len(case.frame), sha256=file_sha256(path)))
        save_json(
            dict(
                schema=SCHEMA, model=model, checkpoint=checkpoint, settings=settings,
                dataset_digest=pins.dataset_digest, timeline_sha256=pins.timeline_sha256,
                commit=commit, uncommitted_source=bool(status),
                run_id=os.environ.get("TENNIS_RUN_ID"), examples=rows,
            ),
            pending / "manifest.json",
        )
        renameat2(pending, output, flags=RENAME_NOREPLACE)


@dataclass(frozen=True)
class PredictionSet:
    manifest: dict[str, Any]
    manifest_sha256: str
    points: dict[Key, TopPoints]


def read_predictions(
    directory: Path, cases: tuple[Case, ...], *, pins: Pins = MATCH_001
) -> PredictionSet:
    """Open predictions covering exactly the evaluated views and frames."""
    manifest = load_json(directory / "manifest.json")
    if manifest["schema"] != SCHEMA or (
        manifest["dataset_digest"], manifest["timeline_sha256"]
    ) != (pins.dataset_digest, pins.timeline_sha256):
        raise ValueError(f"{directory}: predictions belong to other data or another format")
    if manifest["uncommitted_source"]:
        _LOGGER.warning(
            "%s: made with uncommitted changes under src/, so commit %s may not reproduce it",
            directory, manifest["commit"],
        )
    rows = {(row["clip"], row["camera"]): row for row in manifest["examples"]}
    if len(rows) != len(manifest["examples"]) or rows.keys() != {case.key for case in cases}:
        raise ValueError(f"{directory}: predictions do not cover the evaluated views once each")
    points = {}
    for case in cases:
        row = rows[case.key]
        path = FileRef.from_manifest(directory, dict(path=row["file"], sha256=row["sha256"])).verify()
        with np.load(path, allow_pickle=False) as data:
            if sorted(data.files) != list(ARRAYS):
                raise ValueError(f"{path}: expected exactly the arrays {ARRAYS}")
            prediction = TopPoints(**{name: data[name] for name in ARRAYS})
        if not np.array_equal(prediction.frame, case.frame):
            raise ValueError(f"{path}: predictions are not on the 30 Hz axis")
        points[case.key] = prediction
    return PredictionSet(manifest, file_sha256(directory / "manifest.json"), points)
