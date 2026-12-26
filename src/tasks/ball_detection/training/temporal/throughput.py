"""Speed, input wait, memory and training loss of a temporal run, without validation."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean, median
from typing import Any


def summarize_updates(run: Path, *, warmup: int) -> dict[str, Any]:
    """Skip the first ``warmup`` updates, which include compilation, in every rate.

    ``projected_seconds`` covers the updates of the whole budget, without start-up,
    image verification and checkpoint writes.
    """
    budget = json.loads((run / "run.json").read_text())["recipe"]["budget"]
    rows = [json.loads(line) for line in (run / "train.jsonl").read_text().splitlines()]
    steady = rows[warmup:]
    if warmup < 0 or not steady:
        raise ValueError(f"Need more than {warmup} finished updates, found {len(rows)}")
    seconds = [row["seconds"] for row in steady]
    peaks = {
        name: max((row[name] for row in rows if row[name] is not None), default=None)
        for name in ("peak_vram_bytes", "peak_reserved_vram_bytes")
    }
    third = max(len(rows) // 3, 1)
    return dict(
        updates=len(rows),
        excluded_updates=warmup,
        excluded_seconds=sum(row["seconds"] for row in rows[:warmup]),
        median_seconds_per_update=median(seconds),
        mean_seconds_per_update=fmean(seconds),
        data_wait_fraction=sum(row["data_wait_seconds"] for row in steady) / sum(seconds),
        **peaks,
        train_loss_first_third=fmean(row["loss"] for row in rows[:third]),
        train_loss_last_third=fmean(row["loss"] for row in rows[-third:]),
        budget_updates=budget["updates"],
        projected_seconds=sum(row["seconds"] for row in rows[:warmup])
        + fmean(seconds) * (budget["updates"] - warmup),
    )
