"""Run measurements one after the other. A failed one does not take the others along."""

from __future__ import annotations

import statistics
import time
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch

from src.utils.io import save_json

from ..features.inputs import Row


def run_items(items: Mapping[str, Callable[[], Row]], output: Path) -> list[str]:
    """Write ``NAME.json`` as soon as an item ends, and return the names that failed.

    An item reports what it found wrong under ``problems``, and keeps its numbers. An
    exception leaves its traceback. The caller ends with an error if a name comes back.
    """
    output.mkdir(parents=True, exist_ok=True)
    taken = [name for name in items if (output / f"{name}.json").exists()]
    if taken:
        raise FileExistsError(f"{output} already has {taken}")
    failed = []
    for name, item in items.items():
        start = time.monotonic()
        record: Row = dict(name=name)
        try:
            result = item()
            record.update(ok=not result.get("problems"), result=result)
        except Exception:  # noqa: BLE001 - recorded, and the run fails at its end
            record.update(ok=False, error=traceback.format_exc())
        record["seconds"] = time.monotonic() - start
        save_json(record, output / f"{name}.json")
        print(f"{name}: ok={record['ok']} {record['seconds']:.1f} s", flush=True)
        if not record["ok"]:
            print(record.get("error") or record["result"]["problems"], flush=True)
            failed.append(name)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return failed


def measure(function: Callable[[], Any], repeats: int = 3) -> Row:
    """Seconds with the GPU at rest before and after. The first call is on its own."""
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    seconds = []
    for _ in range(repeats + 1):
        start = time.perf_counter()
        function()
        if cuda:
            torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
    return dict(
        first_seconds=seconds[0],
        seconds=statistics.median(seconds[1:]),
        all_seconds=seconds[1:],
        **(
            dict(
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
            )
            if cuda
            else {}
        ),
    )
