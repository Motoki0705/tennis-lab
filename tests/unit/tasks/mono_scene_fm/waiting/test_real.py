"""The turns of a window, with a clock that only the updates move."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from src.tasks.mono_scene_fm.waiting import real
from src.tasks.mono_scene_fm.waiting.real import BF16, Plan, turns


def test_a_turn_that_would_not_end_in_time_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]
    now = SimpleNamespace(time=lambda: clock[0], monotonic=lambda: clock[0])
    monkeypatch.setattr(real, "time", now)
    disk = SimpleNamespace(bytes=0, busy_seconds=lambda: clock[0] / 2)
    monkeypatch.setattr(real, "disk_of", lambda data: disk)
    made = []

    def advance(data: Any, order: Any) -> Any:
        for update in order:
            made.append((data, update))
            clock[0] += 5.0
            disk.bytes += 10**7
            yield dict(
                seconds=5.0,
                prefetch_wait_seconds=1.0,
                film_wait_seconds=0.0,
                decode_seconds=0.25,
                feature_bytes=10**7,
                transfer_seconds=0.1,
                redrawn=False,
            )

    plan = Plan(windows=(), repeats=2, warm=1, filling=1)
    sets: Any = {BF16: "b", "Q1": "q"}
    order: Any = ["warm", "one", "two"]
    # Both warm up until 10. Turns of 10 s end at 20 and 30, and a third one, for which
    # 11 s have to be left, would begin at 30.
    found = list(turns(plan, sets, order, advance, torch.device("cpu"), ends=40.0))
    assert made[:2] == [("b", "warm"), ("q", "warm")]
    assert made[2:] == [(s, u) for s in "bq" for u in ("one", "two")]
    assert [(t["kind"], t["repeat"], "left_out" in t) for t, _ in found] == [
        (BF16, 0, False),
        ("Q1", 0, False),
        ("Q1", 1, True),
        (BF16, 1, True),
    ]
    about, rows = found[0]
    assert len(rows) == 2 and about["wall_seconds"] == 10
    # 20 MB, and the disk was busy for half of the 10 s.
    assert about["read_mb_per_s"] == pytest.approx(4)
    every = about["all"]
    assert every["wait_seconds"]["mean"] == pytest.approx(0.75)
    assert every["decode_seconds"]["mean"] == pytest.approx(0.25)
    assert every["compute_seconds"]["mean"] == pytest.approx(4)
    assert about["steady"]["updates"] == 1
