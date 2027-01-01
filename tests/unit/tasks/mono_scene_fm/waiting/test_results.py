"""Measured updates whose waits follow from the same simple rules by hand."""

from typing import Any

import pytest

from src.tasks.mono_scene_fm.selfcorrect.config import load
from src.tasks.mono_scene_fm.waiting import results
from src.tasks.mono_scene_fm.waiting.order import Update, View
from src.tasks.mono_scene_fm.waiting.plan import Case, Extra
from src.tasks.mono_scene_fm.waiting.real import BF16, Window
from src.tasks.mono_scene_fm.waiting.results import (
    decode_seconds_per_gb,
    heavier,
    hours,
    largest,
    spread_hours,
    stored,
    through,
    window_report,
)

CFG = load()
STEP = 28 * 48 * 768 * 2  # bytes of two frames
VIEWS = [View("a", 200, 100 * STEP, 7), View("b", 400, 200 * STEP, 7)]
# The second update of the order is the first one of the window. It reads, the next one
# finds its grid in RAM, and the last one reads. All of them drew in the run.
ORDER = [
    Update(1, False, 1),
    Update(0, False, 1),
    Update(1, True, 1),
    Update(0, True, 2),
]
WINDOW = Window("some", 2, 3, False, 1)
COSTS = dict(
    plain=dict(seconds=0.5, seconds_per_frame=0.001),
    draws=dict(seconds=100.0, seconds_per_frame=1.0),
    copy_seconds_per_gb=0.0,
    unpack_seconds_per_frame=0.0,
    restore_seconds_per_frame=0.0,
)


def measured(
    read: float, compute: float, decode: float
) -> tuple[list[Any], list[float]]:
    """Rows of the window if a read of ``a`` takes ``read`` seconds, and its waits."""
    work = compute + decode
    waits = [read, 0.0, max(0.0, 2 * read - (read + 2 * work))]
    rows = []
    for update, wait in zip(ORDER[1:], waits, strict=True):
        row = dict(
            name=VIEWS[update.view].name,
            flipped=update.mirrored,
            redrawn=False,
            seconds=wait + work,
            prefetch_wait_seconds=wait + decode,
            film_wait_seconds=0.0,
            decode_seconds=decode,
        )
        rows.append(row | (dict(disk_bytes=1) if update.view == 0 else {}))
    return rows, waits


def about(kind: str, rate: float) -> dict[str, Any]:
    means = {
        f"{key}_seconds": dict(mean=1.0) for key in ("wait", "decode", "compute")
    } | dict(seconds=dict(mean=3.0))
    return dict(kind=kind, repeat=0, read_mb_per_s=rate, all=means, steady=means)


def test_the_waits_follow_from_the_measured_seconds_and_the_rate():
    # BF16 is read in 3 s, and its codes in 17/32 of it.
    rate = VIEWS[0].feature_bytes / 1e6 / 3
    plain, waits = measured(3.0, 1.0, 0.0)
    coded, fewer = measured(3.0 * 17 / 32, 1.0, 0.25)
    assert waits == [3, 0, 1] and fewer == [3 * 17 / 32, 0, 0]
    turns = [about(BF16, rate), about("Q1", rate), dict(kind=BF16, left_out="no time")]
    found = window_report(
        WINDOW,
        dict(turns=turns),
        {BF16: [plain], "Q1": [coded]},
        VIEWS,
        ORDER,
        COSTS,
        CFG,
    )
    for kind, rows in ((BF16, plain), ("Q1", coded)):
        row = found[kind]
        mean = sum(r["seconds"] for r in rows) / 3
        assert row["seconds"] == pytest.approx(mean)
        assert row["replayed"]["seconds"] == pytest.approx(mean)
        assert row["compute_seconds"] == pytest.approx(1.0)
        # Nothing was drawn, so the line is that of the updates that draw nothing.
        assert row["compute_by_line"] == pytest.approx(0.5 + 0.8 / 3)
        assert len(row["turns"]) == 1
    assert found[BF16]["replayed"]["wait_seconds"] == pytest.approx(4 / 3)
    assert found["Q1"]["replayed"]["wait_seconds"] == pytest.approx(sum(fewer) / 3)
    assert found["Q1"]["decode_seconds"] == pytest.approx(0.25)


def test_updates_of_another_order_are_refused():
    rows, _ = measured(3.0, 1.0, 0.0)
    rows[1]["flipped"] = False
    with pytest.raises(ValueError, match="not those of the order"):
        window_report(
            WINDOW,
            dict(turns=[about(BF16, 1.0)]),
            {BF16: [rows]},
            VIEWS,
            ORDER,
            COSTS,
            CFG,
        )


def test_the_decoding_is_told_for_a_gb_of_bf16():
    rows = [dict(name="a", decode_seconds=0.1), dict(name="b", decode_seconds=0.2)]
    assert decode_seconds_per_gb(rows, dict(a=10**9, b=2 * 10**9)) == pytest.approx(0.1)
    assert stored(VIEWS[0], CFG, "Q1") == VIEWS[0].feature_bytes * 17 / 32


def test_a_line_goes_through_the_work_and_not_the_waits():
    def row(frames, drawn, work, wait):
        seconds = dict(seconds=work + 3 * wait, prefetch_wait_seconds=2 * wait)
        return dict(frames=frames, redrawn=drawn, film_wait_seconds=wait) | seconds

    rows = [row(100, False, 0.3, 1.0), row(300, False, 0.5, 0.0)]
    # The two turns of 300 frames are apart by 0.2 s, and the line is between them.
    rows += [row(100, True, 2.0, 0.5), row(300, True, 3.9, 0), row(300, True, 4.1, 2)]
    found = through(rows, COSTS)
    assert found["plain"] == pytest.approx(
        dict(seconds=0.2, seconds_per_frame=0.001, updates=2)
    )
    assert found["draws"] == pytest.approx(
        dict(seconds=1.0, seconds_per_frame=0.01, updates=3)
    )
    assert found["copy_seconds_per_gb"] == COSTS["copy_seconds_per_gb"]


def test_the_hours_take_the_measured_conversion_and_decoding(monkeypatch):
    seen, rooms = {}, {}

    def run(views, order, costs, sizes, extras, case):
        seen[case.method] = sizes[case.method], extras.get(case.method), case.rate
        rooms[case.method] = case.room
        # An hour for everything, and ten in BF16.
        size = 10.0 if case.method == "bf16" else 1.0
        names = ("fm", *(f"rollout x{t:g}" for t in (1, 1.5, 3)))
        names += tuple(f"visual x{t:g} {s:g}" for t, s in results.CHOICES.values())
        return dict(
            fill_hours=size,
            convert_hours=0.0,
            stages={n: dict(hours=size) for n in names},
        )

    def heavier(views, order, costs, sizes, extra, case, times, share):
        assert sizes == seen[case.method][0] and case.rate == 131.0
        assert case.room == rooms[case.method]
        assert extra == (Extra() if case.method == "bf16" else Extra(0.03))
        return lambda factor: 40.0 if case.method == "bf16" else 4 * factor

    monkeypatch.setattr(results, "run", run)
    monkeypatch.setattr(results, "heavier", heavier)
    conversion = dict(written=dict(wall_seconds=7200.0))
    found = hours(VIEWS, ORDER, COSTS, CFG, "Q1", 0.03, 131.0, conversion)
    assert seen["Q1"] == (
        [v.feature_bytes * 17 / 32 for v in VIEWS] * 2,
        Extra(0.03),
        131.0,
    )
    assert seen["bf16"] == ([v.feature_bytes for v in VIEWS] * 2, None, 131.0)
    # Four parts each, 2 h for the conversion, and at the end two parts in BF16.
    # Validations and the last evaluation take the same of all: 4,158 s and 1,958 s.
    common = 6116 / 3600
    assert found["middle"]["bf16"] == pytest.approx(common + 40)
    assert found["middle"]["codes"] == pytest.approx(common + 2 + 4)
    assert found["middle"]["codes_then_bf16"] == pytest.approx(common + 2 + 3 + 20)
    assert found["middle"]["saved"]["codes"] == pytest.approx(34 / (common + 40))
    assert found["middle"]["last_stage"] == dict(bf16=10.0, Q1=1.0)
    assert set(rooms.values()) == {results.ROOM / 1e9}
    # The codes may take 95% of the hours of BF16, with the conversion and the rest.
    most = (0.95 * (common + 40) - common - 2) / 4
    assert found["middle"]["heaviest"] == pytest.approx(most, abs=0.01)
    # More room is for BF16 alone.
    hours(VIEWS, ORDER, COSTS, CFG, "Q1", 0.03, 131.0, conversion, 290e9)
    assert rooms == dict(bf16=290.0, Q1=results.ROOM / 1e9)


def test_only_the_work_of_the_network_becomes_heavier(monkeypatch):
    stages = dict(fm=(0, 2), rollout=(2, 3), visual=(3, 4))
    monkeypatch.setattr(results, "STAGES", stages)
    sizes = [float(v.feature_bytes) for v in VIEWS] * 2
    case = Case("bf16", "fixed", 10.0, 100.0)  # all of them are in RAM
    whole = heavier(VIEWS, ORDER, COSTS, sizes, Extra(0.5), case, 1.5, 1.0)
    # 0.7 and 0.9 s, and with the rollout half more. The last one draws for 300 s.
    decode = 0.5 * 600 * STEP / 1e9
    fill = 600 * STEP / 1e8
    once = 0.9 + 0.7 + 1.5 * 0.9 + 300 + 0.5 * 0.7
    twice = 2 * (0.9 + 0.7) + 3 * 0.9 + 300 + 2 * 0.7
    assert whole(1.0) * 3600 == pytest.approx(once + decode + fill)
    assert whole(2.0) * 3600 == pytest.approx(twice + decode + fill)


def test_the_largest_factor_that_saves_enough():
    assert largest(lambda factor: 0.35 - 0.1 * factor) == pytest.approx(3, abs=0.01)
    assert largest(lambda factor: 0.04 / factor) is None
    with pytest.raises(ValueError, match="with 64.0 times"):
        largest(lambda factor: 0.5)


def test_the_turns_are_apart_by_hours_of_a_whole_run():
    def kind(*seconds):
        return dict(turns=[dict(all_seconds=s) for s in seconds])

    windows = {
        "fm usual": dict(a=kind(1.5, 1.41, 1.59), b=kind(0.4, 0.4, 0.4)),
        "ft usual": dict(a=kind(2.0, 2.0, 2.0), b=kind(2.0, 2.36, 2.1)),
    }
    # 0.18 s of 40,000 updates and 0.36 s of 10,000.
    assert spread_hours(windows) == pytest.approx(2 + 1)
    assert spread_hours({"fm usual": windows["fm usual"]}) is None
