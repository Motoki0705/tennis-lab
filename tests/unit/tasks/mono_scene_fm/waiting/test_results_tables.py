"""Two turns of one window, whose means and shares follow by hand."""

from typing import Any

from src.tasks.mono_scene_fm.waiting.results_tables import (
    beside,
    conversion_rows,
    hours_rows,
    repeats,
    supply,
    text,
    updates,
)


def turn(kind: str, repeat: int, seconds: float, hits: float) -> dict[str, Any]:
    def spread(mean: float) -> dict[str, float]:
        return dict(mean=mean, p50=mean / 2, p95=2 * mean, max=3 * mean)

    part = dict(
        updates=200,
        seconds=spread(seconds),
        wait_seconds=spread(seconds / 2),
        decode_seconds=spread(0.004),
        compute_seconds=spread(seconds / 4),
        late_updates=10 * (repeat + 1),
        found_in_ram=dict(updates=hits, bytes=hits / 2),
        read_mb_per_update=100.0,
        moved_mb_per_update=200.0,
        copy_seconds=spread(0.01),
        grids=dict(hash_seconds=6.0 * (repeat + 1), updates=30),
    )
    return dict(
        kind=kind,
        repeat=repeat,
        read_mb_per_s=120.0 + repeat,
        peak_allocated=(40 + repeat) * 10**9,
        peak_reserved=50 * 10**9,
        all=part,
        steady=part | dict(seconds=spread(seconds - 0.1)),
    )


TURNS = [turn("BF16", 0, 1.0, 0.25), turn("BF16", 1, 1.5, 0.75)]
HOURS: dict[str, Any] = dict(
    bf16=20.0,
    codes=15.0,
    codes_then_bf16=22.0,
    saved=dict(codes=0.25, codes_then_bf16=-0.1),
    heaviest=2.123,
    last_stage=dict(bf16=8.0, Q1=7.0),
)
WINDOW = dict(
    compute_seconds=0.3,
    compute_by_line=0.4,
    forecast=dict(seconds=1.0, wait_seconds=0.5),
    replayed=dict(wait_seconds=0.625),
)
LINE = dict(seconds=0.1, seconds_per_frame=0.002, updates=9)
CONVERSION = dict(
    workers=8,
    written=dict(
        files=1280,
        source_bytes=300 * 10**9,
        bytes=60 * 10**9,
        wall_seconds=3600.0,
        thread_seconds=dict(read=14400.0, check=288.0, encode=2880.0, write=7200.0),
    ),
)


def test_a_window_is_the_mean_of_its_turns_and_its_longest_update():
    assert updates(TURNS) == (
        ["1.250", "0.625", "2.500", "4.50", "0.625", "15/200", "4.0", "0.312"]
    )
    assert repeats(TURNS) == ["1.000・1.500", "0.500", "0.900・1.400", "120・121"]
    assert beside(TURNS, WINDOW) == (
        ["1.250", "1.000", "+25.0%", "0.625", "0.500", "0.625", "0.750"]
    )
    assert supply(TURNS) == (
        ["50.0%", "25.0%", "100.0", "200", "10.0", "0.30", "41.0", "50.0"]
    )


def test_what_the_threads_did_adds_up_to_the_whole():
    assert conversion_rows(CONVERSION) == [
        ["読み", "14,400", "50.0%"],
        ["照合", "288", "1.0%"],
        ["符号化", "2,880", "10.0%"],
        ["書き", "7,200", "25.0%"],
        ["残り", "4,032", "14.0%"],
    ]


def test_hours_say_what_is_saved_and_what_is_lost():
    hours = dict(light=HOURS, middle=HOURS, heavy=HOURS | dict(heaviest=None))
    bf16, codes, back, limit, last = hours_rows(hours, "Q1")
    assert bf16[1:] == ["20.00"] * 3 and codes[1:] == ["15.00（-25.0%）"] * 3
    assert back[1:] == ["22.00（+10.0%）"] * 3
    assert limit[1:] == ["2.1 倍", "2.1 倍", "なし"]
    assert last[1:] == ["8.00／7.00（-12.5%）"] * 3


def test_what_was_left_out_is_named():
    usage = dict(
        memory=dict(
            gpu_total_bytes=80e9, gpu_min_free_bytes=30e9, ram_min_available_bytes=9e9
        ),
        process=dict(peak_private_bytes=3e9),
    )
    coded = [turn("Q1", 0, 0.5, 0.5), dict(kind="Q1", repeat=1, left_out="no time")]
    hours = dict(light=HOURS, middle=HOURS, heavy=HOURS) | dict(
        mb_per_s=128.0, decode_seconds_per_gb=0.01, convert_hours=1.0, common_hours=1.7
    )
    found = text(
        {"fm usual": usage | dict(turns=TURNS + coded)},
        dict(windows={"fm usual": {}, "ft usual": dict(left_out="no time")}),
        CONVERSION,
        dict(
            scheme="Q1",
            windows={"fm usual": dict(BF16=WINDOW, Q1=WINDOW)},
            hours=hours,
            hours_of_timing=hours | dict(heavy=HOURS | dict(bf16=30.0)),
            lines_of_timing=dict(plain=LINE, draws=LINE),
            references=[dict(mb_per_s=150.0, room_of_bf16=290e9, hours=hours)],
            spread_hours=1.184,
        ),
    )
    assert "計らなかった物: ft usual、fm usual の Q1 2 回目。" in found
    assert "| fm usual | 50.0 | 30.0 | 3.0 | 9.0 |" in found
    # 360 GB in an hour.
    assert "3,600 秒（1.00 時間）、読みと書きの合計で 100 MB/s" in found
    assert "描かない更新は 0.1000 ＋ 0.002000 × 時刻数" in found
    assert "| BF16 | 20.00 | 20.00 | 30.00 |" in found
    assert "| 150 MB/s | 290.0 GB | -25.0%、2.1 倍 |" in found
    assert "ばらつきは 1.18 時間。" in found
