"""The tables of ``E037-timing.md``, from the outputs of ``real`` and ``results``.

    python -m src.tasks.mono_scene_fm.waiting.results_tables TIMING \
        --conversion FILE --report FILE --output FILE

Every number of a window is the mean over its turns, and the longest is that of all.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from src.utils.io import load_json

from ..compression.tables import table
from ..features.inputs import Row
from .real import BF16

STAGES = dict(light="軽い", middle="中間", heavy="重い")
PARTS = dict(read="読み", check="照合", encode="符号化", write="書き")
Value = Callable[[Row], float]


def mean(turns: Sequence[Row], value: Value) -> float:
    return sum(value(turn) for turn in turns) / len(turns)


def updates(turns: Sequence[Row]) -> list[str]:
    def of(key: str, what: str = "mean") -> float:
        return mean(turns, lambda turn: turn["all"][key][what])

    longest = max(turn["all"]["seconds"]["max"] for turn in turns)
    late = mean(turns, lambda turn: turn["all"]["late_updates"])
    return [
        *(f"{of('seconds', what):.3f}" for what in ("mean", "p50", "p95")),
        f"{longest:.2f}",
        f"{of('wait_seconds'):.3f}",
        f"{late:.0f}/{turns[0]['all']['updates']}",
        f"{1000 * of('decode_seconds'):.1f}",
        f"{of('compute_seconds'):.3f}",
    ]


def repeats(turns: Sequence[Row]) -> list[str]:
    def each(values: Sequence[float], digits: int) -> str:
        return "・".join(f"{x:.{digits}f}" for x in values)

    seconds = [turn["all"]["seconds"]["mean"] for turn in turns]
    return [
        each(seconds, 3),
        f"{max(seconds) - min(seconds):.3f}",
        each([turn["steady"]["seconds"]["mean"] for turn in turns], 3),
        each([turn["read_mb_per_s"] for turn in turns], 0),
    ]


def beside(turns: Sequence[Row], report: Row) -> list[str]:
    measured = mean(turns, lambda turn: turn["all"]["seconds"]["mean"])
    forecast = report["forecast"]
    return [
        f"{measured:.3f}",
        f"{forecast['seconds']:.3f}",
        f"{100 * (measured / forecast['seconds'] - 1):+.1f}%",
        f"{mean(turns, lambda turn: turn['all']['wait_seconds']['mean']):.3f}",
        f"{forecast['wait_seconds']:.3f}",
        f"{report['replayed']['wait_seconds']:.3f}",
        f"{report['compute_seconds'] / report['compute_by_line']:.3f}",
    ]


def supply(turns: Sequence[Row]) -> list[str]:
    def of(value: Value) -> float:
        return mean(turns, lambda turn: value(turn["all"]))

    found = (
        of(lambda part: part["found_in_ram"]["updates"]),
        of(lambda part: part["found_in_ram"]["bytes"]),
    )
    hashed = of(lambda part: part["grids"]["hash_seconds"] / part["grids"]["updates"])
    return [
        *(f"{100 * share:.1f}%" for share in found),
        f"{of(lambda part: part['read_mb_per_update']):.1f}",
        f"{of(lambda part: part['moved_mb_per_update']):.0f}",
        f"{1000 * of(lambda part: part['copy_seconds']['mean']):.1f}",
        f"{hashed:.2f}",
        *(
            f"{max(turn[key] for turn in turns) / 1e9:.1f}"
            for key in ("peak_allocated", "peak_reserved")
        ),
    ]


def memory(found: Row) -> list[str]:
    usage, process = found["memory"], found["process"]
    used = usage["gpu_total_bytes"] - usage["gpu_min_free_bytes"]
    sizes = (
        used,
        usage["gpu_min_free_bytes"],
        process["peak_private_bytes"],
        usage["ram_min_available_bytes"],
    )
    return [f"{size / 1e9:.1f}" for size in sizes]


def filling(filled: Row) -> list[str]:
    return [
        str(filled["grids"]),
        f"{filled['bytes'] / 1e9:.1f}",
        f"{filled['seconds']:.0f}",
        f"{filled['mb_per_s']:.0f}",
        f"{filled['register_seconds']:.1f}",
    ]


def conversion_rows(found: Row) -> list[list[str]]:
    threads = found["written"]["thread_seconds"]
    whole = found["written"]["wall_seconds"] * found["workers"]
    parts = {name: threads[key] for key, name in PARTS.items()}
    parts["残り"] = whole - sum(parts.values())
    return [[k, f"{s:,.0f}", f"{100 * s / whole:.1f}%"] for k, s in parts.items()]


def hours_rows(hours: Row, scheme: str) -> list[list[str]]:
    def line(title: str, text: Callable[[Row], str]) -> list[str]:
        return [title, *(text(hours[name]) for name in STAGES)]

    def way(key: str) -> Callable[[Row], str]:
        return lambda row: f"{row[key]:.2f}（{-100 * row['saved'][key]:+.1f}%）"

    def limit(row: Row) -> str:
        return "なし" if row["heaviest"] is None else f"{row['heaviest']:.1f} 倍"

    def last(row: Row) -> str:
        old, new = (row["last_stage"][kind] for kind in ("bf16", scheme))
        return f"{old:.2f}／{new:.2f}（{100 * (new / old - 1):+.1f}%）"

    return [
        line("BF16", lambda row: f"{row['bf16']:.2f}"),
        line("最後まで符号", way("codes")),
        line("後半 10,000 更新を BF16 に戻す", way("codes_then_bf16")),
        line("損益の分かれ目（モデルの計算の重さ）", limit),
        line("参考: 最後の 10,000 更新だけ、BF16／符号", last),
    ]


def reference_rows(references: Sequence[Row]) -> list[list[str]]:
    def text(row: Row) -> str:
        saved, limit = -100 * row["saved"]["codes"], row["heaviest"]
        return f"{saved:+.1f}%、{'なし' if limit is None else f'{limit:.1f} 倍'}"

    return [
        [
            f"{found['mb_per_s']:.0f} MB/s",
            f"{found['room_of_bf16'] / 1e9:.1f} GB",
            *(text(found["hours"][name]) for name in STAGES),
        ]
        for found in references
    ]


def lines_text(lines: Row) -> str:
    return "、".join(
        f"{name} {line['seconds']:.4f} ＋ {line['seconds_per_frame']:.6f} × 時刻数"
        for name, line in (
            ("描かない更新は", lines["plain"]),
            ("描く更新は", lines["draws"]),
        )
    )


def text(windows: Mapping[str, Row], summary: Row, conversion: Row, report: Row) -> str:
    pairs = [
        (name, kind, [t for t in found["turns"] if t["kind"] == kind and "all" in t])
        for name, found in windows.items()
        for kind in (BF16, report["scheme"])
    ]
    left = [name for name, w in summary["windows"].items() if "left_out" in w]
    left += [
        f"{name} の {turn['kind']} {turn['repeat'] + 1} 回目"
        for name, found in windows.items()
        for turn in found["turns"]
        if "left_out" in turn
    ]

    def grid(heads: Sequence[str], row: Callable[[Sequence[Row]], list[str]]) -> str:
        found: str = table(
            ["区間", "方式", *heads],
            [[name, kind, *row(turns)] for name, kind, turns in pairs],
        )
        return found

    written, hours = conversion["written"], report["hours"]
    moved = (written["source_bytes"] + written["bytes"]) / 1e6
    compared = [
        [name, kind, *beside(turns, report["windows"][name][kind])]
        for name, kind, turns in pairs
    ]
    heads = ["実測", "計算", "差", "待ち、実測", "待ち、計算", "待ち、計算し直し"]
    return "\n\n".join(
        [
            "## 1 更新の時間",
            "秒（復号だけミリ秒）。待ちに復号は入らない。「遅れ」は 0.1 秒より長く待った"
            "更新の数。",
            grid(
                ["平均", "p50", "p95", "最大", "待ち", "遅れ", "復号", "計算"], updates
            ),
            f"時間が足りずに計らなかった物: {'、'.join(left) or 'なし'}。",
            "## 回ごとの値",
            "1 更新の平均、秒。「始めの後」は、始めの 20 更新を除いた値。MB/s は読みの速さ。",
            grid(["回ごと", "最大−最小", "始めの後", "MB/s"], repeats),
            "## 計算との比較",
            "「計算」は 128 MB/s と旧 C の 1 次式で、復号を入れていない。「計算し直し」は、"
            "計時した計算の秒と読みの速さを入れ、待ちだけを計算した値。",
            table(["区間", "方式", *heads, "計算の秒 ÷ 1 次式"], compared),
            "## 特徴の届け方",
            "SHA-256 は、読んだ 1 例あたりの秒。メモリーは GB。",
            grid(
                [
                    "RAM にあった更新",
                    "同、バイト",
                    "読み MB/更新",
                    "転送 MB/更新",
                    "転送 ミリ秒",
                    "SHA-256",
                    "GPU の割り当て、最大",
                    "GPU の予約、最大",
                ],
                supply,
            ),
            "## 区間ごとのメモリー",
            "GB。GPU は親のプロセスも入る。",
            table(
                [
                    "区間",
                    "GPU の使用、最大",
                    "GPU の空き、最小",
                    "特徴のほかの RAM、最大",
                    "サーバーの RAM の空き、最小",
                ],
                [[name, *memory(found)] for name, found in windows.items()],
            ),
            "## 計時の前の充填",
            "その区間に出る例のうち、50,000 更新の学習で常駐する物だけ。",
            table(
                ["区間", "方式", "例", "GB", "秒", "MB/s", "登録 秒"],
                [
                    [name, kind, *filling(filled)]
                    for name, w in summary["windows"].items()
                    for kind, filled in w.get("filled", {}).items()
                ],
            ),
            "## 変換",
            f"{written['files']:,} 例。{written['source_bytes'] / 1e9:.1f} GB を読み、"
            f"{written['bytes'] / 1e9:.1f} GB を書いた。{written['wall_seconds']:,.0f} 秒"
            f"（{written['wall_seconds'] / 3600:.2f} 時間）、読みと書きの合計で "
            f"{moved / written['wall_seconds']:.0f} MB/s。表は {conversion['workers']} "
            "スレッドの合計で、読みと書きには上限を守る待ちを含む。",
            table(["部分", "秒", "割合"], conversion_rows(conversion)),
            "## 50,000 更新の総時間",
            f"時間。実測を入れた計算で、通しの実測ではない。読み {hours['mb_per_s']:.0f} "
            f"MB/s、復号 {1000 * hours['decode_seconds_per_gb']:.1f} ミリ秒/GB、変換 "
            f"{hours['convert_hours']:.2f} 時間、検証・保存・最後の評価 "
            f"{hours['common_hours']:.2f} 時間。",
            table(
                ["Rollout の重さ", *STAGES.values()],
                hours_rows(hours, report["scheme"]),
            ),
            f"ばらつきは {report['spread_hours']:.2f} 時間。",
            "### 結果の後に足した参考",
            "判定に使った値は上の表だけ。モデルの計算の秒は、旧 C の 1 次式。計時した更新に引き直した 1 次式"
            f"（{lines_text(report['lines_of_timing'])}）では、次になる。",
            table(
                ["Rollout の重さ", *STAGES.values()],
                hours_rows(report["hours_of_timing"], report["scheme"]),
            ),
            "読みの速さか、BF16 の枠だけを替えた時の、最後まで符号にする案の差と"
            "損益の分かれ目。符号の枠は替えない。計算の秒は旧 C の 1 次式。",
            table(
                ["読み", "BF16 の枠", *STAGES.values()],
                reference_rows(report["references"]),
            ),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timing", type=Path, help="the outputs of ``real``")
    parser.add_argument("--conversion", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True, help="of ``results``")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = load_json(args.report)
    windows = {
        name: load_json(args.timing / f"{name.replace(' ', '-')}.json")
        for name in report["windows"]
    }
    summary = load_json(args.timing / "summary.json")
    found = text(windows, summary, load_json(args.conversion), report)
    args.output.write_text(found + "\n")


if __name__ == "__main__":
    main()
