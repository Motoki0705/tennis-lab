"""The results of ``measure`` as tables, and what the rule of E037 lets through.

python -m src.tasks.mono_scene_fm.compression.tables RESULTS [--views CSV --sizes OUT] \
    > tables.md

An error is taken within each view first. The mean is over the 18 views of 18 clips. The
mirrored views and the long one are only in the table of the pairs. ``--sizes`` writes what
all files of the training would take, in proportion to their grids, for ``waiting.plan``.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from ..features.inputs import Row
from .measure import LOCAL, STORED
from .regions import REGIONS

TOTAL_GB = 469.02  # of all 1,280 views in BF16
UPDATE_GB = 0.366  # of the one view that an update reads, on average
NAMES = dict(
    all="全体",
    ball="球",
    hands="手元",
    shot="打球",
    bounce="バウンド",
    hidden="遮蔽",
    background="背景",
)


def table(head: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = [head, ["---"] + ["---:"] * (len(head) - 1), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def read(directory: Path, views: Sequence[str]) -> list[Row]:
    return [
        json.loads((directory / f"{v.replace('/', '-')}.json").read_text())
        for v in views
    ]


def over_clips(
    views: list[Row], scheme: str, region: str, value: str, point: int
) -> list[float]:
    """``point`` 0 is the median of the view, 1 its bad end and 2 its worst token."""
    found = [
        v["rounding"] if scheme == "BF16" else v["schemes"][scheme]["regions"]
        for v in views
    ]
    return [f[region][value][point] for f in found if region in f]


def share(views: list[Row], scheme: str) -> float:
    """Of the bytes in BF16, over all files."""
    size = sum(v["schemes"][scheme]["bytes"] for v in views)
    return float(size / sum(v["bf16_bytes"] for v in views))


def region_error(views: list[Row], scheme: str) -> float:
    """What the rule compares: p95 of the relative L2, of the ball or of the hands."""
    return max(
        float(np.mean(over_clips(views, scheme, r, "relative", 1)))
        for r in ("ball", "hands")
    )


def percent(x: float) -> str:
    return f"{100 * x:.3f}"


def lossy(views: list[Row]) -> str:
    names = list(views[0]["schemes"])
    first = region_error(views, "Q1")
    sizes = table(
        [
            "方式",
            "BF16 の何倍",
            "全部で GB",
            "領域の誤差 %",
            "Q1 の何倍",
            "一番悪いクリップ %",
        ],
        [
            [
                n,
                f"{share(views, n):.4f}",
                f"{share(views, n) * TOTAL_GB:.1f}",
                percent(region_error(views, n)),
                f"{region_error(views, n) / first:.2f}",
                percent(
                    max(
                        x
                        for r in ("ball", "hands")
                        for x in over_clips(views, n, r, "relative", 1)
                    )
                ),
            ]
            for n in names
        ],
    )

    def errors(value: str, point: int, scale: float, digits: int) -> str:
        known = names if value != "relative" else ["BF16", *names]
        return table(
            ["方式", *(NAMES[r] for r in REGIONS)],
            [
                [
                    n,
                    *(
                        f"{scale * np.mean(over_clips(views, n, r, value, point)):.{digits}f}"
                        for r in REGIONS
                    ),
                ]
                for n in known
            ],
        )

    counts = table(
        ["", *(NAMES[r] for r in REGIONS)],
        [
            [
                "クリップ",
                *(len(over_clips(views, "Q1", r, "mse", 0)) for r in REGIONS),
            ],
            [
                "トークン",
                *(
                    sum(
                        v["schemes"]["Q1"]["regions"].get(r, {}).get("tokens", 0)
                        for v in views
                    )
                    for r in REGIONS
                ),
            ],
        ],
    )
    parts = [
        ("大きさと、領域の誤差", sizes),
        ("相対 L2 の中央値、%", errors("relative", 0, 100, 3)),
        ("相対 L2 の p95、%", errors("relative", 1, 100, 3)),
        ("相対 L2 の最大、%", errors("relative", 2, 100, 2)),
        ("MSE の中央値、1e-6", errors("mse", 0, 1e6, 1)),
        ("MSE の p95、1e-6", errors("mse", 1, 1e6, 1)),
        ("1 − cos の中央値、1e-6", _angles(views, names, 0)),
        ("1 − cos の p95、1e-6", _angles(views, names, 1)),
        ("数", counts),
    ]
    return "\n\n".join(f"### {title}\n\n{text}" for title, text in parts)


def _angles(views: list[Row], names: list[str], point: int) -> str:
    return table(
        ["方式", *(NAMES[r] for r in REGIONS)],
        [
            [
                n,
                *(
                    f"{1e6 * (1 - np.mean(over_clips(views, n, r, 'cosine', point))):.1f}"
                    for r in REGIONS
                ),
            ]
            for n in names
        ],
    )


def channels(views: list[Row]) -> str:
    """The channels with the largest numbers, and where the rotation helps."""
    rms, mean, top = (
        np.array([v["channels"][k] for v in views]) for k in ("rms", "mean", "largest")
    )
    first = np.array([v["channels"]["largest_of_token"] for v in views])
    order = np.argsort(-rms.mean(0))[:8]
    far = table(
        ["チャネル", "二乗平均", "平均", "最大", "トークンで最大になる割合"],
        [
            [
                c,
                f"{rms[:, c].mean():.2f}",
                f"{mean[:, c].mean():.2f}",
                f"{top[:, c].max():.2f}",
                f"{first[:, c].mean():.4f}",
            ]
            for c in order
        ],
    )
    two = np.array([v["schemes"]["Q4-2"]["chosen"][1] for v in views]).mean(0)
    three = np.array([v["schemes"]["Q4"]["chosen"] for v in views]).mean((0, 2))
    rest = np.delete(rms.mean(0), order[0])
    share_of_first = rms.mean(0)[order[0]] ** 2 / (rms.mean(0) ** 2).sum()
    lines = [
        far,
        f"ほかのチャネルの二乗平均の中央値 {np.median(rest):.2f}。"
        f"チャネル {order[0]} だけで、トークンの二乗和の {100 * share_of_first:.1f}%。",
        f"回転（Q2）で誤差が減る組 {100 * two.mean():.1f}%（組の場所ごとに {100 * two.min():.0f}〜{100 * two.max():.0f}%）。",
        "場所ごと %: " + " ".join(f"{100 * x:.0f}" for x in two),
        f"Q4 が選んだ割合 Q1・Q2・Q3: {', '.join(f'{100 * x:.1f}%' for x in three)}。",
        "チャネルの最大 ÷ 二乗平均 の中央値 "
        f"{np.median(top / rms):.2f}、最大 {(top / rms).max():.2f}。",
    ]
    return "\n\n".join(lines)


def pairs(plain: list[Row], stored: list[Row], names: Sequence[str]) -> str:
    by_name = {v["view"]: v for v in plain}
    rows = []
    for v in stored:
        twin = by_name.get(v["view"].partition("/")[0])
        for which, x in (("保存した実物", v), ("手元の、反転なし", twin)):
            if x is not None:
                rows.append(
                    [
                        f"{x['view']}、{which}",
                        *(percent(region_error([x], n)) for n in names),
                    ]
                )
    return table(["領域の誤差 %", *names], rows)


def lossless(views: list[Row]) -> str:
    names = sorted(views[0]["schemes"], key=lambda n: share(views, n))
    return table(
        [
            "並べ方",
            "BF16 の何倍",
            "ファイルごとの幅",
            "全部で GB",
            "符号化 GB/s",
            "復号 GB/s（1 スレッド、並べ直しも）",
        ],
        [
            [
                n,
                f"{share(views, n):.4f}",
                f"{min(v['schemes'][n]['share'] for v in views):.3f}〜{max(v['schemes'][n]['share'] for v in views):.3f}",
                f"{share(views, n) * TOTAL_GB:.1f}",
                *(
                    f"{sum(v['bf16_bytes'] for v in views) / sum(v['schemes'][n][k] for v in views) / 1e9:.2f}"
                    for k in ("encode_seconds", "decode_seconds")
                ),
            ]
            for n in names
        ],
    )


def beyond(views: list[Row]) -> str:
    """Of Qc, whose steps are from other clips."""
    found = [
        (v["schemes"]["Qc"]["beyond"], v["bf16_bytes"] // 2, v["view"]) for v in views
    ]
    most = max(found, key=lambda x: x[0] / x[1])
    return (
        f"Qc ではみ出した要素: {sum(x[0] for x in found)} 個／{sum(x[1] for x in found):,} 個。"
        f"一番多い視点は {most[2]} の {100 * most[0] / most[1]:.6f}%。"
    )


def speeds(gpu: Row, cpu: Row) -> str:
    """Medians. The seconds are for ``UPDATE_GB`` in BF16."""

    def rate(row: Row) -> str:
        return f"{row['gb_per_second']:.2f}"

    decoded = table(
        [
            "方式",
            "GPU 符号化 GB/s",
            "GPU 復号 GB/s",
            "366 MB の復号、秒",
            "3 回、ミリ秒",
            "GPU への転送 GB/s",
            "CPU の復号と違う値",
        ],
        [
            [
                name,
                rate(r["encode"]),
                rate(r["decode"]),
                f"{UPDATE_GB / r['decode']['gb_per_second']:.4f}",
                "／".join(f"{1000 * s:.1f}" for s in r["decode"]["seconds"]),
                rate(r["copy"]),
                f"{100 * r['beside_cpu']['share_of_numbers']:.3f}%",
            ]
            for name, r in gpu["lossy"].items()
        ],
    )
    threads = [
        k for k in next(iter(cpu["lossless"].values())) if k.startswith("unpack")
    ]
    unpacked = table(
        [
            "並べ方",
            "CPU 符号化 GB/s",
            *(f"復号、{k.split('_')[1]} スレッド" for k in threads),
            "CPU での並べ直し",
        ],
        [
            [name, *(rate(r[k]) for k in ("encode", *threads, "join"))]
            for name, r in cpu["lossless"].items()
        ],
    )
    both = table(
        ["方式", "CPU 符号化 GB/s", "CPU 復号 GB/s"],
        [[n, rate(r["encode"]), rate(r["decode"])] for n, r in cpu["lossy"].items()],
    )
    join = ", ".join(f"{n} {rate(r['join'])}" for n, r in gpu["lossless"].items())
    return "\n\n".join(
        (
            f"{gpu['device']}、{gpu['grid']}（BF16 で {gpu['bf16_bytes'] / 1e6:.0f} MB）。"
            f"BF16 のままの転送は {rate(gpu['copy_of_bf16'])} GB/s、"
            f"可逆の並べ直しは {join} GB/s。",
            decoded,
            f"CPU（torch {cpu['torch_threads']} スレッド、load average "
            f"{cpu['load_average'][0][0]:.1f}〜{cpu['load_average'][1][0]:.1f}）。",
            unpacked,
            both,
        )
    )


def write_sizes(measured: list[Row], views: Path, output: Path) -> None:
    """One file for each scheme. ``views`` has the name and the frames of 640 views, and a
    mirrored one is as large. A grid is of two frames, and the last one may lack one."""
    with views.open(newline="") as file:
        grids = [(r["name"], (int(r["frames"]) + 1) // 2) for r in csv.DictReader(file)]
    total = sum((v["frames"] + 1) // 2 for v in measured)
    output.mkdir(parents=True, exist_ok=True)
    for scheme in measured[0]["schemes"]:
        of_one = sum(v["schemes"][scheme]["bytes"] for v in measured) / total
        with (output / f"{scheme}.csv").open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("name", "mirrored", "bytes"))
            writer.writerows(
                (name, mirrored, round(n * of_one))
                for mirrored in (0, 1)
                for name, n in grids
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--views", type=Path)
    parser.add_argument("--sizes", type=Path)
    args = parser.parse_args()
    root: Path = args.results
    views, stored = (read(root / "lossy", x) for x in (LOCAL, STORED))
    print("## 非可逆\n\n" + lossy(views))
    print("\n### チャネル\n\n" + channels(views))
    print("\n" + beyond(views + stored))
    print("\n### 反転と長い視点\n\n" + pairs(views, stored, ("Q1", "Q1-P", "Q2", "Qf")))
    exact = read(root / "lossless", (*LOCAL, *STORED))
    print("\n## 可逆\n\n" + lossless(exact))
    on = (json.loads((root / f"speed-{d}.json").read_text()) for d in ("cuda", "cpu"))
    print("\n## 速さ\n\n" + speeds(*on))
    if args.sizes:
        write_sizes(views + stored, args.views, args.sizes)
        write_sizes(exact, args.views, args.sizes)


if __name__ == "__main__":
    main()
