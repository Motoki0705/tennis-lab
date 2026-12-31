"""採点結果（score_ball.json）から図を作る。論文用に白地・PNG と PDF。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from score_ball import MODELS

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
NEAR, FAR = "#257de0", "#f47230"  # 手前・奥。どの図でも同じ色
SCALE = 512 / 1920  # 1080p の画素 → モデル入力の画素


def style() -> None:
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 9, "axes.edgecolor": SOFT, "axes.labelcolor": INK,
                         "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
                         "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.dpi": 200})  # fmt: skip


def save(figure: plt.Figure, folder: Path, name: str) -> None:
    for suffix in ("png", "pdf"):
        figure.savefig(folder / f"{name}.{suffix}", bbox_inches="tight", facecolor="white")
    plt.close(figure)


def by_diameter(result: dict, folder: Path) -> None:
    figure, axes = plt.subplots(1, len(result["models"]), figsize=(7.2, 2.5), sharey=True)
    for axis, (model, block) in zip(axes, result["models"].items(), strict=True):
        bins = block["every1_6px"]["by_diameter"]
        labels = [f"{b['from'] * SCALE:.1f}–{b['to'] * SCALE:.1f}" if b["to"] != float("inf") else f"{b['from'] * SCALE:.1f}以上" for b in bins]
        for side, color, name, marker in (("near", NEAR, "手前", "o"), ("far", FAR, "奥", "s")):
            points = [(index, 100 * b[side]["recall"]) for index, b in enumerate(bins) if b[side]["visible"] >= 50]
            axis.plot(*zip(*points, strict=True), color=color, marker=marker, markersize=5, linewidth=2, label=name)
        axis.set_title(MODELS[model], fontsize=10)
        axis.set_xticks(range(len(bins)), labels, rotation=40, ha="right", fontsize=7.5)
        axis.set_ylim(0, 100)
    axes[0].set_ylabel("検出率（%）")
    axes[0].legend(frameon=False, loc="upper left")
    figure.supxlabel("モデル入力（幅512画素）での球の直径（画素、カメラ校正からの計算値）", fontsize=8.5, y=-0.12)
    save(figure, folder, "ball_by_diameter")


def by_resolution(result: dict, folder: Path) -> None:
    order = [("入力前に縦 144 へ縮小", "映像\n144"), ("入力前に縦 216 へ縮小", "映像\n216"), ("入力前に縦 360 へ縮小", "映像\n360"), ("元のまま（基準）", "基準"),
             ("モデル入力 縦 432", "入力\n432"), ("モデル入力 縦 576", "入力\n576"), ("モデル入力 縦 720", "入力\n720")]  # fmt: skip
    rows = {(row["setting"], row["model"]): row for row in result["settings"]}
    if any((setting, model) not in rows for setting, _ in order for model in MODELS):
        print("解像度の図: 結果がまだそろっていない")
        return
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    for axis, model in zip(axes, MODELS, strict=True):
        for side, color, name, marker in (("near", NEAR, "手前", "o"), ("far", FAR, "奥", "s")):
            values = [100 * rows[setting, model][side]["recall"] for setting, _ in order]
            axis.plot(range(4), values[:4], color=color, marker=marker, markersize=5, linewidth=2, label=name)
            axis.plot([3, 4, 5, 6], values[3:], color=color, marker=marker, markersize=5, linewidth=2, linestyle=(0, (4, 2)), markerfacecolor="white")
        axis.axvline(3, color=SOFT, linewidth=0.8, linestyle=":")
        axis.set_title(MODELS[model], fontsize=10)
        axis.set_xticks(range(7), [label for _, label in order], fontsize=7.5)
        axis.set_ylim(0, 100)
    axes[0].set_ylabel("検出率（%）")
    axes[0].legend(frameon=False, loc="upper left")
    figure.supxlabel("基準は映像が縦720、モデル入力が縦288。実線: 映像を先に縮小（入力は縦288のまま）　破線: モデル入力を拡大（映像は縦720のまま）", fontsize=8, y=-0.1)
    save(figure, folder, "ball_by_resolution")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    style()
    result = json.loads(args.scores.read_text())
    by_diameter(result, args.output)
    by_resolution(result, args.output)


if __name__ == "__main__":
    main()
