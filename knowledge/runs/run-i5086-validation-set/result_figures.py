"""採点結果から図を作る。論文用に白地・PNG と PDF。手前・奥の色と記号は、どの図でも同じ。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run-i5086-2d-limits"))
from figures import FAR, NEAR, SCALE, save, style  # noqa: E402
from result_tables import BALL, SETUPS  # noqa: E402

PEOPLE = {"yolov8x-640": "YOLOv8x（640）", "yolov8x-1280": "YOLOv8x（1280）", "dino-swinl": "DINO", "rfdetr-l": "RF-DETR-L"}
SIDES = (("near", NEAR, "手前", "o"), ("far", FAR, "奥", "s"))
LEAST = 50  # これより球が少ない区分は描かない
CONDITIONS = "S1 ダブルス・濃い影　S2 ダブルス・逆光　S3 シングルス・晴れ　S4 1人対2人・夕方"


def by_diameter(result: dict, folder: Path) -> None:
    figure, axes = plt.subplots(1, len(BALL), figsize=(7.2, 2.5), sharey=True)
    for axis, (model, name) in zip(axes, BALL.items(), strict=True):
        entry = result["models"][f"{model} every1 6px"]
        bins = sorted(float(key.split("_")[1]) for key in entry["counts"] if key.startswith("far_") and key.endswith("_visible") and key != "far_visible")
        labels = [f"{low * SCALE:.1f}–{high * SCALE:.1f}" for low, high in zip(bins, bins[1:], strict=False)] + [f"{bins[-1] * SCALE:.1f}以上"]
        for side, color, label, marker in SIDES:
            shown = [index for index, low in enumerate(bins) if entry["counts"][f"{side}_{low:g}_visible"] >= LEAST]
            rates = [entry["rates"][f"{side}_{bins[index]:g}"] for index in shown]
            axis.plot(shown, [100 * rate["value"] for rate in rates], color=color, marker=marker, markersize=5, linewidth=2, label=label, clip_on=False)
            axis.vlines(shown, [100 * rate["low"] for rate in rates], [100 * rate["high"] for rate in rates], color=color, linewidth=1)
        axis.set_title(name, fontsize=10)
        axis.set_xticks(range(len(bins)), labels, rotation=40, ha="right", fontsize=7.5)
        axis.set_ylim(0, 100)
    axes[0].set_ylabel("検出率（%）")
    axes[0].legend(frameon=False, loc="upper left")
    figure.supxlabel("モデル入力（幅512画素）での球の直径（画素、カメラ校正からの計算値）。縦線は95%区間", fontsize=8.5, y=-0.12)
    save(figure, folder, "ball_by_diameter")


def by_setup(result: dict, names: dict[str, str], suffix: str, folder: Path, output: str, lowest: int = 0) -> None:
    figure, axes = plt.subplots(1, len(names), figsize=(7.2, 2.3), sharey=True)
    for axis, (model, name) in zip(axes, names.items(), strict=True):
        rates = result["models"][model + suffix]["rates"]
        for side, color, label, marker in SIDES:
            values = [100 * rates[side]["by_setup"][setup] for setup in SETUPS]
            axis.plot(range(4), values, color=color, marker=marker, markersize=6, linewidth=0, label=label, clip_on=False)
        axis.set_title(name, fontsize=10)
        axis.set_xticks(range(4), SETUPS)
        axis.set_xlim(-0.5, 3.5)
        axis.set_ylim(lowest, 100)
        if min(rates[side]["by_setup"][setup] for side, *_ in SIDES for setup in SETUPS) * 100 < lowest:
            raise ValueError(f"{output}: a value lies below the axis")
    axes[0].set_ylabel("検出率（%）")
    figure.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper right", bbox_to_anchor=(0.9, 1.1), ncols=2, handletextpad=0.2, columnspacing=1)
    figure.supxlabel(CONDITIONS, fontsize=8.5, y=-0.08)
    save(figure, folder, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    style()
    ball, people = (json.loads((args.results / f"{name}.json").read_text()) for name in ("ball", "people"))
    by_diameter(ball, args.results)
    by_setup(ball, BALL, " every1 6px", args.results, "ball_by_setup")
    by_setup(people, PEOPLE, "", args.results, "people_by_setup", lowest=80)


if __name__ == "__main__":
    main()
