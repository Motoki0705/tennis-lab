"""本文で比べる条件どうしの差と、その 95% 区間。同じクリップの組を両方の条件に使う（対応のあるブートストラップ）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from summaries import Rate, draws, f1, ratio

IDF1 = f1("idtp", "players", "given")
PAIRS: dict[str, tuple[str, str, str, Rate]] = {
    "姿勢を加える（IDF1、StrongSORT++）": ("tracking", "strongsort_pp", "strongsort_pp_pose", IDF1),
    "姿勢を加える（連結後IDF1、StrongSORT++）": ("tracking", "strongsort_pp linked", "strongsort_pp_pose linked", IDF1),
    "BoT-SORT＋Pose → StrongSORT++＋Pose（IDF1）": ("tracking", "botsort_pose", "strongsort_pp_pose", IDF1),
    "Deep OC-SORT＋Pose → StrongSORT++＋Pose（IDF1）": ("tracking", "deep_ocsort_pose", "strongsort_pp_pose", IDF1),
    "Deep OC-SORT＋Pose → StrongSORT++＋Pose（連結後IDF1）": ("tracking", "deep_ocsort_pose linked", "strongsort_pp_pose linked", IDF1),
    "画像上の選別 → コート内の滞在時間（再現率）": ("tracking", "select image_2d", "select court_raw_dwell", ratio("kept", "players")),
    "コート内の滞在時間 → 連結を加える（再現率）": ("tracking", "select court_raw_dwell", "select court_standard", ratio("kept", "players")),
    "連結から、跳びで切る処理を除く（再現率）": ("tracking", "select court_standard", "select no_jump_cut", ratio("kept", "players")),
    "コート内の滞在時間 → 跳びで切らない連結（再現率）": ("tracking", "select court_raw_dwell", "select no_jump_cut", ratio("kept", "players")),
    "連結から、つなぐ処理を除く（再現率）": ("tracking", "select court_standard", "select no_links", ratio("kept", "players")),
    "YOLOv8x 640 → 1280（奥側の検出率）": ("people", "yolov8x-640", "yolov8x-1280", ratio("far_hit", "far_total")),
    "YOLOv8x 1280 → DINO（奥側の検出率）": ("people", "yolov8x-1280", "dino-swinl", ratio("far_hit", "far_total")),
    "YOLOv8x 1280 → DINO（重なる場面の検出率）": ("people", "yolov8x-1280", "dino-swinl", ratio("overlap_hit", "overlap_total")),
    "RF-DETR-L → DINO（奥側の検出率）": ("people", "rfdetr-l", "dino-swinl", ratio("far_hit", "far_total")),
    "WASB → TOTNet（奥側の検出率）": ("ball", "wasb every1 6px", "totnet every1 6px", ratio("far_hit", "far_visible")),
    "WASB → TOTNet（F1）": ("ball", "wasb every1 6px", "totnet every1 6px", f1("all_hit", "all_visible", "given")),
}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("validation_set.json"))
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    clips = json.loads(args.manifest.read_text())["clips"]
    weights = draws([row["setup"] for row in clips])
    sources = {name: json.loads((args.results / f"{name}.json").read_text())["clips"] for name in ("ball", "people", "tracking")}
    for clip, variants in json.loads((args.results / "selection_losses.json").read_text())["clips"].items():
        sources["tracking"][clip] |= variants
    lines = ["| 比べた条件 | 差（ポイント） | 95%区間 |", "|---|---:|---:|"]
    for label, (source, before, after, rate) in PAIRS.items():
        values = []
        for condition in (before, after):
            counts = [sources[source][row["clip"]][condition] for row in clips]
            names = sorted(counts[0])
            table = np.array([[count[name] for name in names] for count in counts], float)
            values.append([rate(dict(zip(names, sample.T, strict=True))) for sample in (table.sum(0)[None], weights @ table)])
        whole, spread = (100 * (b - a) for a, b in zip(*values, strict=True))
        low, high = np.percentile(spread, [2.5, 97.5])
        lines.append(f"| {label} | {whole[0]:+.2f} | {low:+.2f} – {high:+.2f} |")
    (args.results / "differences.md").write_text("対応のあるブートストラップ（設置の中でクリップを選び直す、2,000回）。\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
