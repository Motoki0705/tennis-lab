"""球検出の採点。

検出率 = 中心が許容距離以内の予測 / 目視できる球の全数（違う場所への予測も未検出に数える）。
適合率 = 中心が許容距離以内の予測 / 採点するコマの予測の全数。
ほかの視点と前後の軌跡から球が画面の外にあると求めたコマの予測は誤検出。
採点するのは、このラリーの球。隣のコートの球を検出した場合も、違う場所への予測になる。
隠れている・判断できない・プレー外のコマは、検出率にも適合率にも使わない。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from labels import BallVideo, ball_labels

MODELS = {"tracknetv2": "TrackNet V2", "wasb": "WASB", "totnet": "TOTNet"}
SUFFIX = {"tracknetv2": "", "wasb": "", "totnet": "_fp16"}
MAIN, WIDE = 6.0, 15.0  # 1080p の画素。720p で 4 px と 10 px
BINS = (0, 2, 3, 4, 6, 9, np.inf)  # 1080p での光学上の球径
FPS = 59.94


def load(root: Path, source: str, model: str, setting: str, key: str, output: str = "every1") -> np.ndarray | None:
    data = np.load(root / source / model / f"{setting}{SUFFIX[model]}" / f"{key}.npz")
    rows = np.full((int(data["num_frames"]), 3), np.nan)
    if output not in data and model == "totnet" and output == "every3":
        return None  # TOTNet は対象コマごとに 1 回だけ推論するため、3 コマおきの窓がない
    values = data[output]
    if "frames" in data and len(values) != len(rows):
        rows[data["frames"]] = values
        return rows
    return values


def tally(prediction: np.ndarray, truth: BallVideo, use: np.ndarray, tolerance: float) -> dict[str, np.ndarray]:
    given = np.isfinite(prediction[:, 0])
    visible = (truth.state == "visible") & use
    close = np.hypot(*(prediction[:, :2] - truth.xy).T) <= tolerance
    hit = visible & given & close
    return {"visible": visible, "hit": hit, "wrong_place": visible & given & ~close, "silent": visible & ~given,
            "false_out": (truth.state == "out_of_frame") & use & given}  # fmt: skip


def summary(parts: list[dict[str, np.ndarray]], masks: list[np.ndarray] | None = None) -> dict[str, float]:
    masks = masks or [np.ones(len(part["hit"]), bool) for part in parts]
    count = {name: sum(int((part[name] & mask).sum()) for part, mask in zip(parts, masks, strict=True)) for name in parts[0]}
    given = count["hit"] + count["wrong_place"] + count["false_out"]
    recall = count["hit"] / count["visible"] if count["visible"] else float("nan")
    precision = count["hit"] / given if given else float("nan")
    return {**count, "predictions": given, "recall": recall, "precision": precision,
            "f1": 2 * precision * recall / (precision + recall) if count["hit"] else 0.0}  # fmt: skip


def runs(missed: np.ndarray, visible: np.ndarray) -> list[int]:
    """見えている球を続けて見逃したコマ数。見えない・採点しないコマで区切る。"""
    lengths, current = [], 0
    for miss, seen in zip(missed, visible, strict=True):
        if miss and seen:
            current += 1
        elif current:
            lengths.append(current)
            current = 0
    return [*lengths, current] if current else lengths


def run_summary(lengths: list[int]) -> dict[str, float]:
    if not lengths:
        return {"runs": 0}
    values = np.array(lengths)
    return {"runs": len(values), "median_frames": float(np.median(values)), "p90_frames": float(np.percentile(values, 90)),
            "max_frames": int(values.max()), "max_seconds": float(values.max() / FPS),
            "share_of_misses_in_runs_over_0.25s": float(values[values > 0.25 * FPS].sum() / values.sum())}  # fmt: skip


def resting(xy: np.ndarray, reach: int = 15, extent: float = 4.0) -> np.ndarray:
    """前後 15 コマ（0.25 秒）の間、動きが 4 px 以内に収まる球（ポイント後に止まった球など）。

    結果を見た後に加えた感度確認用の区分で、主表には使わない。
    """
    still = np.zeros(len(xy), bool)
    for index in range(len(xy)):
        near = xy[max(index - reach, 0) : index + reach + 1]
        near = near[np.isfinite(near[:, 0])]
        still[index] = np.isfinite(xy[index, 0]) and len(near) >= reach and bool((np.ptp(near, axis=0) <= extent).all())
    return still


def downscale_shift(model: str, height: int) -> float:
    """縦 height に縮めてから入力した条件だけに出る座標のずれ（1080p の画素）を戻す量。

    縮小は画素の中心を、WASB・TrackNet V2 の公式の前処理は画素の角をそろえるため、縮めるほど予測が左上へずれる。
    縦 720（主条件）を基準にし、主条件の値は変えない。TOTNet の前処理は中心をそろえるので、ずれは条件によらない。
    """
    return 0.0 if model == "totnet" else 0.5 * (1080 / height - 1080 / 720)


def settings_table(root: Path, truth: dict[str, BallVideo]) -> list[dict[str, Any]]:
    """条件を変えた結果。どの条件も同じ 10 コマおきの正解で比べる。"""
    names = {
        "元のまま（基準）": "in288_src720_stride1_every10",
        "入力前に縦 144 へ縮小": "in288_src144_stride1_every10",
        "入力前に縦 216 へ縮小": "in288_src216_stride1_every10",
        "入力前に縦 360 へ縮小": "in288_src360_stride1_every10",
        "縦 1080 から直接": "in288_src1080_stride1_every10",
        "モデル入力 縦 432": "in432_src720_stride1_every10",
        "モデル入力 縦 576": "in576_src720_stride1_every10",
        "モデル入力 縦 720": "in720_src720_stride1_every10",
        "1 コマおき（約 30 fps）": "in288_src720_stride2_every10",
    }
    rows = []
    for label, setting in names.items():
        for model in MODELS:
            found = {key: load(root, "meiji", model, setting, key) for key in truth}
            shift = downscale_shift(model, int(setting.split("_src")[1].split("_")[0]))
            parts, sides = [], []
            for key, video in truth.items():
                use = np.zeros(len(video.state), bool)
                use[::10] = True
                parts.append(tally(found[key] + [shift, shift, 0], video, use, MAIN))
                sides.append(video.side)
            rows.append({"setting": label, "model": model, "all": summary(parts),
                         "near": summary(parts, [side == "near" for side in sides]),
                         "far": summary(parts, [side == "far" for side in sides])})  # fmt: skip
    return rows


def official_f1(entry: dict[str, float]) -> float:
    """WASB の公開評価と同じ数え方の F1。違う場所への予測は誤検出に数え、見逃しには数えない。"""
    errors = entry["wrong_place"] + entry["false_out"] + entry["silent"]
    return 2 * entry["hit"] / (2 * entry["hit"] + errors)


def tracknet_table(root: Path, data: Path) -> list[dict[str, Any]]:
    """学習映像と同じデータセットのテスト。座標は 1280x720。

    WASB・TrackNet V2 の重みは game1–7、TOTNet の重みは game1–8 で学習している（公式設定）。
    3 モデルを比べるのは、どの重みの学習にも入っていない game9–10。game8–10 は公表値との照合に使う。
    """
    rows = []
    for games in (("game9", "game10"), ("game8", "game9", "game10")):
        paths = sorted(path for game in games for path in (data / "annotations" / game).glob("*.csv"))
        for model in MODELS:
            for output in ("every1", "every3"):
                parts: dict[float, list[dict[str, np.ndarray]]] = {4.0: [], 10.0: []}
                for path in paths:
                    key = f"tracknet+{path.parent.name}+{path.stem}"
                    found = load(root, "tracknet", model, "in288_src720_stride1_every1", key, output)
                    if found is None:
                        continue
                    truth = tracknet_truth(path, len(found))
                    for tolerance, group in parts.items():
                        group.append(tally(found, truth, np.ones(len(found), bool), tolerance))
                if parts[4.0]:
                    main = summary(parts[4.0])
                    rows.append({"games": "+".join(games), "model": model, "output": output, "clips": len(parts[4.0]), "clips_expected": len(paths),
                                 "at_4px": main, "at_10px": summary(parts[10.0]), "official_f1_4px": official_f1(main)})  # fmt: skip
    return rows


def tracknet_truth(path: Path, count: int) -> BallVideo:
    state, xy = np.full(count, "excluded", dtype=object), np.full((count, 2), np.nan)
    with path.open() as file:
        for index, row in enumerate(csv.DictReader(file)):
            seen = int(row["visibility"])
            if seen in (1, 2):
                state[index], xy[index] = "visible", (float(row["raw_x"]), float(row["raw_y"]))
            elif seen == 0:
                state[index] = "out_of_frame"
    empty = np.full(count, np.nan)
    return BallVideo(state, xy, np.full(count, "unknown"), empty, np.ones(count, bool))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    truth = ball_labels(args.mirror)
    result: dict[str, Any] = {"tolerance_px_1080p": MAIN, "models": {}}
    base = "in288_src720_stride1_every1"
    for model in MODELS:
        block: dict[str, Any] = {}
        for output in ("every1", "every3"):
            found = {key: load(args.predictions, "meiji", model, base, key, output) for key in truth}
            if any(value is None for value in found.values()):
                continue
            for tolerance in (MAIN, WIDE):
                parts = [tally(found[key], video, np.ones(len(video.state), bool), tolerance) for key, video in truth.items()]
                videos = list(truth.values())
                entry: dict[str, Any] = {"all": summary(parts)}
                for side in ("near", "far"):
                    entry[side] = summary(parts, [video.side == side for video in videos])
                if tolerance == MAIN:
                    entry["original_labels_only"] = summary(parts, [video.original | (video.state != "visible") for video in videos])
                    moving = [~resting(video.xy) for video in videos]
                    entry["without_resting_ball"] = {
                        side: summary(parts, [mask & ((side == "all") | (video.side == side)) for mask, video in zip(moving, videos, strict=True)])
                        for side in ("all", "near", "far")}  # fmt: skip
                    entry["by_video"] = {key: {name: summary([part], None if name == "all" else [video.side == name])["recall"]
                                               for name in ("all", "near", "far")}
                                         for (key, video), part in zip(truth.items(), parts, strict=True)}  # fmt: skip
                    entry["by_camera"] = {
                        camera: {side: summary([part for key, part in zip(truth, parts, strict=True) if key.endswith(camera)],
                                               [video.side == side for key, video in truth.items() if key.endswith(camera)])
                                 for side in ("near", "far")} for camera in ("cam0", "cam1", "cam2")}  # fmt: skip
                    entry["by_diameter"] = [
                        {"from": low, "to": high, **{side: summary(parts, [
                            (video.side == side) & (video.diameter_px >= low) & (video.diameter_px < high) for video in videos])
                            for side in ("near", "far")}} for low, high in zip(BINS[:-1], BINS[1:], strict=True)]  # fmt: skip
                    entry["miss_runs"] = {
                        side: run_summary([length for part, video in zip(parts, videos, strict=True)
                                           for length in runs(part["visible"] & ~part["hit"], part["visible"] & (video.side == side))])
                        for side in ("near", "far")}  # fmt: skip
                block[f"{output}_{tolerance:g}px"] = entry
        result["models"][model] = block
    result["settings"] = settings_table(args.predictions, truth)
    result["tracknet_test"] = tracknet_table(args.predictions, args.mirror / "data/ball_detection/tracknet")
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1))

    def show(entry: dict[str, float]) -> str:
        return f"{entry['recall']:.3f} ({entry['hit']}/{entry['visible']})"

    for model, block in result["models"].items():
        for name, entry in block.items():
            total = entry["all"]
            print(f"{MODELS[model]:12s} {name:12s} 全体 {show(total)} 手前 {show(entry['near'])} 奥 {show(entry['far'])}"
                  f" 適合率 {total['precision']:.3f} F1 {total['f1']:.3f} 違う場所 {total['wrong_place']} 出力なし {total['silent']}")  # fmt: skip
    for row in result["settings"]:
        print(row["setting"], row["model"], "全体", show(row["all"]), "手前", show(row["near"]), "奥", show(row["far"]), f"適合率 {row['all']['precision']:.3f}")
    for row in result["tracknet_test"]:
        print("TrackNet test", row["games"], row["model"], row["output"], f"{row['clips']}/{row['clips_expected']} 公式F1 {100 * row['official_f1_4px']:.1f}", "4px", show(row["at_4px"]), f"P {row['at_4px']['precision']:.3f}", "10px", show(row["at_10px"]))


if __name__ == "__main__":
    main()
