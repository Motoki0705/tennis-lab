"""採点結果の JSON から、記録と Issue に載せる表（Markdown）を作る。手での転記を避ける。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

BALL = {"tracknetv2": "TrackNet V2", "wasb": "WASB", "totnet": "TOTNet"}
PEOPLE = {"yolov8x-640": "YOLOv8x（入力640、既定）", "yolov8x-1280": "YOLOv8x（入力1280）", "dino-saved": "DINO（Swin-L）", "rfdetr-l": "RF-DETR-L"}


def pct(value: float) -> str:
    return f"{100 * value:.1f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def cell(entry: dict[str, float]) -> str:
    return pct(entry["recall"]) if entry.get("visible", entry.get("total")) else "—"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    ball: dict[str, Any] = json.loads((args.results / "score_ball.json").read_text())
    people, loose, labels = (json.loads((args.results / f"{name}.json").read_text()) for name in ("people_3d", "people_3d_iou30", "people_labels"))
    if (people["truth"], people["iou"], loose["truth"], loose["iou"], labels["truth"], labels["iou"]) != ("reconstruction", 0.5, "reconstruction", 0.3, "labels", 0.5):
        raise ValueError("The player scores were made with other conditions")
    cameras: dict[str, Any] = json.loads((args.results / "cameras.json").read_text())

    def ball_rows(output: str) -> list[list[str]]:
        rows = []
        for model, name in BALL.items():
            entry = ball["models"][model].get(output)
            if entry:
                total = entry["all"]
                rows.append([name, *(cell(entry[side]) for side in ("all", "near", "far")), pct(total["precision"]), pct(total["f1"]),
                             str(total["silent"]), str(total["wrong_place"]), str(total["false_out"])])  # fmt: skip
        return rows

    header = ["モデル", "検出率（全体）", "手前側", "奥側", "適合率", "F1", "出力なし", "違う場所", "画面外で出力"]
    for title, output in (("ボール検出（主条件: 1080pで6画素以内、1コマずつずらす窓）", "every1_6px"), ("許容距離を15画素に広げた場合", "every1_15px"),
                          ("公式の3コマおきの窓（TOTNetは該当なし）", "every3_6px")):  # fmt: skip
        print(f"\n### {title}\n\n{table(header, ball_rows(output))}")
    rows = [[BALL[model], *(cell(block["every1_6px"][part][side]) for part in ("without_resting_ball",) for side in ("all", "near", "far")),
             cell(block["every1_6px"]["original_labels_only"])] for model, block in ball["models"].items()]  # fmt: skip
    print("\n### 感度\n\n" + table(["モデル", "止まった球を除く 全体", "手前側", "奥側", "元の正解だけ 全体"], rows))
    rows = []
    for index, bin_ in enumerate(ball["models"]["wasb"]["every1_6px"]["by_diameter"]):
        end = f"{bin_['to']:g}" if bin_["to"] != float("inf") else ""
        counts = [str(bin_[side]["visible"]) for side in ("near", "far")]
        values = [cell(ball["models"][model]["every1_6px"]["by_diameter"][index][side]) for model in BALL for side in ("near", "far")]
        rows.append([f"{bin_['from']:g}–{end}", *counts, *values])
    print("\n### 球の直径（1080pの画素）別の検出率\n\n" + table(["直径", "手前の球数", "奥の球数", *(f"{name} {side}" for name in BALL.values() for side in ("手前", "奥"))], rows))
    rows = [[BALL[model], camera, cell(entry["near"]), cell(entry["far"])] for model, block in ball["models"].items() for camera, entry in block["every1_6px"]["by_camera"].items()]
    print("\n### カメラ別の検出率\n\n" + table(["モデル", "カメラ", "手前側", "奥側"], rows))
    rows = [[BALL[model], {"near": "手前", "far": "奥"}[side], str(run["runs"]), f"{run['median_frames']:g}", f"{run['p90_frames']:.0f}", f"{run['max_frames']}（{run['max_seconds']:.1f}秒）",
             pct(run["share_of_misses_in_runs_over_0.25s"])] for model, block in ball["models"].items() for side, run in block["every1_6px"]["miss_runs"].items()]  # fmt: skip
    print("\n### 連続した見逃しの長さ（コマ）\n\n" + table(["モデル", "側", "区間数", "中央値", "90%点", "最長", "0.25秒を超える区間に含まれる見逃しの割合（%）"], rows))
    rows = [[row["setting"], BALL[row["model"]], *(cell(row[side]) for side in ("all", "near", "far")), pct(row["all"]["precision"])] for row in ball["settings"]]
    print("\n### 解像度・コマ間隔（10コマおき942球で採点。WASBは主表と違い、前のコマからの絞り込みなし）\n\n" + table(["条件", "モデル", "全体", "手前側", "奥側", "適合率"], rows))
    short = [row for row in ball["tracknet_test"] if row["clips"] != row["clips_expected"]]
    if short:
        raise ValueError(f"TrackNet test is incomplete: {[(row['games'], row['model'], row['clips']) for row in short]}")
    rows = [[row["games"], BALL[row["model"]], {"every1": "1", "every3": "3"}[row["output"]], pct(row["at_4px"]["recall"]), pct(row["at_4px"]["precision"]),
             pct(row["official_f1_4px"])] for row in ball["tracknet_test"] if not (row["model"] == "totnet" and row["games"].startswith("game8"))]  # fmt: skip
    print("\n### TrackNetのテスト映像（720pで4画素以内）\n\n" + table(["映像", "モデル", "窓の間隔", "検出率", "適合率", "公式の数え方のF1"], rows))

    rows = [[name, *(cell(people["models"][model]["by_threshold"]["0.30"][part]) for part in ("all", "near", "far", "overlap"))] for model, name in PEOPLE.items()]
    print("\n### 選手検出（主条件: 正解は3Dの身体を投影した枠、しきい値0.30、IoU 0.5以上）\n\n" + table(["モデル", "検出率（全体）", "手前側", "奥側", "選手が重なる場面"], rows))
    rows = [[name, threshold, *(cell(entry[part]) for part in ("all", "near", "far", "overlap")), f"{entry['boxes_per_frame']:.1f}"]
            for model, name in PEOPLE.items() for threshold, entry in people["models"][model]["by_threshold"].items() if threshold in ("0.10", "0.25", "0.30", "0.50")]  # fmt: skip
    print("\n### 選手検出のしきい値を変えた場合\n\n" + table(["モデル", "しきい値", "全体", "手前側", "奥側", "重なり", "人物枠/コマ"], rows))
    header = ["モデル", "検出率（全体）", "手前側", "奥側", "選手が重なる場面"]
    parts = ("all", "near", "far", "overlap")
    ceiling = [["（参考）既存の注釈の枠", *(cell(people["labels_as_detections"][part]) for part in parts)]]
    print("\n### 選手検出の正解の誤差（3Dの枠に対する、既存の注釈の枠の一致率。IoU 0.5以上）\n\n" + table(header, ceiling))
    for title, scores in (("3Dの枠、IoU 0.3以上", loose), ("既存の注釈の枠を正解にした場合、IoU 0.5以上", labels)):
        rows = [[name, *(cell(scores["models"][model]["by_threshold"]["0.30"][part]) for part in parts)] for model, name in PEOPLE.items()]
        print(f"\n### 選手検出の感度: {title}\n\n" + table(header, rows))
    rows = [[name, *(cell(people["models"][model]["by_threshold"]["0.30"][part]) for part in ("measured_only", "interpolated_only", "including_limbs_only")),
             *(cell(labels["models"][model]["by_threshold"]["0.30"][part]) for part in ("original_labels_only", "supplement_only"))] for model, name in PEOPLE.items()]  # fmt: skip
    print("\n### 選手検出の正解の内訳\n\n" + table(["モデル", "3D: 姿勢を測定したコマ", "3D: 姿勢を補間したコマ", "3D: 画面から半分以上出たコマも含む", "注釈: DINO由来の枠", "注釈: 目視で補った枠"], rows))
    keys = [f"{h['from']}–{h['to'] if h['to'] < 2000 else ''}" for h in people["models"]["rfdetr-l"]["by_height"]]
    rows = [[name, *(cell(h["far"]) for h in people["models"][model]["by_height"][:4])] for model, name in PEOPLE.items()]
    print("\n### 奥側の選手の枠の高さ（1080pの画素）別の検出率\n\n" + table(["モデル", *keys[:4]], rows))

    rows = []
    for name, row in cameras["cameras"].items():
        rows.append([name, f"{row['height_m']:.1f}", f"{row['behind_baseline_m']:.1f}", f"{row['side_m']:+.1f}", f"{row['horizontal_view_deg']:.0f}",
                     *(f"{row[f'ball_px_at_512_{place}']:.2f}" for place in ("near_baseline", "net", "far_baseline"))])  # fmt: skip
    print("\n### カメラ条件（球は高さ1 m、球径はモデル入力の幅512での画素）\n\n" + table(["映像", "高さ m", "ベースラインの後方 m", "横 m", "水平画角 °", "手前ベースライン", "ネット", "奥ベースライン"], rows))


if __name__ == "__main__":
    main()
