"""採点結果の JSON から、記録と Issue に載せる表（Markdown）を作る。手での転記を避ける。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

BALL = {"tracknetv2": "TrackNet V2", "wasb": "WASB", "totnet": "TOTNet"}
PEOPLE = {"yolov8x-640": "YOLOv8x（入力640、既定）", "yolov8x-1280": "YOLOv8x（入力1280）", "dino-swinl": "DINO（Swin-L）", "rfdetr-l": "RF-DETR-L"}
TRACKERS = {"botsort_pose": "BoT-SORT＋Pose", "deep_ocsort_pose": "Deep OC-SORT＋Pose", "strongsort_pp": "StrongSORT++", "strongsort_pp_pose": "StrongSORT++＋Pose"}
CHOICES = {"all_tracks": "選別なし", "image_2d": "画像上の位置・大きさ・観測率", "court_raw_dwell": "コート内の滞在時間", "court_standard": "コート内の滞在時間＋軌跡の連結"}
SETUPS = ("S1", "S2", "S3", "S4")


def table(title: str, header: list[str], rows: list[list[str]]) -> None:
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1), *("| " + " | ".join(row) + " |" for row in rows)]
    print(f"\n### {title}\n\n" + "\n".join(lines))


def value(rate: dict[str, Any], digits: int = 1) -> str:
    return f"{100 * rate['value']:.{digits}f}"


def spread(rate: dict[str, Any], digits: int = 1) -> str:
    return f"{100 * rate['value']:.{digits}f}（{100 * rate['low']:.{digits}f}–{100 * rate['high']:.{digits}f}）"


def setups(rate: dict[str, Any], digits: int = 1) -> list[str]:
    return [f"{100 * rate['by_setup'][setup]:.{digits}f}" for setup in SETUPS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    ball, people, tracking, failures, losses = (json.loads((args.results / f"{name}.json").read_text()) for name in ("ball", "people", "tracking", "failures", "selection_losses"))
    print("かっこ内は、設置の中でクリップを選び直したブートストラップの95%区間。単位は%（件数・回数を除く）。")

    main_ball = {model: ball["models"][f"{model} every1 6px"] for model in BALL}
    table("ボール検出（1080pで6画素以内、1コマずつずらす窓）", ["モデル", "検出率（全体）", "手前側", "奥側", "適合率", "F1"],
          [[BALL[model], *(spread(entry["rates"][name]) for name in ("all", "near", "far", "precision", "f1"))] for model, entry in main_ball.items()])  # fmt: skip
    for name, label in (("all", "全体"), ("near", "手前側"), ("far", "奥側"), ("precision", "適合率"), ("f1", "F1")):
        table(f"ボール検出・設置別（{label}）", ["モデル", *SETUPS], [[BALL[model], *setups(entry["rates"][name])] for model, entry in main_ball.items()])
    rows = []
    for condition, label in (("every1 15px", "許容距離15画素"), ("every3 6px", "公式の3コマおきの窓")):
        for model in BALL:
            entry = ball["models"].get(f"{model} {condition}")
            if entry:
                rows.append([label, BALL[model], *(value(entry["rates"][name]) for name in ("all", "near", "far", "precision", "f1"))])
    rows += [["元の注釈だけ（補完なし）", BALL[model], value(entry["rates"]["labelled"]), "", "", "", ""] for model, entry in main_ball.items()]
    table("ボール検出・条件を変えた場合", ["条件", "モデル", "全体", "手前側", "奥側", "適合率", "F1"], rows)
    bins = sorted({float(name.split("_")[1]) for name in main_ball["wasb"]["counts"] if name.startswith("far_") and name not in ("far_hit", "far_visible")})
    rows = []
    for index, low in enumerate(bins):
        keys = [f"{side}_{low:g}" for side in ("near", "far")]
        cells = [value(main_ball[model]["rates"][key]) if main_ball[model]["counts"][f"{key}_visible"] >= 50 else "—" for model in BALL for key in keys]
        rows.append([f"{low:g}–{bins[index + 1]:g}" if index + 1 < len(bins) else f"{low:g}–", *(str(main_ball["wasb"]["counts"][f"{key}_visible"]) for key in keys), *cells])
    table("球の直径（1080pの画素）別の検出率（50球未満は —）", ["直径", "手前の球数", "奥の球数", *(f"{name} {side}" for name in BALL.values() for side in ("手前", "奥"))], rows)
    rows = [[BALL[model], {"near": "手前", "far": "奥"}[side], str(run["runs"]), f"{run['median_frames']:g}", f"{run['max_frames']}（{run['max_seconds']:.1f}秒）",
             f"{100 * run['share_of_misses_in_runs_over_0.25s']:.1f}"] for model, sides in ball["miss_runs"].items() for side, run in sides.items() if run["runs"]]  # fmt: skip
    table("連続した見逃しの長さ（コマ）", ["モデル", "側", "区間数", "中央値", "最長", "0.25秒を超える区間に含まれる見逃しの割合"], rows)
    table("採点した球", ["設置", "見えている球", "画面の外", "採点しないコマ"], [[setup, *(f"{ball['states'][setup][name]:,}" for name in ("visible", "out_of_frame", "excluded"))] for setup in SETUPS])

    table("選手検出（IoU 0.5以上、信頼度0.30以上）", ["モデル", "検出率（全体）", "手前側", "奥側", "選手が重なる場面"],
          [[name, *(spread(people["models"][model]["rates"][key]) for key in ("all", "near", "far", "overlap"))] for model, name in PEOPLE.items()])  # fmt: skip
    for key, label in (("all", "全体"), ("near", "手前側"), ("far", "奥側"), ("overlap", "選手が重なる場面")):
        table(f"選手検出・設置別（{label}）", ["モデル", *SETUPS], [[name, *setups(people["models"][model]["rates"][key])] for model, name in PEOPLE.items()])
    table("選手検出・IoU 0.3以上", ["モデル", "全体", "手前側", "奥側", "重なる場面"],
          [[name, *(value(people["models"][f"{model} iou30"]["rates"][key]) for key in ("all", "near", "far", "overlap"))] for model, name in PEOPLE.items()])  # fmt: skip
    counts = people["models"]["dino-swinl"]["counts"]
    heights = sorted(float(name.removeprefix("far_").removesuffix("_total")) for name in counts if name.startswith("far_") and name.endswith("_total") and name != "far_total")
    rows = []
    for index, low in enumerate(heights):
        total = counts[f"far_{low:g}_total"]
        if total >= 50:
            end = f"{heights[index + 1]:g}" if index + 1 < len(heights) else ""
            rows.append([f"{low:g}–{end}", f"{total:,}", *(value(people["models"][model]["rates"][f"far_{low:g}"]) for model in PEOPLE)])
    table("奥の選手の枠の高さ（1080pの画素）別の検出率", ["高さ", "枠の数", *PEOPLE.values()], rows)
    table("採点した選手の枠", ["設置", "採点した枠", "姿勢の欠けが0.5秒超", "半分以上が画面の外"], [[setup, *(f"{people['frames'][setup][name]:,}" for name in ("scored", "long_gap", "outside"))] for setup in SETUPS])

    conditions = tracking["conditions"]
    rows = []
    for method, name in TRACKERS.items():
        raw, linked = conditions[method], conditions[f"{method} linked"]
        count = raw["counts"]
        rows.append([name, spread(raw["rates"]["idf1"], 2), spread(linked["rates"]["idf1"], 2), *(f"{count[key]:,}" for key in ("switches", "fragments", "kept", "others"))])
    table("選手Tracking", ["追跡方式", "IDF1", "連結後IDF1", "ID切替（回）", "分断（回）", "選手保持数", "非選手残存数"], rows)
    table("選手Tracking・設置別（IDF1）", ["追跡方式", *SETUPS], [[name, *setups(conditions[method]["rates"]["idf1"], 2)] for method, name in TRACKERS.items()])
    table("選手Tracking・設置別（連結後IDF1）", ["追跡方式", *SETUPS], [[name, *setups(conditions[f"{method} linked"]["rates"]["idf1"], 2)] for method, name in TRACKERS.items()])
    table("選手Tracking・設置別（ID切替 / 分断）", ["追跡方式", *SETUPS],
          [[name, *(f"{conditions[method]['by_setup'][setup]['switches']} / {conditions[method]['by_setup'][setup]['fragments']}" for setup in SETUPS)] for method, name in TRACKERS.items()])  # fmt: skip
    table("選手Tracking・手前と奥（IDF1の再現側 = 選手の枠に正しいIDが付いた割合）", ["追跡方式", "手前側", "奥側"],
          [[name, *(f"{100 * conditions[f'{method} {side}']['counts']['idtp'] / conditions[f'{method} {side}']['counts']['players']:.2f}" for side in ("near", "far"))] for method, name in TRACKERS.items()])  # fmt: skip
    rows = []
    for choice, name in CHOICES.items():
        entry = conditions[f"select {choice}"]
        rows.append([name, spread(entry["rates"]["precision"], 2), spread(entry["rates"]["recall"], 2), *(f"{entry['counts'][key]:,}" for key in ("kept", "others", "unclear"))])
    table("コート校正と選手抽出", ["選手の選び方", "適合率", "再現率", "採用した選手枠", "誤採用した非選手枠", "判定しない採用枠"], rows)
    for key, label in (("precision", "適合率"), ("recall", "再現率")):
        table(f"選手抽出・設置別（{label}）", ["選手の選び方", *SETUPS], [[name, *setups(conditions[f"select {choice}"]["rates"][key], 2)] for choice, name in CHOICES.items()])

    stages, sides = failures["stages"], ("near", "far")
    names = {"kept": "採用された", "undetected": "検出がない", "untracked": "追跡されない", "rejected": "選別で外れた"}
    table("選手の枠が失われた段階（StrongSORT++＋Pose、コート内の滞在時間＋軌跡の連結）", ["段階", "手前側", "奥側", *SETUPS],
          [[label, *(f"{stages['all'][f'{key}_{side}']:,}" for side in sides), *(f"{sum(stages[setup][f'{key}_{side}'] for side in sides):,}" for setup in SETUPS)] for key, label in names.items()])  # fmt: skip
    names = {"short_track": "軌跡の全体が25%に届かない", "after_jump": "足元の跳びで切られ、断片が25%に届かない", "after_gap": "1秒超の空きで切られ、断片が25%に届かない",
             "ambiguous": "つなぐ相手が曖昧な1秒未満の断片", "cap": "7番目以降"}  # fmt: skip
    table("選別で外れた枠の理由", ["理由", "手前側", "奥側", *SETUPS],
          [[label, *(f"{losses['all'][f'{key}_{side}']:,}" for side in sides), *(f"{sum(losses[setup][f'{key}_{side}'] for side in sides):,}" for setup in SETUPS)] for key, label in names.items()])  # fmt: skip
    cut = losses["all"]
    print(f"\n足元の跳びで切った箇所（選手の軌跡）: 前後が同じ選手 {cut['cut_same_player']}、違う選手 {cut['cut_other_player']}、片側の選手が分からない {cut['cut_unknown']}。")
    change, lost = failures["id_changes"], failures["breaks"]
    print(f"ID の変化 {change['cases']} 回: 奥側 {change['far']}、ほかの選手と重なる {change['players_overlap']}、検出漏れを伴う {change['with_detector_miss']}。"
          f"変わった先は、別の選手の ID {change['new_id_other']}、本人の以前の ID {change['new_id_own']}、新しい ID {change['new_id_fresh']}。")  # fmt: skip
    print(f"途切れ {lost['cases']:,} 回（計 {lost['frames']:,} コマ、中央値 {lost['median_frames']:g} コマ、最長 {lost['max_frames']} コマ）: 奥側 {lost['far']}、検出漏れを伴う {lost['with_detector_miss']}、"
          f"大半が検出漏れ {lost['mostly_detector_miss']}、検出漏れのコマ {lost['detector_missed_frames']:,}。")  # fmt: skip


if __name__ == "__main__":
    main()
