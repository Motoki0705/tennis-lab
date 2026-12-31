"""目視の判断から、選手の枠の補完ファイルを作る。

番号は player_gaps.py の確認シートの番号。KEYFRAMES の枠は 220 画素のタイル上の座標で、
同じ組の間は画像座標で線形補間する。書いていない番号は補間した案をそのまま使う。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from player_gaps import COLUMNS, TILE, tiles

Box = tuple[float, float, float, float]
KEYFRAMES: list[dict[int, Box]] = [
    {1: (83, 30, 137, 170), 5: (81, 28, 139, 170), 9: (77, 24, 143, 171), 10: (73, 20, 147, 171)},
    {11: (75, 28, 145, 171), 12: (75, 28, 145, 171)},
    {99: (66, 50, 150, 168), 105: (42, 52, 138, 170), 112: (36, 52, 124, 168), 119: (32, 52, 116, 168),
     126: (30, 53, 103, 169), 133: (32, 56, 102, 168), 140: (33, 56, 107, 168), 147: (47, 56, 114, 165),
     154: (67, 56, 127, 165), 159: (80, 55, 135, 165)},
    {160: (59, 50, 139, 172), 161: (60, 50, 138, 172), 164: (68, 50, 135, 172), 167: (72, 50, 133, 172)},
    {171: (74, 50, 142, 168), 174: (70, 50, 150, 168), 177: (76, 50, 158, 172), 181: (78, 50, 150, 172)},
    {260: (80, 50, 152, 171), 261: (80, 50, 157, 171)},
    {266: (52, 50, 122, 174), 267: (60, 50, 124, 174), 268: (64, 50, 128, 174)},
    {276: (76, 50, 158, 172)},
    {277: (76, 50, 157, 172), 279: (76, 50, 157, 172), 280: (76, 50, 158, 170), 282: (78, 50, 152, 170)},
    {417: (54, 50, 176, 172)},
]  # fmt: skip
# 体のほとんどが画面の外にあり、端に手・靴・ラケットや体の細い一部だけが映るコマ。採点しない。
OUTSIDE = [(197, 220), (313, 406)]


def from_tile(proposal: list[float], box: Box) -> np.ndarray:
    x0, y0, x1, y1 = proposal
    scale = TILE / (1.8 * max(x1 - x0, y1 - y0))
    center = np.array([(x0 + x1) / 2, (y0 + y1) / 2] * 2)
    return (np.array(box) - TILE / 2) / scale + center


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--gaps", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sheet", type=Path, help="直した枠の確認シート")
    args = parser.parse_args()
    gaps = json.loads(args.gaps.read_text())
    boxes = {gap["id"]: np.array(gap["proposal"]) for gap in gaps}
    methods = {gap["id"]: "interpolated_checked" for gap in gaps}
    for group in KEYFRAMES:
        ids = sorted(group)
        values = np.stack([from_tile(gaps[number]["proposal"], group[number]) for number in ids])
        frames = [gaps[number]["frame"] for number in ids]
        if len({(gaps[i]["clip"], gaps[i]["camera"], gaps[i]["person"]) for i in ids}) != 1:
            raise ValueError(f"A key-frame group spans several tracks: {ids}")
        for number in range(ids[0], ids[-1] + 1):
            boxes[number] = np.array([np.interp(gaps[number]["frame"], frames, values[:, axis]) for axis in range(4)])
            methods[number] = "corrected"
    for first, last in OUTSIDE:
        for number in range(first, last + 1):
            methods[number] = "out_of_frame"
    rows = [
        {"clip": gap["clip"], "camera": f"cam{gap['camera']}", "person": gap["person"], "frame": gap["frame"],
         "decision": methods[gap["id"]],
         "box_xyxy": None if methods[gap["id"]] == "out_of_frame" else [round(float(v), 1) for v in boxes[gap["id"]]]}
        for gap in gaps
    ]  # fmt: skip
    args.output.write_text("[\n" + ",\n".join(json.dumps(row) for row in rows) + "\n]\n")
    print(Counter(row["decision"] for row in rows))
    if not args.sheet:
        return
    shown = [{**gap, "proposal": boxes[gap["id"]].tolist()} for gap in gaps if methods[gap["id"]] == "corrected"]
    images = []
    for key in dict.fromkeys((item["clip"], item["camera"]) for item in shown):
        items = [item for item in shown if (item["clip"], item["camera"]) == key]
        video, name = key[0].split("/")
        images += tiles((args.dataset / "videos" / video / "clips" / name / f"media/cam{key[1]}.mp4", items))
    order = [item for key in dict.fromkeys((i["clip"], i["camera"]) for i in shown) for item in shown if (item["clip"], item["camera"]) == key]
    picks = [i for i, item in enumerate(order) if len(order) < 60 or item["id"] % 2 == 0 or not 99 <= item["id"] <= 159]
    height = -(-len(picks) // COLUMNS)
    sheet = np.full((height * (TILE + 18), COLUMNS * (TILE + 4), 3), 255, np.uint8)
    for offset, index in enumerate(picks):
        top, left = offset // COLUMNS * (TILE + 18) + 18, offset % COLUMNS * (TILE + 4)
        sheet[top : top + TILE, left : left + TILE] = images[index]
        cv2.putText(sheet, f"#{order[index]['id']} f{order[index]['frame']}", (left + 2, top - 5), 0, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(args.sheet), sheet)


if __name__ == "__main__":
    main()
