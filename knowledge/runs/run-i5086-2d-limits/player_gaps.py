"""選手の枠が欠けたコマについて、前後の枠の線形補間を案として重ねた確認シートを作る。

案は評価する検出器の出力を使わずに作る。採否と修正は目視で決める。
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from geometry import CLIPS

TILE, COLUMNS, ROWS = 220, 7, 6


def player_boxes(root: Path, clip: str, camera: str) -> dict[str, dict[int, np.ndarray]]:
    """選手ごとの {コマ: 枠}。同じ人物に枠が複数あるコマは面積が最大の枠を使う。"""
    video, name = clip.split("/")
    record = json.loads((root / "videos" / video / "clips" / name / "annotations/player_association/labels.json").read_text())
    players = [person["person_id"] for person in record["people"] if person["role"] == "player"]
    labels = record["cameras"][camera]
    result: dict[str, dict[int, np.ndarray]] = {player: {} for player in players}
    for frame, person, box in zip(labels["frames"], labels["person"], labels["boxes_xyxy"], strict=True):
        if person not in result:
            continue
        value, previous = np.array(box, float), result[person].get(frame)
        if previous is None or np.prod(value[2:] - value[:2]) > np.prod(previous[2:] - previous[:2]):
            result[person][frame] = value
    return result


def find_gaps(root: Path) -> list[dict]:
    gaps = []
    for clip, count in CLIPS.items():
        for index in range(3):
            for player, boxes in player_boxes(root, clip, f"cam{index}").items():
                known = np.array(sorted(boxes))
                values = np.stack([boxes[frame] for frame in known])
                for frame in sorted(set(range(count)) - set(known.tolist())):
                    proposal = [float(np.interp(frame, known, values[:, axis])) for axis in range(4)]
                    gaps.append({"clip": clip, "camera": index, "person": player, "frame": frame, "proposal": proposal,
                                 "nearest_known": int(np.abs(known - frame).min())})  # fmt: skip
    return gaps


def tiles(task: tuple[Path, list[dict]]) -> list[np.ndarray]:
    path, items = task
    cv2.setNumThreads(1)
    capture, index, frames = cv2.VideoCapture(str(path)), 0, {}
    wanted = {item["frame"] for item in items}
    while index <= max(wanted) and capture.grab():
        if index in wanted:
            frames[index] = capture.retrieve()[1]
        index += 1
    out = []
    for item in items:
        x0, y0, x1, y1 = item["proposal"]
        half = max(x1 - x0, y1 - y0) * 0.9
        scale = TILE / (2 * half)
        move = np.array([[scale, 0, TILE / 2 - scale * (x0 + x1) / 2], [0, scale, TILE / 2 - scale * (y0 + y1) / 2]])
        tile = cv2.warpAffine(frames[item["frame"]], move, (TILE, TILE), flags=cv2.INTER_CUBIC, borderValue=(80, 0, 80))
        low, high = np.percentile(tile, (1, 99))
        tile = np.clip((tile - low) / max(high - low, 24) * 255, 0, 255).astype(np.uint8)
        corner = [tuple(int(round(v)) for v in move @ np.array([x, y, 1.0])) for x, y in ((x0, y0), (x1, y1))]
        cv2.rectangle(tile, corner[0], corner[1], (0, 200, 255), 1)
        out.append(tile)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    gaps = find_gaps(args.dataset)
    groups: dict[tuple[str, int], list[dict]] = {}
    for number, gap in enumerate(gaps):
        gap["id"] = number
        groups.setdefault((gap["clip"], gap["camera"]), []).append(gap)
    tasks = []
    for (clip, camera), items in groups.items():
        video, name = clip.split("/")
        tasks.append((args.dataset / "videos" / video / "clips" / name / f"media/cam{camera}.mp4", items))
    with ProcessPoolExecutor(6) as pool:
        images = [image for part in pool.map(tiles, tasks) for image in part]
    page = COLUMNS * ROWS
    for start in range(0, len(gaps), page):
        sheet = np.full((ROWS * (TILE + 18), COLUMNS * (TILE + 4), 3), 255, np.uint8)
        for offset, (gap, image) in enumerate(zip(gaps[start : start + page], images[start : start + page], strict=True)):
            top, left = offset // COLUMNS * (TILE + 18) + 18, offset % COLUMNS * (TILE + 4)
            sheet[top : top + TILE, left : left + TILE] = image
            label = f"#{gap['id']} {gap['clip'][6:9]}/{gap['clip'][-3:]} c{gap['camera']} {gap['person'][-1]} f{gap['frame']}"
            cv2.putText(sheet, label, (left + 2, top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(args.output / f"sheet_{start // page:03d}.png"), sheet)
    (args.output / "gaps.json").write_text(json.dumps(gaps))
    print(len(gaps), "sheets", -(-len(gaps) // page))


if __name__ == "__main__":
    main()
