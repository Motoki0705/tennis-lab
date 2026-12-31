"""既存の注釈から無作為に選んだコマを切り出し、目視で確かめるシートを作る（球 120、選手の枠 84）。"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from ball_gaps import HALF, crops
from geometry import CLIPS, ball_rows
from player_gaps import TILE, player_boxes, tiles

SEED = 5086


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = args.mirror / "archive/tennis-recordings/processed/meiji_3cam/dataset"
    random = np.random.default_rng(SEED)
    balls, players = [], []
    for clip in CLIPS:
        for camera in range(3):
            for row in ball_rows(args.mirror, clip, camera):
                if row["point"]["kind"] == "observed":
                    balls.append({"clip": clip, "camera": camera, "frame": row["frame_index"], "center": row["point"]["xy_native"]})
            for person, boxes in player_boxes(dataset, clip, f"cam{camera}").items():
                players += [{"clip": clip, "camera": camera, "frame": frame, "person": person, "proposal": box.tolist()}
                            for frame, box in boxes.items()]  # fmt: skip
    picked = {
        "ball": [balls[index] for index in np.sort(random.choice(len(balls), 120, replace=False))],
        "player": [players[index] for index in np.sort(random.choice(len(players), 84, replace=False))],
    }
    zoom = 3
    for name, items in picked.items():
        groups: dict[tuple[str, int], list[dict]] = {}
        for item in items:
            groups.setdefault((item["clip"], item["camera"]), []).append(item)
        tasks = []
        for (clip, camera), members in groups.items():
            video, folder = clip.split("/")
            tasks.append((dataset / "videos" / video / "clips" / folder / f"media/cam{camera}.mp4", members))
        with ProcessPoolExecutor(6) as pool:
            images = [image for part in pool.map(crops if name == "ball" else tiles, tasks) for image in part]
        ordered = [item for members in groups.values() for item in members]
        drawn = []
        for number, (item, image) in enumerate(zip(ordered, images, strict=True)):
            if name == "ball":  # 左: 元画像、右: 背景との差。中央が注釈の位置
                frame, background = image
                low, high = np.percentile(frame, (1, 99.5))
                left = np.clip((frame - low) / max(high - low, 24) * 255, 0, 255).astype(np.uint8)
                change = np.abs(frame.astype(np.float32) - background.astype(np.float32)).max(2)
                change = np.clip(cv2.GaussianBlur(change, (0, 0), 1.0) / max(change.max() * 0.5, 12) * 255, 0, 255)
                right = cv2.cvtColor(change.astype(np.uint8), cv2.COLOR_GRAY2BGR)
                pair = [cv2.resize(part, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC) for part in (left, right)]
                middle = int((HALF + 0.5) * zoom)
                cv2.circle(pair[1], (middle, middle), 15, (0, 200, 255), 1, cv2.LINE_AA)
                for x, y in ((middle, 3), (3, middle)):
                    cv2.circle(pair[0], (x, y), 3, (0, 255, 255), -1)
                image = np.hstack(pair)
            canvas = np.full((image.shape[0] + 18, image.shape[1] + 4, 3), 255, np.uint8)
            canvas[18:, : image.shape[1]] = image
            label = f"{name[0]}{number} {item['clip'][8]}/{item['clip'][-2:]} c{item['camera']} f{item['frame']} {item.get('person', '')[-1:]}"
            cv2.putText(canvas, label, (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
            drawn.append(canvas)
        columns, rows = (5, 8) if name == "ball" else (7, 6)
        for start in range(0, len(drawn), columns * rows):
            part = drawn[start : start + columns * rows]
            lines = [np.hstack(part[index : index + columns]) for index in range(0, len(part), columns)]
            cv2.imwrite(str(args.output / f"{name}_{start // (columns * rows)}.png"), np.vstack(lines))
        (args.output / f"{name}.json").write_text(json.dumps(ordered))
    print(len(balls), len(players), TILE)


if __name__ == "__main__":
    main()
