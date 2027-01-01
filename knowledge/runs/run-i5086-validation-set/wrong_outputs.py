"""球の「違う場所への予測」が何に当たったかを調べる。正解からの距離と、同じ場所に出続けた割合を数え、WASB から無作為に選んだ例を並べる。

画像（左から、予測の位置の 2 コマ前・そのコマ・2 コマ後、正解の位置）は目視用で、人が写るため記録には入れない。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from ball_truth import final_truth, read_supplement
from score_detection import BALL, SETTING, name_of

NEAR, CELL, STAY, SAMPLE, HALF = 30, 8, 30, 24, 40


def strip(path: Path, frame: int, place: np.ndarray, truth: np.ndarray, label: str) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame - 2))
    images = [capture.read()[1] for _ in range(5)]

    def crop(image: np.ndarray, point: np.ndarray) -> np.ndarray:
        x, y = (int(round(value)) for value in point)
        wide = cv2.copyMakeBorder(image, HALF, HALF, HALF, HALF, cv2.BORDER_REPLICATE)
        return cv2.resize(wide[y : y + 2 * HALF, x : x + 2 * HALF], (160, 160), interpolation=cv2.INTER_CUBIC)

    tiles = [crop(images[index], place) for index in (0, 2, 4)] + [crop(images[2], truth)]
    cv2.circle(tiles[1], (80, 80), 22, (0, 0, 255), 1)
    cv2.circle(tiles[3], (80, 80), 22, (0, 255, 0), 1)
    cv2.putText(tiles[0], label, (2, 12), 0, 0.38, (0, 255, 255), 1)
    return np.hstack(tiles)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("validation_set.json"))
    parser.add_argument("--supplement", type=Path, default=Path(__file__).with_name("ball_supplement.json"))
    for name in ("matches", "imported", "reconstruction", "ball", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    supplement, counts, pool = read_supplement(args.supplement), defaultdict(list), defaultdict(list)
    for row in json.loads(args.manifest.read_text())["clips"]:
        for camera, video in final_truth(args.matches, args.imported, args.reconstruction, row, supplement).items():
            for model in BALL:
                with np.load(args.ball / model / SETTING / f"{name_of(row, camera)}.npz") as file:
                    found = file["every1"][:, :2]
                distance = np.hypot(*(found - video.xy).T)
                wrong = (video.state == "visible") & np.isfinite(found[:, 0]) & (distance > 6)
                cells = Counter(map(tuple, np.round(found[wrong] / CELL).astype(int)))
                counts[model, row["setup"]].append([wrong.sum(), (distance[wrong] <= NEAR).sum(), sum(count for count in cells.values() if count >= STAY)])
                if model == "wasb":
                    pool["S4" if row["setup"] == "S4" else "S1-S3"] += [(row["clip"], camera, int(frame), found[frame], video.xy[frame]) for frame in np.flatnonzero(wrong)]
    result = {f"{model}/{setup}": dict(zip(("wrong", "within_30px", "same_8px_cell_30_frames"), map(int, np.sum(rows, 0)), strict=True)) for (model, setup), rows in counts.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "wrong_outputs.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))
    for (name, items), seed in zip(sorted(pool.items()), (4, 3), strict=True):
        picks = [items[index] for index in sorted(np.random.default_rng(seed).permutation(len(items))[:SAMPLE])]
        rows = [strip(args.matches / clip.split("/")[0] / "clips" / clip.split("/")[1] / "media" / f"{camera}.mp4", frame, place, truth, f"{clip[6:9]}/{clip[-3:]} {camera} f{frame}")
                for clip, camera, frame, place, truth in picks]  # fmt: skip
        cv2.imwrite(str(args.output / f"wasb_{name}.jpg"), np.hstack([np.vstack(rows[: SAMPLE // 2]), np.vstack(rows[SAMPLE // 2 :])]))


if __name__ == "__main__":
    main()
