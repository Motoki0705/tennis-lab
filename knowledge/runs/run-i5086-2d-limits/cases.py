"""失敗例の切り出し。球の見逃し（3 モデルとも）、選手の見逃しの後の ID 変化、途切れた軌跡の除外。"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from figures import save, style
from labels import DATASET, ball_labels, player_labels
from loss_stages import GROUPS, TRACKS
from score_ball import MAIN, MODELS, load, tally

BALL = [("video_000+clip_000+cam0", (738, 752, 766, 780, 794)), ("video_001+clip_001+cam2", (30, 45, 60, 75, 90)),
        ("video_002+clip_013+cam1", (36, 50, 64, 78, 92))]  # fmt: skip
PLAYER = [("video_000+clip_000+cam0", "B", (730, 745, 760, 775, 785), "検出漏れの後に\nIDが変わる"),
          ("video_000+clip_007+cam1", "B", (440, 480, 495, 540, 640), "途切れて別IDになり\n選手抽出で除外")]  # fmt: skip


def frames(mirror: Path, key: str, wanted: tuple[int, ...]) -> dict[int, np.ndarray]:
    video, clip, camera = key.split("+")
    capture = cv2.VideoCapture(str(mirror / DATASET / "videos" / video / "clips" / clip / "media" / f"{camera}.mp4"))
    result, index = {}, 0
    while index <= max(wanted):
        ok, image = capture.read()
        if not ok:
            raise ValueError(f"{key}: video ends at frame {index}")
        if index in wanted:
            result[index] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        index += 1
    return result


def crop(image: np.ndarray, center: np.ndarray, half: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    low = np.clip(np.round(center).astype(int) - half, 0, np.array([image.shape[1], image.shape[0]]) - 2 * np.array(half))
    return image[low[1] : low[1] + 2 * half[1], low[0] : low[0] + 2 * half[0]], low


def balls(mirror: Path, predictions: Path, folder: Path) -> None:
    import matplotlib.pyplot as plt

    truth = ball_labels(mirror)
    figure, axes = plt.subplots(len(BALL), 5, figsize=(7.2, 4.6))
    for row, (key, wanted) in zip(axes, BALL, strict=True):
        images, video = frames(mirror, key, wanted), truth[key]
        use = np.ones(len(video.state), bool)
        hits = {model: tally(load(predictions, "meiji", model, "in288_src720_stride1_every1", key), video, use, MAIN)["hit"] for model in MODELS}
        for axis, frame in zip(row, wanted, strict=True):
            if video.state[frame] != "visible":
                raise ValueError(f"{key} frame {frame} is not a scored visible ball")
            patch, low = crop(images[frame], video.xy[frame], (60, 60))
            axis.imshow(patch, interpolation="nearest")
            x, y = video.xy[frame] - low
            axis.add_patch(plt.Circle((x, y), 9, fill=False, color="#f2a600", linewidth=1.2))
            found = [MODELS[model] for model in MODELS if hits[model][frame]]
            axis.set_title(f"f{frame}　{'検出: ' + '・'.join(found) if found else '3モデルとも見逃し'}", fontsize=6)
            axis.set_xticks([])
            axis.set_yticks([])
        diameter = np.nanmedian(video.diameter_px[list(wanted)]) * 512 / 1920
        row[0].set_ylabel(f"{key[6:].replace('+', ' ')}\n入力での球径 {diameter:.1f} 画素", fontsize=6.5)
    save(figure, folder, "case_ball_far_misses")


def people(mirror: Path, hits: Path, folder: Path) -> None:
    import matplotlib.pyplot as plt

    players, _ = player_labels(mirror)
    detected = np.load(hits)["hits"]
    known = {(p.key, p.person[-1], p.frame): (p.box, bool(hit)) for p, hit in zip(players, detected, strict=True)}
    figure, axes = plt.subplots(len(PLAYER), 5, figsize=(7.2, 3.9))
    for row, (key, person, wanted, caption) in zip(axes, PLAYER, strict=True):
        video, clip, camera = key.split("+")
        track = np.load(mirror / TRACKS / video / clip / f"{camera}.npz")
        group = np.load(mirror / GROUPS / video / clip / "old.npz")[camera]
        images = frames(mirror, key, wanted)
        for axis, frame in zip(row, wanted, strict=True):
            box, hit = known[key, person, frame]
            patch, low = crop(images[frame], (box[:2] + box[2:]) / 2, (70, 85))
            axis.imshow(patch)
            x, y = box[:2] - low
            boxes, seen = track["boxes"][:, frame], track["observed"][:, frame]
            shared = np.clip(np.minimum(boxes[:, 2:], box[2:]) - np.maximum(boxes[:, :2], box[:2]), 0, None).prod(1)
            area = (boxes[:, 2:] - boxes[:, :2]).prod(1) + np.prod(box[2:] - box[:2]) - shared
            overlap = np.where(seen, shared / np.maximum(area, 1e-9), 0)
            best = int(overlap.argmax())
            tracked = overlap[best] >= 0.5
            kept = tracked and group[best, frame] >= 0
            state = f"ID {track['track_ids'][best]}" if tracked else "IDなし"
            state += "" if kept else "（除外）" if tracked else "（検出漏れ）" if not hit else "（検出あり）"
            axis.add_patch(plt.Rectangle((x, y), *(box[2:] - box[:2]), fill=False, linewidth=1.3,
                                         color="#257de0" if kept else "#ec4647", linestyle="-" if tracked else (0, (3, 2))))  # fmt: skip
            axis.set_title(f"f{frame}　{state}", fontsize=7)
            axis.set_xticks([])
            axis.set_yticks([])
        row[0].set_ylabel(f"{key[6:].replace('+', ' ')}\n{caption}", fontsize=6)
    save(figure, folder, "case_player_tracks")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--hits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    style()
    balls(args.mirror, args.predictions, args.output)
    people(args.mirror, args.hits, args.output)


if __name__ == "__main__":
    main()
