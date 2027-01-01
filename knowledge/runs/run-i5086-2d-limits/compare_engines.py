"""TensorRT エンジンの検出を、保存済みの FP32（TOTNet は FP16 autocast）の検出と同じ映像で比べる。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from labels import (
    BallVideo,
    PlayerBox,
    ball_labels,
    player_labels,
    reconstructed_players,
)
from score_ball import MAIN, tally
from score_people import SAVED_DINO, matched


def people_recall(files: dict[str, Path], players: list[PlayerBox]) -> str:
    """同じ映像の選手の正解（3D から作った枠、IoU 0.5、信頼度 0.30）に対する検出率。"""
    members: dict[tuple[str, int], list[np.ndarray]] = {}
    for player in players:
        if player.key in files and not player.limbs_only:
            members.setdefault((player.key, player.frame), []).append(player.box)
    found = {name: rows(path) for name, path in files.items()}
    hits = [matched(np.stack(truth), found[key][frame][found[key][frame][:, 4] >= 0.30][:, :4]) > 0 for (key, frame), truth in members.items()]
    return f"{100 * np.concatenate(hits).mean():.2f}%"


def ball_recall(points: dict[str, np.ndarray], truth: dict[str, BallVideo]) -> str:
    parts = [tally(value, truth[key], np.ones(len(value), bool), MAIN) for key, value in points.items()]
    hit, given = (sum(int(part[name].sum()) for part in parts) for name in ("hit", "visible"))
    return f"{100 * hit / given:.2f}%"


def saved_dino(mirror: Path, name: str) -> Path:
    """#964 が保存した、全コマの DINO（FP32、0.30 以上）の検出。"""
    video, clip, camera = name.split("+")
    return mirror / SAVED_DINO / video / clip / f"{camera}.npz"


def rows(path: Path) -> list[np.ndarray]:
    with np.load(path) as file:
        kept = np.column_stack([file["boxes"], file["scores"]])
        return [kept[first:last] for first, last in zip(file["offsets"], file["offsets"][1:], strict=False)]


def overlap(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    low, high = np.maximum(box[:2], others[:, :2]), np.minimum(box[2:4], others[:, 2:4])
    shared = np.clip(high - low, 0, None).prod(1)
    area = [np.clip(value[..., 2:4] - value[..., :2], 0, None).prod(-1) for value in (box, others)]
    return shared / np.maximum(area[0] + area[1] - shared, 1e-9)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="前回の出力（people/ と predictions/meiji/）")
    parser.add_argument("--mirror", type=Path, required=True, help="正解の注釈がある repo のデータ")
    parser.add_argument("--engines", type=Path, required=True, help="エンジンの出力（people/ と predictions/meiji/）")
    args = parser.parse_args()
    players = reconstructed_players(args.reference / "pseudo_boxes", *player_labels(args.mirror))
    balls = ball_labels(args.mirror)
    for folder in sorted(path.parent for path in (args.engines / "people").glob("*_trt16/run.json")):
        name = folder.name.removesuffix("_trt16")
        names = [path.stem for path in sorted(folder.glob("*.npz"))]
        before = {key: saved_dino(args.mirror, key) if name.startswith("dino") else args.reference / "people" / name / f"{key}.npz" for key in names}
        iou, moved, score, lost, added, total = [], [], [], 0, 0, 0
        for path in sorted(folder.glob("*.npz")):
            new, old = rows(path), rows(before[path.stem])
            for mine, his in zip(new, old, strict=True):
                strong, mine_strong = his[his[:, 4] >= 0.30], mine[mine[:, 4] >= 0.30]
                total += len(strong)
                added += sum(not len(his) or overlap(box, his).max() < 0.5 or his[overlap(box, his).argmax(), 4] < 0.30 for box in mine_strong)
                for box in strong:
                    found = overlap(box, mine) if len(mine) else np.zeros(1)
                    best = int(found.argmax())
                    if found[best] < 0.5 or mine[best, 4] < 0.30:
                        lost += 1
                        continue
                    iou.append(found[best])
                    moved.append(np.abs(mine[best, :4] - box[:4]).max())
                    score.append(abs(mine[best, 4] - box[4]))
        run = json.loads((folder / "run.json").read_text())
        both = [people_recall(files, players) for files in (before, {key: folder / f"{key}.npz" for key in names})]
        print(f"{name}: 検出率 {both[0]} → {both[1]}、{total} 枠 欠落 {lost} 追加 {added} IoU 5%点 {np.percentile(iou, 5):.4f} 座標差 95%点 {np.percentile(moved, 95):.3f} px "
              f"score差 95%点 {np.percentile(score, 95):.4f} 推論 {1000 * run['inference_seconds'] / run['frames']:.1f} ms/コマ")  # fmt: skip
    for folder in sorted(path.parent for path in (args.engines / "predictions/meiji").glob("*/*_trt16/run.json")):
        reference = args.reference / "predictions/meiji" / folder.parent.name
        label = folder.name.removesuffix("_trt16")
        reference = reference / label if (reference / label).exists() else reference / f"{label}_fp16"
        same, both, gone, new_points, total, far = 0, 0, 0, 0, 0, []
        for path in sorted(folder.glob("*.npz")):
            with np.load(path) as mine, np.load(reference / path.name) as his:
                a, b = mine["every1"][:, :2], his["every1"][:, :2]
            x, y = np.isfinite(a[:, 0]), np.isfinite(b[:, 0])
            distance = np.hypot(*(a - b).T)[x & y]
            total, both, gone, new_points = total + len(a), both + len(distance), gone + int((y & ~x).sum()), new_points + int((x & ~y).sum())
            same += int((distance < 1).sum())
            far.append(distance)
        distance = np.concatenate(far)
        pair = []
        for source in (reference, folder):
            points = {}
            for path in sorted(folder.glob("*.npz")):
                with np.load(source / path.name) as file:
                    points[path.stem] = file["every1"]
            pair.append(ball_recall(points, balls))
        run = json.loads((folder / "run.json").read_text())
        print(f"{folder.parent.name}: 検出率 {pair[0]} → {pair[1]}、{total} コマ 両方あり {both} うち1px未満の差 {same} 6px以上の差 {(distance >= 6).sum()} 消えた点 {gone} 増えた点 {new_points} "
              f"推論 {1000 * run['inference_seconds'] / run['frames']:.1f} ms/コマ")  # fmt: skip


if __name__ == "__main__":
    main()
