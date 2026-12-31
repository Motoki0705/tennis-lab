"""球の注釈が欠けたコマの予想位置を出し、目視用の拡大シートを作る。

予想は (1) ほかの 2 視点で球が見えていれば三角測量の投影に、前後のコマで測ったずれ（校正の誤差）を
足した位置、(2) なければ 2D 軌跡の線形補間。
左に元画像、右に前後のコマの中央値（背景）との差を並べ、差の頂点を候補として丸で示す。
候補は評価するモデルの出力を使わずに作る。採否は目視で決める。
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from geometry import CLIPS, ball_rows, cameras_of, project

from src.utils.geometry.triangulation import PinholeCamera, triangulate_multiview

HALF, ZOOM, COLUMNS, ROWS = 24, 3, 5, 8  # 48x48 画素を 3 倍で表示
SEARCH = 10  # 候補を探す半径（1080p の画素）
STRONG = 4.0  # 差の頂点がこれ以上なら、規則としては「見える」
BACKGROUND = (-16, -12, -8, -5, 5, 8, 12, 16)  # 背景に使うコマの差


def from_other_views(uv: np.ndarray, cameras: list[PinholeCamera], camera: int) -> np.ndarray:
    """この視点の注釈を使わず、ほかの 2 視点だけから求めた画像上の位置。"""
    others = [index for index in range(len(cameras)) if index != camera]
    seen = np.isfinite(uv[:, others, 0])
    result = triangulate_multiview(
        np.nan_to_num(uv[:, others]), seen.astype(float), np.stack([cameras[index].matrix for index in others])
    )
    return project(np.where(result.valid[:, None], result.points, np.nan), cameras[camera])[0]


def find_gaps(mirror: Path) -> list[dict]:
    gaps = []
    for clip, count in CLIPS.items():
        cameras = cameras_of(mirror, clip)
        rows = [ball_rows(mirror, clip, camera) for camera in range(3)]
        uv = np.full((count, 3, 2), np.nan)
        for camera in range(3):
            for row in rows[camera]:
                if row["point"]["kind"] == "observed":
                    uv[row["frame_index"], camera] = row["point"]["xy_native"]
        frames = np.arange(count)
        for camera in range(3):
            known = np.isfinite(uv[:, camera, 0])
            line = np.stack([np.interp(frames, frames[known], uv[known, camera, axis]) for axis in range(2)], 1)
            predicted = from_other_views(uv, cameras, camera)
            shift = uv[:, camera] - predicted
            measured = np.flatnonzero(np.isfinite(shift[:, 0]))
            for frame in frames[~known]:
                nearest = int(np.abs(frames[known] - frame).min())
                near = measured[np.argsort(np.abs(measured - frame))[:7]]
                source = "other_views" if np.isfinite(predicted[frame, 0]) else "interpolated"
                center = predicted[frame] + np.median(shift[near], 0) if source == "other_views" else line[frame]
                gaps.append({"clip": clip, "camera": camera, "frame": int(frame), "kind": rows[camera][frame]["point"]["kind"],
                             "source": source, "center": [float(center[0]), float(center[1])], "nearest_known": nearest,
                             "inside": bool(0 <= center[0] < 1920 and 0 <= center[1] < 1080)})  # fmt: skip
    return gaps


def crops(task: tuple[Path, list[dict]]) -> list[tuple[np.ndarray, np.ndarray]]:
    """各コマの切り出しと、同じ場所の背景（中央値）を返す。"""
    path, items = task
    cv2.setNumThreads(1)
    wanted: dict[int, list[tuple[int, int]]] = {}
    for number, item in enumerate(items):
        for slot, shift in enumerate((0, *BACKGROUND)):
            wanted.setdefault(item["frame"] + shift, []).append((number, slot))
    stacks: list[dict[int, np.ndarray]] = [{} for _ in items]
    capture, index = cv2.VideoCapture(str(path)), 0
    while index <= max(wanted) and capture.grab():
        if index in wanted:
            padded = cv2.copyMakeBorder(capture.retrieve()[1], HALF, HALF, HALF, HALF, cv2.BORDER_REPLICATE)
            for number, slot in wanted[index]:
                x, y = (int(round(value)) for value in items[number]["center"])
                stacks[number][slot] = padded[y : y + 2 * HALF, x : x + 2 * HALF].copy()
        index += 1
    return [
        (stack[0], np.median([image for slot, image in stack.items() if slot], 0).astype(np.uint8)) for stack in stacks
    ]


def candidate(image: np.ndarray, background: np.ndarray) -> tuple[np.ndarray, tuple[float, float], float]:
    """背景との差の地図、頂点の重心（切り出し内の画素）、周囲の揺れに対する頂点の高さ。"""
    difference = np.abs(image.astype(np.float32) - background.astype(np.float32)).max(2)
    smooth = cv2.GaussianBlur(difference, (0, 0), 1.0)
    grid = np.mgrid[: smooth.shape[0], : smooth.shape[1]] - HALF
    near = np.where(np.hypot(*grid) <= SEARCH, smooth, -1)
    y, x = np.unravel_index(int(near.argmax()), smooth.shape)
    top, left = max(y - 6, 0), max(x - 6, 0)
    patch = smooth[top : y + 7, left : x + 7]
    count, labels = cv2.connectedComponents((patch > 0.5 * smooth[y, x]).astype(np.uint8))
    inside = labels == labels[y - top, x - left]
    rows, columns = np.nonzero(inside)
    weight = patch[inside]
    center = (float((columns * weight).sum() / weight.sum() + left), float((rows * weight).sum() / weight.sum() + top))
    return smooth, center, float(smooth[y, x] / (np.median(smooth) + 1.0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    gaps = find_gaps(args.mirror)
    media = args.mirror / "archive/tennis-recordings/processed/meiji_3cam/dataset/videos"
    # 全視点で長く見失った区間は予想位置が当てにならないため、別に映像全体で確認する。
    for gap in gaps:
        gap["searchable"] = gap["inside"] and (gap["source"] == "other_views" or gap["nearest_known"] <= 8)
    shown = [gap for gap in gaps if gap["searchable"]]
    groups: dict[tuple[str, int], list[dict]] = {}
    for gap in shown:
        groups.setdefault((gap["clip"], gap["camera"]), []).append(gap)
    tasks = []
    for (clip, camera), items in groups.items():
        video, name = clip.split("/")
        tasks.append((media / video / "clips" / name / f"media/cam{camera}.mp4", items))
    with ProcessPoolExecutor(6) as pool:
        images = [image for part in pool.map(crops, tasks) for image in part]
    ordered = [gap for items in groups.values() for gap in items]
    page, size = COLUMNS * ROWS, 2 * HALF * ZOOM
    for start in range(0, len(ordered), page):
        sheet = np.full((ROWS * (size + 18), COLUMNS * (2 * size + 8), 3), 255, np.uint8)
        for offset, (gap, pair) in enumerate(zip(ordered[start : start + page], images[start : start + page], strict=True)):
            number = start + offset
            smooth, (x, y), strength = candidate(*pair)
            corner = [int(round(value)) - HALF for value in gap["center"]]
            gap.update(id=number, candidate=[corner[0] + x, corner[1] + y], strength=strength)
            top, left = offset // COLUMNS * (size + 18) + 18, offset % COLUMNS * (2 * size + 8)
            low, high = np.percentile(pair[0], (1, 99.5))
            stretched = np.clip((pair[0] - low) / max(high - low, 24) * 255, 0, 255).astype(np.uint8)
            tile = cv2.resize(stretched, (size, size), interpolation=cv2.INTER_CUBIC)
            contrast = np.clip(smooth / max(float(smooth.max()), 12) * 255, 0, 255).astype(np.uint8)
            change = cv2.cvtColor(cv2.resize(contrast, (size, size), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
            spot = (int((x + 0.5) * ZOOM), int((y + 0.5) * ZOOM))
            cv2.circle(change, spot, 15, (0, 220, 0) if strength >= STRONG else (60, 60, 255), 1, cv2.LINE_AA)
            for axis_x, axis_y in ((spot[0], 0), (0, spot[1])):  # 元画像側は縁の目盛りだけで位置を示す
                cv2.rectangle(tile, (axis_x - 2, axis_y - 2), (axis_x + 2, axis_y + 7), (0, 255, 255), -1)
            sheet[top : top + size, left : left + size] = tile
            sheet[top : top + size, left + size : left + 2 * size] = change
            mark = "" if gap["source"] == "other_views" else " ~"
            label = f"#{number} {gap['clip'][8]}/{gap['clip'][-2:]} c{gap['camera']} f{gap['frame']} s{strength:.0f}{mark}"
            cv2.putText(sheet, label, (left + 2, top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(args.output / f"sheet_{start // page:03d}.png"), sheet)
    (args.output / "gaps.json").write_text(json.dumps(gaps))
    counts: dict[str, int] = {}
    for gap in gaps:
        label = f"{gap['kind']} / {gap['source']} / {'画面内' if gap['inside'] else '画面外'}"
        counts[label] = counts.get(label, 0) + 1
    print(json.dumps(counts, ensure_ascii=False, indent=1), len(ordered), "sheets", -(-len(ordered) // page))


if __name__ == "__main__":
    main()
