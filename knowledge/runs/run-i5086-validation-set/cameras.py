"""検証セットのカメラ条件（高さ、ベースラインからの距離、水平画角）と、球が高さ 1 m にあるときの見かけの直径、
ベースラインの足元が縦に 1 画素ずれたときのコート上の距離（中央、コート幅の中の最小と最大）。設置とカメラごとの範囲を出す。"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from ball_truth import BALL_DIAMETER_M
from player_truth import View, sources

BASE, HALF_WIDTH = 11.885, 5.485  # ベースラインと、ダブルスのコートの半分の幅（m）
WIDTH, HEIGHT, INPUT = 1920, 1080, 512


def rays(view: View, pixels: np.ndarray) -> np.ndarray:
    """映像の画素が見ている向き（カメラ座標）。"""
    if view.lens is not None:
        pixels, inner = view.lens.ideal(pixels), view.lens.pinhole.intrinsic
    else:
        inner = view.camera.intrinsic
    flat = np.column_stack([(pixels - inner[:2, 2]) / inner[0, 0], np.ones(len(pixels))])
    return flat / np.linalg.norm(flat, axis=1, keepdims=True)


def condition(view: View) -> dict[str, float]:
    center = view.camera.center
    left, right = rays(view, np.array([[0.0, HEIGHT / 2], [WIDTH, HEIGHT / 2]]))
    facing = 1.0 if center[1] < 0 else -1.0
    result = {"height_m": center[2], "behind_baseline_m": abs(center[1]) - BASE, "side_m": abs(center[0]), "horizontal_view_deg": np.degrees(np.arccos(left @ right))}
    for name, y in (("near", -BASE), ("far", BASE)):
        ball = np.array([0.0, y * facing, 1.0])
        across = view.camera.rotation[0] * BALL_DIAMETER_M / 2
        edges = view.filmed(np.stack([ball - across, ball + across])[None], np.array([0]))[0]
        result[f"{name}_ball_px_at_512"] = np.linalg.norm(edges[1] - edges[0]) * INPUT / WIDTH
        across_court = np.stack([np.linspace(-HALF_WIDTH, HALF_WIDTH, 21), np.full(21, y * facing), np.zeros(21)], 1)
        pixels = view.camera.project(across_court)[0]
        metres = np.linalg.norm(view.camera.backproject_to_plane(pixels + [0, 1])[0][:, :2] - across_court[:, :2], axis=1)
        result |= {f"{name}_baseline_m_per_px": metres[10], f"{name}_baseline_m_per_px_least": metres.min(), f"{name}_baseline_m_per_px_most": metres.max()}
    return {name: float(value) for name, value in result.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("validation_set.json"))
    for name in ("matches", "reconstruction", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    found = defaultdict(list)
    for row in json.loads(args.manifest.read_text())["clips"]:
        for camera, view in zip(row["cameras"], sources(args.matches, args.reconstruction, row["clip"], row["num_frames"])[2], strict=True):
            found[row["setup"], camera].append(condition(view))
    result = {f"{setup}/{camera}": {name: [min(row[name] for row in rows), max(row[name] for row in rows)] for name in rows[0]} for (setup, camera), rows in sorted(found.items())}
    args.output.write_text(json.dumps(result, indent=1))
    for key, row in result.items():
        print(key, *(f"{name} {low:.2f}–{high:.2f}" for name, (low, high) in row.items()))


if __name__ == "__main__":
    main()
