"""3 視点の球の注釈を三角測量し、各映像での手前・奥、見かけの球径、注釈がない視点での予想位置を求める。

校正は選手抽出の表（#2634）と同じ #933 のピンホール校正を使う。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.utils.geometry.triangulation import PinholeCamera, triangulate_multiview

CLIPS = {
    "video_000/clip_000": 1010,
    "video_000/clip_007": 652,
    "video_001/clip_001": 1300,
    "video_002/clip_013": 535,
}
STORES = "outputs/player_association/evaluate/meiji_clips/i933-observe-v1-20260927/stores"
SIDES = "outputs/court_side/evaluate/meiji_clips/i932-detector-v1-20260927/decisions_v2.json"
BALL_DIAMETER_M = 0.067


def cameras_of(mirror: Path, clip: str) -> list[PinholeCamera]:
    """共通コート座標のカメラ。y=0 がネット。"""
    (path,) = (mirror / STORES / clip / "components/court_calibration").glob("*/court_calibration.json")
    record = json.loads(path.read_text())

    def array(reference: dict[str, str]) -> np.ndarray:
        return np.load(path.parent / reference["array"])

    sides = json.loads((mirror / SIDES).read_text())
    (side,) = (entry for entry in sides["clips"] if entry["clip_id"] == clip)
    if not side["annotation"]["decided"]:
        raise ValueError(f"{clip}: camera side is undecided")
    result = []
    for view, turn in zip(
        record["payload"]["calibration"]["views"], side["annotation"]["view_half_turns"], strict=True
    ):
        raw = view["camera"]
        camera = PinholeCamera(
            raw["camera_id"], array(raw["intrinsic"]), array(raw["rotation"]), array(raw["translation"])
        )
        result.append(camera.half_turned(turn))
    return result


def ball_rows(mirror: Path, clip: str, camera: int) -> list[dict]:
    video, name = clip.split("/")
    path = mirror / f"data/ball_detection/meiji/recordings/{video}/clips/{name}/cam{camera}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def project(points: np.ndarray, camera: PinholeCamera) -> tuple[np.ndarray, np.ndarray]:
    local = points @ camera.rotation.T + camera.translation
    pixels = local @ camera.intrinsic.T
    with np.errstate(invalid="ignore", divide="ignore"):
        uv = pixels[:, :2] / pixels[:, 2:]
    uv[~(local[:, 2] > 0)] = np.nan
    return uv, local[:, 2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for clip, count in CLIPS.items():
        cameras = cameras_of(args.mirror, clip)
        uv = np.full((count, 3, 2), np.nan)
        for index in range(3):
            for row in ball_rows(args.mirror, clip, index):
                if row["point"]["kind"] == "observed":
                    uv[row["frame_index"], index] = row["point"]["xy_native"]
        seen = np.isfinite(uv[..., 0])
        result = triangulate_multiview(
            np.nan_to_num(uv), seen.astype(float), np.stack([camera.matrix for camera in cameras])
        )
        points = np.where(result.valid[:, None], result.points, np.nan)
        centers = np.stack([-camera.rotation.T @ camera.translation for camera in cameras])
        pixels, depths, residual = [], [], []
        for index, camera in enumerate(cameras):
            projected, depth = project(points, camera)
            pixels.append(projected)
            depths.append(depth)
            residual.append(np.hypot(*(projected - uv[:, index]).T))
        focal = np.array([camera.intrinsic[0, 0] for camera in cameras])
        np.savez_compressed(
            args.output / f"{clip.replace('/', '+')}.npz",
            points=points,
            camera_centers=centers,
            projected=np.stack(pixels, 1),
            depth=np.stack(depths, 1),
            diameter_px=focal * BALL_DIAMETER_M / np.stack(depths, 1),
            residual_px=np.stack(residual, 1),
            views=seen.sum(1),
        )
        valid = np.isfinite(points[:, 0])
        print(
            clip, "三角測量", int(valid.sum()), "/", count, "カメラ位置", centers.round(1).tolist(),
            "残差px中央/95%", [[round(float(np.nanpercentile(r, q)), 1) for q in (50, 95)] for r in residual],
            "高さ範囲", np.nanpercentile(points[:, 2], [1, 50, 99]).round(2).tolist(),
            "y範囲", np.nanpercentile(points[:, 1], [1, 99]).round(1).tolist(),
        )  # fmt: skip


if __name__ == "__main__":
    main()
