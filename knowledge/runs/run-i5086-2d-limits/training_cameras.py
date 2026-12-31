"""学習映像（TrackNet のテニス映像 game1–10）と本実験の映像の、カメラ条件と球の見かけの大きさを比べる。

各 game の最初のコマでコート線の交点を目視で読み（0.6 倍の 768x432 での座標）、そこから求めた射影変換を
白線の明るさの峰へ繰り返し合わせ、平面校正する。歪みと主点のずれは無視するため、数値は目安。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from geometry import BALL_DIAMETER_M, CLIPS, cameras_of
from labels import ball_labels
from predict_ball import frames_of

from src.utils.geometry.planar_camera import fit_planar_camera

DOUBLES, SINGLES, BASE, SERVICE = 5.485, 4.115, 11.885, 6.40
NAMES = {
    "fl": (-DOUBLES, BASE), "fr": (DOUBLES, BASE), "nl": (-DOUBLES, -BASE), "nr": (DOUBLES, -BASE),
    "fls": (-SINGLES, BASE), "frs": (SINGLES, BASE), "nls": (-SINGLES, -BASE), "nrs": (SINGLES, -BASE),
    "sfl": (-SINGLES, SERVICE), "sfr": (SINGLES, SERVICE), "snl": (-SINGLES, -SERVICE), "snr": (SINGLES, -SERVICE),
}  # fmt: skip
READ = {
    1: dict(fl=(250, 100), fr=(522, 100), nl=(117, 320), nr=(652, 318), fls=(285, 100), frs=(487, 100), nls=(186, 320),
            nrs=(584, 317), sfl=(273, 128), sfr=(497, 128), snl=(223, 237), snr=(549, 237)),
    2: dict(fl=(226, 78), fr=(540, 78), nl=(109, 346), nr=(657, 344), fls=(264, 78), frs=(504, 78), nrs=(587, 344),
            sfl=(256, 117), sfr=(509, 117), snl=(209, 253), snr=(557, 253)),
    3: dict(fl=(253, 101), fr=(507, 101), nl=(104, 323), nr=(657, 321), fls=(285, 101), frs=(475, 101), nls=(176, 323),
            snl=(219, 234), snr=(541, 234)),
    4: dict(fl=(277.8, 91.2), fr=(491.4, 91.2), nl=(42.0, 266.4), nr=(724.2, 265.8), fls=(305.4, 90.6),
            frs=(465.0, 90.6), nls=(117.6, 267.6), nrs=(648.0, 267.6), snl=(213.0, 178.2), snr=(556.2, 178.8)),
    5: dict(fl=(275, 81), fr=(508, 81), nl=(74, 299), nr=(699, 299), nls=(147, 299), nrs=(628, 299), snl=(219, 198), snr=(554, 198)),
    6: dict(fl=(255, 133), fr=(510, 133), nl=(130, 358), nr=(642, 355), fls=(288, 133), frs=(478, 133), snl=(232, 272), snr=(539, 271)),
    7: dict(fl=(211, 73), fr=(539, 73), nl=(87, 321), nr=(667, 320), fls=(253, 73), frs=(505, 73), nls=(163, 320),
            nrs=(595, 320), sfl=(243, 111), sfr=(518, 111), snl=(193, 236), snr=(562, 236)),
    8: dict(fl=(235, 142), fr=(532, 142), nl=(136, 351), nr=(632, 349), fls=(272, 142), frs=(495, 142), nls=(199, 350),
            nrs=(568, 349), sfl=(264, 173), sfr=(504, 173), snl=(226, 280), snr=(542, 279)),
    9: dict(fl=(262, 97), fr=(520, 96), nl=(131, 347), nr=(653, 347), fls=(292, 97), frs=(487, 96), nls=(197, 346),
            sfl=(280, 129), sfr=(497, 129), snl=(233, 253), snr=(550, 252)),
    10: dict(fl=(246, 99), fr=(514, 99), nl=(136, 342), nr=(636, 342), fls=(280, 99), frs=(481, 99), nls=(200, 342),
             nrs=(573, 342), sfl=(269, 132), sfr=(490, 132), snl=(232, 254), snr=(538, 254)),
}  # fmt: skip


LINES = [((-DOUBLES, -BASE), (DOUBLES, -BASE)), ((-DOUBLES, BASE), (DOUBLES, BASE)), ((-DOUBLES, -BASE), (-DOUBLES, BASE)),
         ((DOUBLES, -BASE), (DOUBLES, BASE)), ((-SINGLES, -BASE), (-SINGLES, BASE)), ((SINGLES, -BASE), (SINGLES, BASE)),
         ((-SINGLES, -SERVICE), (SINGLES, -SERVICE)), ((-SINGLES, SERVICE), (SINGLES, SERVICE)), ((0.0, -SERVICE), (0.0, SERVICE))]  # fmt: skip


def align(gray: np.ndarray, homography: np.ndarray) -> tuple[np.ndarray, float, int]:
    """白線の峰に射影変換を合わせる。残差の中央値（画素）と、使えた線上の点の数も返す。"""
    smooth = cv2.GaussianBlur(gray, (0, 0), 0.8).astype(np.float32)
    ridge = smooth - cv2.GaussianBlur(gray, (0, 0), 6).astype(np.float32)
    world, along = [], []
    for start, end in LINES:
        steps = np.linspace(0.02, 0.98, 60)[:, None]
        world.append(np.array(start) + steps * (np.array(end) - np.array(start)))
        along.append(np.tile(np.array(end) - np.array(start), (60, 1)))
    points, directions = np.concatenate(world), np.concatenate(along)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    def image(values: np.ndarray) -> np.ndarray:
        return cv2.perspectiveTransform(values[:, None].astype(np.float64), homography)[:, 0]

    error, count = np.nan, 0
    for reach in (14, 12, 10, 8, 6, 5, 4, 4, 3, 3, 3, 3):
        pixels = image(points)
        tangent = image(points + 0.05 * directions) - pixels
        normal = np.stack((-tangent[:, 1], tangent[:, 0]), 1) / np.linalg.norm(tangent, axis=1, keepdims=True)
        offsets = np.arange(-reach, reach + 0.1, 0.25)
        grid = pixels[:, None] + offsets[None, :, None] * normal[:, None]
        profile = cv2.remap(ridge, grid[..., 0].astype(np.float32), grid[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        best = profile.argmax(1)
        strong = (profile.max(1) > 12) & (best > 0) & (best < len(offsets) - 1)
        target = pixels + offsets[best][:, None] * normal
        updated, kept = cv2.findHomography(points[strong], target[strong], cv2.RANSAC, max(reach / 2, 4.0))
        homography, count = updated, int(kept.sum())
        moved = ((image(points[strong]) - target[strong]) * normal[strong]).sum(1)
        error = float(np.median(np.abs(moved[kept[:, 0] > 0])))
    return homography, error, count


def view(center: np.ndarray, focal: float, rotation: np.ndarray, translation: np.ndarray, width: float) -> dict[str, float]:
    """球が高さ 1 m にあるときの、網へ入る 512 画素幅での球径。手前・奥はカメラから見た側。"""
    facing = 1.0 if center[1] < 0 else -1.0
    result = {"height_m": float(center[2]), "behind_baseline_m": float(abs(center[1]) - BASE), "side_m": float(center[0]),
              "focal_over_width": focal / width, "horizontal_view_deg": float(np.degrees(2 * np.arctan(width / 2 / focal)))}  # fmt: skip
    for name, y in (("near_baseline", -BASE), ("near_service", -SERVICE), ("net", 0.0), ("far_service", SERVICE), ("far_baseline", BASE)):
        depth = float((rotation @ np.array([0.0, y * facing, 1.0]) + translation)[2])
        result[f"ball_px_at_512_{name}"] = focal * BALL_DIAMETER_M / depth * 512 / width
    down = np.degrees(np.arcsin(-(rotation.T @ np.array([0.0, 0.0, 1.0]))[2]))
    result["down_deg"] = float(down)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, help="合わせたコート線を重ねた画像")
    args = parser.parse_args()
    root = args.mirror / "data/ball_detection/tracknet/shards"
    rows: dict[str, dict] = {}
    drawn: list[np.ndarray] = []
    for game, points in READ.items():
        shard = min(root.glob(f"tracknet+game{game}+Clip*.bin"))
        gray = cv2.cvtColor(next(iter(frames_of(shard))), cv2.COLOR_BGR2GRAY)
        raw = np.array(list(points.values()), np.float64) / 0.6
        corners = np.array([NAMES[name] for name in points])
        start, _ = cv2.findHomography(corners, raw, 0)  # 全点の最小二乗。歪みのある映像で外側の線を捨てない
        homography, error, count = align(gray, start)
        world = np.array([(x, y, 0.0) for x, y in NAMES.values()])
        pixels = cv2.perspectiveTransform(world[:, None, :2], homography)[:, 0]
        fit = fit_planar_camera(world, pixels, np.ones(len(world)), (gray.shape[1], gray.shape[0]), require_in_image=False)
        rows[f"game{game}"] = {**view(fit.center, float(fit.K[0, 0]), fit.R, fit.t, gray.shape[1]),
                               "rmse_px": fit.rmse_px, "line_error_px": error, "line_points": count}  # fmt: skip
        if args.overlay:
            frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            for line in LINES:
                ends = cv2.perspectiveTransform(np.array(line, np.float64)[:, None], homography)[:, 0].astype(int)
                cv2.line(frame, tuple(map(int, ends[0])), tuple(map(int, ends[1])), (0, 0, 255), 1, cv2.LINE_AA)
            drawn.append(cv2.resize(frame, (768, 432), interpolation=cv2.INTER_AREA))
    if args.overlay:
        cv2.imwrite(str(args.overlay), np.vstack([np.hstack(drawn[index : index + 2]) for index in range(0, len(drawn), 2)]))
    for clip in CLIPS:
        for camera in cameras_of(args.mirror, clip):
            rows[f"{clip} {camera.camera_id}"] = view(camera.center, float(camera.intrinsic[0, 0]), camera.rotation, camera.translation, 1920)
    truth = ball_labels(args.mirror)
    observed = {
        camera: {side: np.nanpercentile(np.concatenate([video.diameter_px[(video.state == "visible") & (video.side == side)]
                                                        for key, video in truth.items() if camera in ("all", key[-4:])]) * 512 / 1920, (5, 50, 95)).round(2).tolist()
                 for side in ("near", "far")} for camera in ("all", "cam0", "cam1", "cam2")}  # fmt: skip
    args.output.write_text(json.dumps({"cameras": rows, "meiji_ball_px_at_512_p5_p50_p95": observed}, indent=1, ensure_ascii=False))
    for name, row in rows.items():
        print(f"{name:26s} 高さ {row['height_m']:.1f} 後方 {row['behind_baseline_m']:.1f} 横 {row['side_m']:+.1f} m 画角 {row['horizontal_view_deg']:.0f}° 俯角 {row['down_deg']:.0f}° "
              f"球径@512 手前BL {row['ball_px_at_512_near_baseline']:.2f} ネット {row['ball_px_at_512_net']:.2f} 奥BL {row['ball_px_at_512_far_baseline']:.2f} rmse {row.get('rmse_px', 0):.2f} 線 {row.get('line_error_px', 0):.2f}/{row.get('line_points', 0)}")  # fmt: skip
    print(json.dumps(observed))


if __name__ == "__main__":
    main()
