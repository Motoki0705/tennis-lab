"""検証セットの選手の枠を、多視点から復元した身体（SMPL-X、#4891 の採用版）の投影から作る。

カメラは #4891 が試合ごとに測った校正を使い、コマごとの小さな揺れ・レンズの歪み・カメラ間の時刻差も入れる。
検出器の枠は使わない。1 クリップ 1 npz（P 人、V 台、T コマ）:
  full, boxes  投影した外接枠と、それを画面で切り取った枠（xyxy）
  gap          姿勢を測れなかった区間の長さ（コマ）。0 はそのコマで測った姿勢。先頭・末尾の区間は EDGE
  near         選手がカメラと同じ側にいるか（クリップ内で固定）
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run-i5086-2d-limits"))
from pseudo_boxes import body_model, court_vertices  # noqa: E402

from src.tennis_scene.camera_calibration import CameraCalibration  # noqa: E402
from src.utils.geometry.lens import LensCamera  # noqa: E402
from src.utils.geometry.triangulation import PinholeCamera  # noqa: E402

SIZE = (1920, 1080)
WIDE = ("match_002", "match_003")  # cam1 が広角で、映像に歪みが残っている試合
EDGE = 10_000  # 前後の片方にしか測定がない区間
BODIES = {"match_001": "match_001-v1", "match_002": "match_002-v1", "match_003": "match_003-v1",
          "match_006": "match_006b-v1", "match_007": "match_007-v2", "match_008": "match_008-v1"}  # fmt: skip
FIRST = {"match_004": "video_000", "match_005": "video_001", "match_006": "video_002"}  # 先に復元した収録での名前


@dataclass(frozen=True)
class View:
    """1 台のカメラ。shift（画素）と turn（ラジアン）は、コマごとの映像のずれ。

    lens は映像に残るレンズの歪み。picture は、shift を足した画素を視線に戻すための、歪みのない絵の内部行列。
    """

    camera: PinholeCamera
    picture: np.ndarray
    lens: LensCamera | None
    shift: np.ndarray
    turn: np.ndarray

    def filmed(self, points: np.ndarray, frame: np.ndarray) -> np.ndarray:
        """コートの点 [T,N,3] が、自分の frame [T] の映像のどこに写るか。"""
        local = points @ self.camera.rotation.T + self.camera.translation
        if (local[..., 2] <= 0.05).any():
            raise ValueError(f"{self.camera.camera_id}: a vertex lies behind the camera")
        focal, middle = self.camera.intrinsic[0, 0], self.camera.intrinsic[:2, 2]
        x, y = local[..., 0] / local[..., 2], local[..., 1] / local[..., 2]
        rx, ry, rz = (self.turn[frame, axis][:, None] for axis in range(3))
        turned = np.stack([x * y * rx - (1 + x * x) * ry + y * rz, (1 + y * y) * rx - x * y * ry - x * rz], -1)
        uv = focal * (np.stack([x, y], -1) + turned) + middle + self.shift[frame][:, None]
        if self.lens is None:
            return uv
        ray = np.concatenate([(uv - self.picture[:2, 2]) / self.picture[0, 0], np.ones((*uv.shape[:-1], 1))], -1)
        straight = PinholeCamera(self.camera.camera_id, self.lens.pinhole.intrinsic, np.eye(3), np.zeros(3))
        bent, front = LensCamera(straight, self.lens.model, self.lens.k).project(ray.reshape(-1, 3))
        if not front.all():
            raise ValueError(f"{self.camera.camera_id}: points beyond its lens")
        return bent.reshape(uv.shape)


def wide_lens(match: str) -> tuple[LensCamera, np.ndarray]:
    """match_002・003 の cam1 のレンズと、#4891 が 3D の復元に使った「歪みを除いた映像」の内部行列。

    検証に使う映像（matches）は歪みを除く前のものなので、歪みのない絵の画素をこのレンズで元の映像へ戻す。
    """
    record = json.loads(Path(__file__).with_name(f"lens_{match}.json").read_text())
    found = CameraCalibration.from_document(record).cameras[1].correction
    if not np.allclose(found.view.rotation, found.lens.pinhole.rotation):
        raise ValueError(f"{match}: expected a lens-free picture that is not turned")
    return found.lens, found.view.intrinsic


def per_frame(row: dict, key: str, frames: int) -> np.ndarray:
    values = np.array(row[key], float)
    if "frame" not in row:
        return np.tile(values, (frames, 1))
    return np.stack([np.interp(np.arange(frames), row["frame"], column) for column in values.T], -1)


def sources(matches: Path, reconstruction: Path, clip: str, frames: int) -> tuple[Path, np.ndarray, list[View]]:
    """復元した身体のファイル、cam0 の各コマの時刻に当たる各カメラのコマ [V,T]、カメラ。"""
    match, name = clip.split("/")
    folder = reconstruction / BODIES.get(match, "-")
    body = folder / "placed" / f"{match}-{name}.npz"
    if body.exists():
        record = json.loads((folder / "cameras.json").read_text())
        views = []
        for camera, off in zip(record["cameras"], record["off"][name], strict=True):
            pinhole = PinholeCamera(camera["camera_id"], *(np.array(camera[key], float) for key in "KRt"))
            lens = LensCamera(pinhole, "radial", tuple(camera["lens"])) if "lens" in camera else None
            picture = pinhole.intrinsic
            if match in WIDE and camera["camera_id"] == "cam1":
                lens, picture = wide_lens(match)
            still = np.zeros((frames, 3))
            shift = per_frame(off, "px", frames) if "px" in off else still[:, :2]
            views.append(View(pinhole, picture, lens, shift, np.radians(per_frame(off, "turn_deg", frames)) if "turn_deg" in off else still))
        ball = folder / "ball" / f"{match}-{name}.npz"
    else:  # 先に復元した 3 本の収録。映像は共有校正で歪みを除いてある
        body = reconstruction / "teacher-v5/placed" / f"{FIRST[match]}-{name}.npz"
        found = CameraCalibration.from_document(json.loads((matches / match / "camera_calibration.json").read_text()))
        views = [View(camera.correction.view, camera.correction.view.intrinsic, None, np.zeros((frames, 2)), np.zeros((frames, 3))) for camera in found.cameras]
        ball = reconstruction / "meiji3-ball3d-v1" / f"{FIRST[match]}-{name}.npz"
    with np.load(ball) as file:
        return body, file["view_frame"][0].astype(float), views


def gaps(valid: np.ndarray) -> np.ndarray:
    """[T] 測れなかったコマが属する区間の長さ。測れたコマは 0。"""
    result = np.zeros(len(valid), int)
    edges = np.flatnonzero(np.diff(np.concatenate([[1], valid.astype(int), [1]])))
    for first, last in zip(edges[::2], edges[1::2], strict=True):
        result[first:last] = EDGE if first == 0 or last == len(valid) else last - first
    return result


def truth(matches: Path, reconstruction: Path, checkpoints: Path, output: Path, clip: str, frames: int) -> str:
    torch.set_num_threads(3)
    path, time, views = sources(matches, reconstruction, clip, frames)
    with np.load(path) as file:
        placed = {key: file[key] for key in file.files}
    players = len(placed["valid"])
    if placed["valid"].shape[1] != frames or time.shape != (len(views), frames):
        raise ValueError(f"{clip}: {placed['valid'].shape}, {time.shape}, expected {frames} frames")
    model, pelvis = body_model(checkpoints)
    full = np.full((players, len(views), frames, 4), np.nan)
    gap = np.zeros((players, len(views), frames), int)
    near = np.zeros((players, len(views)), bool)
    own = np.clip(np.round(time).astype(int), 0, frames - 1)
    for player in range(players):
        measured = placed["valid"][player] & placed["position_valid"][player]
        middle = np.median(placed["position"][player][placed["position_valid"][player], 1])
        on_cam0 = [[] for _ in views]
        first = 0
        for vertices in court_vertices(placed, player, model, pelvis):
            span = slice(first, first + len(vertices))
            for index, view in enumerate(views):
                uv = view.filmed(vertices, own[index, span])
                on_cam0[index].append(np.concatenate([uv.min(1), uv.max(1)], 1))
            first = span.stop
        for index, view in enumerate(views):
            boxes = np.concatenate(on_cam0[index])
            full[player, index] = np.stack([np.interp(np.arange(frames), time[index], edge) for edge in boxes.T], 1)
            gap[player, index] = gaps(measured)[np.abs(time[index][None] - np.arange(frames)[:, None]).argmin(1)]
            near[player, index] = np.sign(middle) == np.sign(view.camera.center[1])
    boxes = full.copy()
    boxes[..., 0::2] = boxes[..., 0::2].clip(0, SIZE[0])
    boxes[..., 1::2] = boxes[..., 1::2].clip(0, SIZE[1])
    np.savez_compressed(output / f"{clip.replace('/', '+')}.npz", full=full.astype(np.float32), boxes=boxes.astype(np.float32), gap=gap, near=near)
    share = [float((gap[player, 0] == 0).mean()) for player in range(players)]
    usable = [float((gap[player, 0] <= 30).mean()) for player in range(players)]
    return f"{clip} 姿勢を測定 {np.round(share, 2)} 0.5秒以内の補間を含む {np.round(usable, 2)}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--reconstruction", type=Path, required=True, help="#4891 の e028")
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    clips = sorted(json.loads(args.videos.read_text())["clips"], key=lambda row: -row["num_frames"])
    with ProcessPoolExecutor(5) as pool:
        jobs = [pool.submit(truth, args.matches, args.reconstruction, args.checkpoints, args.output, row["clip"], row["num_frames"]) for row in clips]
        for job in jobs:
            print(job.result(), flush=True)


if __name__ == "__main__":
    main()
