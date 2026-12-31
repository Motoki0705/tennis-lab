"""3 視点から復元した選手の身体（SMPL-X）を元の映像へ投影し、選手の枠の疑似的な正解を作る。

身体の姿勢・大きさ・位置は #4891 の復元、カメラは収録ごとの共有校正（レンズの歪みと時刻差を含む）を使う。
身体の頂点をすべて投影した外接枠を、画面で切り取ったものを枠とする。検出器の枠は使わない。
左右が決まらないなどで身体が採用されなかったコマは、姿勢を前後のコマから補間し、位置はそのコマの測定を使う（測定がなければ位置も補間する）。

video_000/clip_000 は #4891 の対象外なので、標準パイプライン（#931）の 2D 骨格を共有校正で三角測量し直し、
同じ復元の身体をその 17 関節へ剛体で合わせる（refit）。--refit で同じ合わせ方をほかのクリップにも当て、#4891 の配置と比べられる。
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from geometry import CLIPS
from scipy.spatial.transform import Rotation, Slerp

from src.submodules.configuration import SmplAssetPaths
from src.submodules.smpl_assets import SMPL_ASSET_SOURCES
from src.submodules.vendor.gvhmr.body_model import SmplxLite
from src.tennis_scene.camera_calibration import CameraCalibration
from src.tennis_scene.visualization.rendering.smpl_court import (
    load_smpl_joint_regressor,
    smpl_vertices_to_court,
)
from src.utils.geometry.matrices import SMPL_Y_UP_TO_COURT_Z_UP, rotation_matrix_z
from src.utils.geometry.rotation_conversions import matrix_to_rotation_6d
from src.utils.geometry.triangulation import (
    PointTriangulationConfig,
    triangulate_points,
)

MATCHES = {"video_000": "match_004", "video_001": "match_005", "video_002": "match_006"}
REFIT = "video_000/clip_000"
SCENE = "outputs/tennis_scene/evaluate/i931-default-meiji-clip000-20260927/store/exports"
SIZE = (1920, 1080)
BATCH = 64
MIN_JOINTS = 8  # 身体を合わせるのに要る関節の数
CONFIDENCE = 0.30  # 三角測量に使う 2D 関節の信頼度
JOINT_ERROR_PX = 20.0


def body_model(checkpoints: Path) -> tuple[SmplxLite, torch.Tensor]:
    """SMPL-X と、配置の原点（SMPL の骨盤）を頂点から求める係数。"""
    paths = SmplAssetPaths(
        **{name: (checkpoints / source.checkpoint_path).resolve(strict=True) for name, source in SMPL_ASSET_SOURCES.items()}
    )
    model = SmplxLite(model_path=(checkpoints / "body_models/smplx").resolve(strict=True), smpl_assets=paths).eval()
    pelvis = torch.from_numpy(load_smpl_joint_regressor(paths.smpl_neutral_joint_regressor)[:1])
    return model, pelvis @ torch.load(paths.smplx_to_smpl, map_location="cpu", weights_only=False).to_dense()


def filled_rotations(rotations: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """[T,J,3,3]。採用されなかったコマの姿勢を、前後の採用されたコマから補間する。両端は最も近いコマの姿勢。"""
    known = np.flatnonzero(valid)
    at = np.clip(np.arange(len(valid)), known[0], known[-1])
    return np.stack(
        [Slerp(known, Rotation.from_matrix(rotations[known, joint]))(at).as_matrix() for joint in range(rotations.shape[1])], 1
    )


def court_vertices(placed: dict[str, np.ndarray], player: int, model: SmplxLite, pelvis: torch.Tensor):
    """コート座標の頂点を、cam0 の時刻のコマごとに順に返す。"""
    valid = placed["valid"][player]
    rotations = np.zeros((len(valid), 22, 3, 3))
    rotations[valid, 0] = (
        rotation_matrix_z(placed["yaw"][player][valid])
        @ SMPL_Y_UP_TO_COURT_Z_UP
        @ Rotation.from_rotvec(placed["global_orient"][player][valid]).as_matrix().swapaxes(-1, -2)
    )
    rotations[valid, 1:] = Rotation.from_rotvec(placed["body_pose"][player][valid].reshape(-1, 3)).as_matrix().reshape(-1, 21, 3, 3)
    located, frames = np.flatnonzero(placed["position_valid"][player]), np.arange(len(valid))
    position = np.stack([np.interp(frames, located, placed["position"][player][located, axis]) for axis in range(3)], 1)
    six = matrix_to_rotation_6d(torch.from_numpy(filled_rotations(rotations, valid)).float()).flatten(1)
    betas = torch.from_numpy(placed["betas"][player]).float()
    with torch.inference_mode():
        for first in range(0, len(six), BATCH):
            part = six[first : first + BATCH][None]
            vertices = model(part[..., 6:], betas.expand(1, part.shape[1], -1), part[..., :6], rotation_type="r6d")[0]
            vertices = (vertices - pelvis @ vertices).numpy() * float(placed["scale"][player])
            yield vertices + position[first : first + BATCH, None]


def refit(source: np.ndarray, target: np.ndarray, valid: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """関節 source [T,17,3] を target へ合わせる。大きさは全コマ共通、回転と並進はコマごと。使えるコマも返す。"""
    count = len(source)
    rotation, middle, goal = np.tile(np.eye(3), (count, 1, 1)), np.zeros((count, 3)), np.zeros((count, 3))
    # 身体が復元されていないコマの頂点は、すべて同じ点になっている。
    ratio, usable = np.full(count, np.nan), (valid.sum(1) >= MIN_JOINTS) & (np.ptp(source, 1) > 0).any(1)
    for frame in np.flatnonzero(usable):
        keep = valid[frame]
        middle[frame], goal[frame] = source[frame, keep].mean(0), target[frame, keep].mean(0)
        a, b = source[frame, keep] - middle[frame], target[frame, keep] - goal[frame]
        u, singular, v = np.linalg.svd(b.T @ a)
        sign = np.diag([1, 1, np.sign(np.linalg.det(u @ v))])
        rotation[frame] = u @ sign @ v
        ratio[frame] = np.trace(np.diag(singular) @ sign) / (a**2).sum()
    return float(np.nanmedian(ratio)), rotation, np.stack([middle, goal], 1), usable


def refitted(vertices: Iterator[np.ndarray], coco: np.ndarray, target: np.ndarray, valid: np.ndarray):
    """頂点の塊を順に読み、三角測量した関節 target [T,17,3] へ合わせた頂点と、合わせられたコマを返す。"""
    blocks = [part.astype(np.float32) for part in vertices]
    source = np.concatenate([np.einsum("jv,tvc->tjc", coco, part) for part in blocks]).astype(float)
    scale, rotation, centers, usable = refit(source, target, valid)
    first, placed = 0, []
    for part in blocks:
        span = slice(first, first + len(part))
        placed.append(scale * np.einsum("tij,tvj->tvi", rotation[span], part - centers[span, :1]) + centers[span, 1:])
        first += len(part)
    return placed, usable


def bridged(boxes: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """[camera, T, 4]。身体を合わせられなかったコマの枠を、前後の枠から補間する。"""
    known, frames = np.flatnonzero(usable), np.arange(len(usable))
    return np.stack([np.stack([np.interp(frames, known, edge[known]) for edge in camera.T], 1) for camera in boxes])


def standard_scene(mirror: Path, calibration: CameraCalibration, starts: list[int]):
    """REFIT の身体の頂点（選手ごと）、共有校正で三角測量した関節と有効、cam0 の時刻に対する各カメラのコマ。"""
    (path,) = (mirror / SCENE).glob("*/scene.npz")
    with np.load(path) as file:
        scene = {key: file[key] for key in ("human_kp_2d", "human_kp_vis", "smpl_vertices_local", "smpl_global_orient", "smpl_betas")}
    players, views, count = scene["human_kp_2d"].shape[:3]
    frames = np.arange(count)
    time = np.stack([camera.clock.frame(starts[0] + frames) - start for camera, start in zip(calibration.cameras, starts, strict=True)])
    uv, seen = np.zeros((views, players, count, 17, 2)), np.zeros((views, players, count, 17), bool)
    for view, camera in enumerate(calibration.cameras):
        flat = (scene["human_kp_2d"][:, view] * np.array(SIZE)).reshape(-1, 2).astype(float)
        straight = camera.correction.lens.ideal(flat).reshape(players, count, 17, 2)
        good = (scene["human_kp_vis"][:, view] >= CONFIDENCE) & np.isfinite(straight).all(-1)
        low = np.clip(np.floor(time[view]).astype(int), 0, count - 2)
        share = (time[view] - low)[:, None, None]
        inside = (time[view] >= 0) & (time[view] <= count - 1)
        uv[view] = np.nan_to_num(straight[:, low] * (1 - share) + straight[:, low + 1] * share)
        seen[view] = good[:, low] & good[:, low + 1] & inside[:, None]
    lens_cameras = tuple(camera.correction.lens.pinhole for camera in calibration.cameras)
    solved = triangulate_points(uv, seen, lens_cameras, config=PointTriangulationConfig(JOINT_ERROR_PX, (-0.5, 4.0)))
    errors = [np.median(solved.reprojection_px[view][solved.valid & seen[view]]).round(2) for view in range(views)]
    print(REFIT, "三角測量できた関節", solved.valid.mean((1, 2)).round(3), "再投影誤差の中央値 px", errors)
    return scene, solved.positions.astype(float), solved.valid, time


def scene_vertices(scene: dict[str, np.ndarray], player: int, regressor: np.ndarray) -> Iterator[np.ndarray]:
    for first in range(0, scene["smpl_vertices_local"].shape[1], BATCH):
        part = (slice(player, player + 1), slice(first, first + BATCH))
        local = scene["smpl_vertices_local"][part]
        still = np.zeros(local.shape[:2], np.float32)
        yield smpl_vertices_to_court(local, scene["smpl_global_orient"][part], np.zeros((*still.shape, 3), np.float32), still, regressor)[0]


def outlines(vertices: list[np.ndarray] | Iterator[np.ndarray], calibration: CameraCalibration) -> np.ndarray:
    """[camera, T, 4]。cam0 の時刻のコマごとに、投影した頂点の外接枠。"""
    boxes = []
    for part in vertices:
        row = []
        for camera in calibration.cameras:
            uv, front = camera.correction.lens.project(part.reshape(-1, 3))
            if not front.all():
                raise ValueError(f"{camera.camera_id}: a vertex lies behind the camera")
            uv = uv.reshape(*part.shape[:2], 2)
            row.append(np.concatenate([uv.min(1), uv.max(1)], 1))
        boxes.append(np.stack(row))
    return np.concatenate(boxes, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--reconstruction", type=Path, required=True, help="#4891 の e028")
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip", choices=list(CLIPS), required=True)
    parser.add_argument("--refit", action="store_true", help="#4891 の身体を REFIT と同じ合わせ方で置き直す（比較用）")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    video, name = args.clip.split("/")
    folder = args.mirror / "data/tennis_multiview/matches" / MATCHES[video]
    calibration = CameraCalibration.from_document(json.loads((folder / "camera_calibration.json").read_text()))
    cameras = json.loads((folder / "clips" / name / "clip.json").read_text())["cameras"]
    count = CLIPS[args.clip]
    model, pelvis = body_model(args.checkpoints)
    smpl = SmplAssetPaths(**{key: args.checkpoints / source.checkpoint_path for key, source in SMPL_ASSET_SOURCES.items()})
    coco = torch.load(smpl.smpl_coco17_regressor, map_location="cpu", weights_only=False).numpy()
    on_cam0, measured, located = np.empty((2, 3, count, 4)), np.empty((2, count), bool), np.empty((2, count), bool)
    if args.clip == REFIT:
        scene, joints, valid, time = standard_scene(args.mirror, calibration, [camera["source_frame_start"] for camera in cameras])
        regressor = load_smpl_joint_regressor(smpl.smpl_neutral_joint_regressor)
        for player in range(2):
            placed, usable = refitted(scene_vertices(scene, player, regressor), coco, joints[player], valid[player])
            # 合わせられなかったコマの頂点は原点付近にあり、カメラの前にあるので投影はできる。枠は使わない。
            on_cam0[player] = bridged(outlines(placed, calibration), usable)
            measured[player] = located[player] = usable
    else:
        with np.load(args.reconstruction / f"teacher-v5/placed/{video}-{name}.npz") as file:
            placed_bodies = {key: file[key] for key in file.files}
        with np.load(args.reconstruction / f"meiji3-ball3d-v1/{video}-{name}.npz") as file:
            time = file["view_frame"][0]  # cam0 の各コマの時刻が、各カメラの何コマ目か
        measured, located = placed_bodies["valid"], placed_bodies["position_valid"]
        to_smpl = torch.load(smpl.smplx_to_smpl, map_location="cpu", weights_only=False).to_dense().numpy()
        for player in range(2):
            vertices = court_vertices(placed_bodies, player, model, pelvis)
            usable = np.ones(count, bool)
            if args.refit:
                vertices, usable = refitted(vertices, coco @ to_smpl, placed_bodies["joints"][player].astype(float), placed_bodies["joint_valid"][player])
                measured = np.stack([usable if p == player else measured[p] for p in range(2)])
            on_cam0[player] = bridged(outlines(vertices, calibration), usable)
    if time.shape != (3, count):
        raise ValueError(f"{args.clip}: {time.shape} frames")
    full = np.empty_like(on_cam0)
    for player, camera, edge in np.ndindex(2, 3, 4):
        full[player, camera, :, edge] = np.interp(np.arange(count), time[camera], on_cam0[player, camera, :, edge])
    clipped = full.copy()
    for camera, row in enumerate(cameras):
        left = row["letterbox"]["pad_x"] if row["letterbox"] else 0
        clipped[:, camera, :, 0::2] = clipped[:, camera, :, 0::2].clip(left, SIZE[0] - left)
        clipped[:, camera, :, 1::2] = clipped[:, camera, :, 1::2].clip(0, SIZE[1])
    nearest = [np.abs(time[camera][None] - np.arange(count)[:, None]).argmin(1) for camera in range(3)]
    np.savez_compressed(
        args.output / f"{video}+{name}.npz",
        full=full.astype(np.float32),
        boxes=clipped.astype(np.float32),
        measured=np.stack([measured[:, index] for index in nearest], 1),
        located=np.stack([located[:, index] for index in nearest], 1),
    )
    print(args.clip, "姿勢を測定", measured.mean(1).round(3), "位置を測定", located.mean(1).round(3))


if __name__ == "__main__":
    main()
