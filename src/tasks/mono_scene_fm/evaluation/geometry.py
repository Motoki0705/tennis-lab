"""E009 CPU control: backproject monocular ankles onto the court, compare with seed 0."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import json_object
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

from ..features.inputs import Row, VideoInputs
from ..skeleton.store import Skeleton
from ..training.data import Dataset, Example, load_dataset
from .compare import BOOTSTRAP_SEED, REPLICATES, paired
from .metrics import acceleration, avg, correspondence, distance, reprojection
from .report import aggregate


def on_ball_ray(
    camera: PinholeCamera, points: np.ndarray, prediction: np.ndarray
) -> np.ndarray:
    """Closest point on each measured forward ray. Leave all misses unchanged."""
    if points.shape != (len(prediction), 4) or prediction.shape != (len(points), 3):
        raise ValueError("Ball timeline mismatch")
    valid = points[:, 3] > 0
    uv1 = np.column_stack((points[valid, :2], np.ones(valid.sum())))
    rays = np.linalg.solve(camera.intrinsic, uv1.T).T @ camera.rotation
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    along = ((prediction[valid] - camera.center) * rays).sum(1, keepdims=True)
    result: np.ndarray = prediction.astype(np.float64)
    result[valid] = camera.center + rays * along.clip(min=0)
    return result


def ankle_xy(points: np.ndarray, valid: np.ndarray) -> np.ndarray:
    xy = np.where(valid[..., None], points[..., :2], 0.0)
    center: np.ndarray = xy.sum(-2) / valid.sum(-1, keepdims=True).clip(min=1)
    return center


def train_offset(train: list[Example]) -> np.ndarray:
    """One mean XY residual per visible player-time, height over all valid pelves."""
    residuals, heights = [], []
    for e in train:
        if e.row["split"] != "train":
            raise ValueError("Offsets require train teachers only")
        t = e.teacher
        pelvis, valid = t["player_position"], t["player_smpl_valid"]
        visible = t["player_kp_3d_vis"][:, :, 15:]
        center = ankle_xy(t["player_kp_3d"][:, :, 15:], visible)
        residuals.append((pelvis[..., :2] - center)[valid & visible.any(-1)])
        heights.append(pelvis[..., 2][valid])
    xy, z = np.concatenate(residuals), np.concatenate(heights)
    if not len(xy):
        raise ValueError("No valid training ankles")
    offset: np.ndarray = np.append(
        xy.mean(axis=0, dtype=np.float64), z.mean(dtype=np.float64)
    )
    return offset


def estimate(pose: Skeleton, offset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inference uses only the camera-local skeleton, calibration and three constants."""
    ankles = pose.joints.numpy()[:, :, 15:]
    c = pose.camera.numpy().astype(np.float64)
    camera = PinholeCamera("mono", c[:, :3], c[:, 3:6], c[:, 6])
    feet, front = camera.backproject_to_plane(ankles[..., :2])
    valid = front & ankles[..., 3].astype(bool)
    seen = valid.any(-1)
    xy = ankle_xy(feet, valid)
    time = np.arange(len(xy))
    for slot in range(4):
        keep = seen[:, slot]
        if not keep.any():
            raise ValueError(f"No usable ankle in slot {slot + 1}")
        for axis in (0, 1):
            xy[:, slot, axis] = np.interp(time, time[keep], xy[keep, slot, axis])
    pelvis = np.broadcast_to(offset, (*seen.shape, 3)).astype(np.float64)
    pelvis[..., :2] += xy
    return pelvis, seen


def masks(valid: np.ndarray, seen: np.ndarray) -> Iterator[tuple[str, np.ndarray]]:
    """All methods share the geometry observation mask in matched teacher order."""
    near = np.arange(4) < 2
    for side, keep in (("all", valid), ("near", valid & near), ("far", valid & ~near)):
        yield f"{side}/all", keep
        yield f"{side}/observed", keep & seen
        yield f"{side}/interpolated", keep & ~seen


def evaluate(
    val: list[Example], offset: np.ndarray, runs: dict[str, dict[str, np.ndarray]]
) -> Row:
    """Score the baseline and seed-0 predictions aligned by read_run."""
    rows: dict[str, dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
    counts: Counter[str] = Counter()
    worst: Row = {}
    for e in val:
        if e.row["split"] != "val" or e.pose is None:
            raise ValueError("Expected validation skeletons")
        raw, seen = estimate(e.pose, offset)
        t = e.teacher
        truth, valid = t["player_position"], t["player_smpl_valid"]
        order, _ = correspondence(raw, truth, valid)
        geometry, seen = raw[:, order], seen[:, order]
        errors = distance(geometry, truth)
        both = valid & t["player_kp_3d_vis"][:, :, 15:].all(-1)
        high = both & (t["player_kp_3d"][:, :, 15:, 2] > 0.2).all(-1)
        large = valid & (errors > 2.0)
        counts.update(
            valid=int(valid.sum()),
            interpolated=int((valid & ~seen).sum()),
            both_visible=int(both.sum()),
            both_above_20cm=int(high.sum()),
            over_2m=int(large.sum()),
            high_over_2m=int((large & high).sum()),
        )
        if valid.any() and errors[valid].max() > worst.get("error_m", -1):
            f, s = np.unravel_index(np.where(valid, errors, -1).argmax(), valid.shape)
            worst = dict(
                example=e.name,
                tick=int(f),
                slot=int(s + 1),
                interpolated=not seen[f, s],
                error_m=float(errors[f, s]),
            )
        predictions = {
            "geometry": geometry,
            **{name: run[e.name] for name, run in runs.items()},
        }
        camera = e.camera()
        for key, use in masks(valid, seen):
            for name, p in predictions.items():
                px = reprojection(camera, p, truth, use, "pelvis")
                accel = acceleration(p, truth, use, "pelvis")
                scores = dict(
                    pelvis_m=avg(distance(p, truth)[use]),
                    pelvis_px=px["pelvis_px"],
                    pelvis_accel_mm=accel["pelvis_accel_mm"],
                )
                rows[key][name].append(dict(clip=e.row["clip"], metrics=scores))
    groups = {}
    for key, by_run in rows.items():
        reports = {name: aggregate(values) for name, values in by_run.items()}
        for name, report in reports.items():
            if name != "e009k":
                report["minus_k"] = paired(report["clips"], reports["e009k"]["clips"])
        groups[key] = reports
    return dict(
        offset_m=offset.tolist(),
        counts=dict(counts),
        worst=worst,
        groups=groups,
        replicates=REPLICATES,
        seed=BOOTSTRAP_SEED,
    )


def read_run(
    data: Dataset, name: str, root: Path, *, ball: bool = False
) -> dict[str, np.ndarray]:
    summary = json_object((root / "summary.json").read_bytes(), name)
    keys = ["inputs_sha256", "teacher_sha256"]
    if name != "e003c":
        keys.append("skeleton_sha256")
    if ball and name.startswith("e012"):
        keys.append("ball_sha256")
    if (
        summary["experiment"] != name
        or not summary["result"]["development_only"]
        or summary["generation_weights"] != "ema"
        or any(summary["dataset"][k] != data.identity[k] for k in keys)
    ):
        raise ValueError(f"Incompatible evaluation for {name}")
    report = json_object((root / "seed0.json").read_bytes(), name)
    field = "ball_m" if ball else "pelvis_m"
    expected = {
        (r["clip"], r["camera"]): r["metrics"][field] for r in report["examples"]
    }
    run = {}
    for e in data.val:
        with np.load(
            root / "predictions" / f"{e.name}.npz", allow_pickle=False
        ) as scene:
            p = scene["ball_3d" if ball else "player_position"]
        t = e.teacher
        if ball:
            valid, truth = t["ball_weight"] > 0, t["ball_3d"]
        else:
            valid, truth = t["player_smpl_valid"], t["player_position"]
        if p.shape != truth.shape or not np.isfinite(p).all():
            raise ValueError(f"Invalid {name} prediction for {e.name}")
        if ball:
            aligned = p
        else:
            order, _ = correspondence(p, truth, valid)
            aligned = p[:, order]
        err = avg(distance(aligned, truth)[valid])
        if err is None or not np.isclose(err, expected[e.row["clip"], e.row["camera"]]):
            raise ValueError(f"Prediction disagrees with seed 0 for {name} {e.name}")
        run[e.name] = aligned
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    names = ("e003c", "e009i", "e009k")
    for name in names:
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    source = VideoInputs(args.data)
    data = load_dataset(
        source, (), source.inputs.parent / "teacher", smoke=False, skeleton=True
    )
    runs = {name: read_run(data, name, getattr(args, name)) for name in names}
    save_json(
        dict(
            dataset=data.identity, **evaluate(data.val, train_offset(data.train), runs)
        ),
        args.output,
    )
