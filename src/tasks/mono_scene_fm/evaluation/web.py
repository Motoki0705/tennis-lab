"""E026 projection scores at hidden 2D detections. Not a 3D accuracy.

The version hides every fifth half second of the source time. Generation never
sees those joints and ball points. The video stays visible. Views of one source
video are averaged first, so the few videos have equal weight.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import json_object
from src.utils.io import save_json

from ..features.inputs import Row
from ..inference.euler import generate
from ..models.feedback import clipped_ray_centres, clipped_ray_points
from ..models.state import Scene, Statistics
from ..models.transformer import Velocity
from ..skeleton.store import Skeleton
from ..training.occlusion import Hidden, hide
from ..training.web_2d import WebExample
from ..web.data import VerifiedWeb

HIPS, KNEES, ANKLES = slice(6, 8), slice(8, 10), slice(10, 12)  # of COCO 5..16
GROUPS = ("limbs", "near_limbs", "far_limbs", "ball")


def visible_only(sample: WebExample, hidden: Tensor) -> tuple[Skeleton, Tensor]:
    """The fixed hidden times of the Web version cover all players and the ball."""
    times = Hidden(hidden[:, None].expand(-1, 4), hidden)
    return hide(sample.pose, sample.ball_2d, times)


def reprojection(xyz: Tensor, points: Tensor, camera: Tensor) -> Row:
    """Euclidean error in 768x448 pixels at the valid points of one group."""
    valid = points[..., 3] > 0
    k, r, t = camera.double().split((3, 3, 1), -1)
    view = xyz.double()[valid] @ r.T + t.T
    front = view[:, 2] > 0
    pixels = view[front] @ k.T
    error = torch.linalg.vector_norm(
        pixels[:, :2] / pixels[:, 2:] - points[valid][front][:, :2].double(), dim=-1
    )
    count = int(valid.sum())
    return dict(
        points=count,
        behind=count - int(front.sum()),
        error_px=float(error.mean()) if len(error) else None,
    )


def scores(limbs: Tensor, scene: Scene, sample: WebExample, times: Tensor) -> Row:
    joints, camera = sample.pose.joints[times][:, :, 5:], sample.pose.camera
    xyz = limbs[times]
    # Slots 0 and 1 are the near side of every calibrated Web camera.
    return dict(
        limbs=reprojection(xyz, joints, camera),
        near_limbs=reprojection(xyz[:, :2], joints[:, :2], camera),
        far_limbs=reprojection(xyz[:, 2:], joints[:, 2:], camera),
        ball=reprojection(scene.ball[times], sample.ball_2d[times], camera),
    )


def monitors(limbs: Tensor, scene: Scene, sample: WebExample) -> Row:
    """Signs of a degenerate depth or size that a projection cannot show."""
    slots = torch.tensor(sample.player_slots)
    body = limbs[:, slots]
    thigh = torch.linalg.vector_norm(body[:, :, HIPS] - body[:, :, KNEES], dim=-1)
    shin = torch.linalg.vector_norm(body[:, :, KNEES] - body[:, :, ANKLES], dim=-1)

    def speed(xyz: Tensor) -> float:
        step = torch.linalg.vector_norm(xyz.diff(dim=0), dim=-1) * 30
        return float(step.flatten().double().quantile(0.95))

    return dict(
        ankle_below_ground=float((body[:, :, ANKLES, 2] < 0).float().mean()),
        scale=scene.static[slots, 10].tolist(),
        leg_length_m=(thigh + shin).mean((0, 2)).tolist(),
        pelvis_speed_p95=speed(scene.players[:, slots, :3]),
        ball_speed_p95=speed(scene.ball),
    )


def mean(values: list[float | None]) -> float | None:
    found = [v for v in values if v is not None]
    return float(np.mean(found)) if found else None


def aggregate(rows: list[Row]) -> Row:
    """Points, then clips, then source videos."""
    by_video: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        by_video[row["video"]].append(row)
    result: Row = {}
    for part in ("hidden", "visible"):
        result[part] = {}
        for group in GROUPS:
            items = [r[part][group] for r in rows]
            videos = {
                video: mean([r[part][group]["error_px"] for r in clips])
                for video, clips in by_video.items()
            }
            points = sum(i["points"] for i in items)
            result[part][group] = dict(
                mean_px=mean(list(videos.values())),
                videos=videos,
                clips=sum(i["points"] > 0 for i in items),
                points=points,
                behind_rate=sum(i["behind"] for i in items) / points
                if points
                else None,
            )
    return result


def evaluate_web(
    model: Velocity, stats: Statistics, data: VerifiedWeb, output: Path
) -> Row:
    if (
        model.fk is None
        or model.weight_source != model.cfg.generation_weights
        or any(c.row["split"] != "val" for c in data.clips)
    ):
        raise ValueError("Expected Web val, limb FK and the configured weights")
    device = next(model.parameters()).device
    directory = output / "web_predictions"
    directory.mkdir()
    keys = list(dict.fromkeys(c.row["video_key"] for c in data.clips))
    rows = []
    samples = data.open()
    for clip, sample in zip(data.clips, samples, strict=True):
        hidden = torch.from_numpy(clip.table["hidden"])
        pose, ball = visible_only(sample, hidden)
        scene = generate(
            model,
            stats,
            sample.features,
            sample.frames,
            seed=0,
            pose=pose,
            ball_2d=ball,
            player_slots=sample.player_slots,
        )
        with torch.no_grad():
            limbs = model.fk(scene.to(device)).cpu()
        np.savez_compressed(directory / f"{sample.name}.npz", **scene.arrays())
        rows.append(
            dict(
                clip=sample.name,
                video=f"video_{keys.index(clip.row['video_key'])}",
                frames=sample.frames,
                players=clip.row["players"],
                hidden=scores(limbs, scene, sample, hidden),
                visible=scores(limbs, scene, sample, ~hidden),
                monitors=monitors(limbs, scene, sample),
            )
        )
    result = dict(
        development_only=True,
        secondary_only=True,  # E026: never an adoption criterion.
        web_manifest_sha256=data.source.manifest_sha,
        features=data.features,
        scores=aggregate(rows),
    )
    if model.cfg.ball_ray_origin == "closest":
        result["ball_ray_points"] = clipped_ray_points(
            {s.name: (s.pose.camera, s.ball_2d) for s in samples}
        )
    elif model.cfg.ball_ray:
        result["ball_ray_centres"] = clipped_ray_centres(
            {s.name: s.pose.camera for s in samples}
        )
    save_json(dict(result, examples=rows), output / "web_val.json")
    return result


def compare_web(directories: list[Path]) -> Row:
    """Differences per source video. Three videos do not support an interval."""
    runs: dict[str, Row] = {}
    reference = None
    for directory in directories:
        doc = json_object((directory / "web_val.json").read_bytes(), "web_val")
        signature = (
            doc["web_manifest_sha256"],
            doc["features"],
            [(r["clip"], r["frames"]) for r in doc["examples"]],
        )
        if reference is not None and signature != reference:
            raise ValueError("Mismatched Web val inputs")
        reference = signature
        runs[directory.name] = doc["scores"]
    comparisons: Row = {}
    for a, b in combinations(sorted(runs), 2):
        pair: Row = {}
        comparisons[f"{a} minus {b}"] = pair
        for part in ("hidden", "visible"):
            pair[part] = {}
            for group in GROUPS:
                left, right = (runs[n][part][group]["videos"] for n in (a, b))
                delta = {
                    v: None
                    if left[v] is None or right[v] is None
                    else left[v] - right[v]
                    for v in left
                }
                values = list(delta.values())
                # A video without points must not change the population silently.
                pair[part][group] = dict(
                    videos=delta, mean_px=None if None in values else mean(values)
                )
    return dict(development_only=True, secondary_only=True, comparisons=comparisons)
