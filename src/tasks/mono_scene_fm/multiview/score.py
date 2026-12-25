"""Score a scene model on the three-camera recordings.

The inputs are single-view, as for match_001. The teacher is a proposal. A model with
``meiji_version`` was trained on two of the recordings, so every table is also split
into the training and the validation recordings. The i935 ball detector was trained on
video_002 and its epoch was selected on video_000.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import json_object

from ..configuration.flow import FlowConfig
from ..evaluation.body import Body
from ..evaluation.report import aggregate, evaluate
from ..features.inputs import Row
from ..models.feedback import clipped_ray_centres
from ..models.state import Scene, Statistics
from ..models.transformer import Velocity
from ..skeleton.store import Skeleton
from ..training.data import Example
from .data import recordings, use_of, verify_meiji

STANDING = 0.10  # metres: height of the ankle joint of a standing player


def load(cfg: FlowConfig, root: Path) -> tuple[list[Example], dict[str, Skeleton], Row]:
    """Every clip, in the order of the inputs, whichever recordings trained the model.

    The skeletons are returned for models without a pose input too: they give the
    2D feet for :func:`feet`.
    """
    data = verify_meiji(cfg, root).open()
    examples, skeletons = [], {}
    for example in sorted([*data.train, *data.val], key=lambda e: e.name):
        assert example.pose is not None
        skeletons[example.name] = example.pose
        examples.append(example if cfg.skeleton else replace(example, pose=None))
    identity = dict(data.identity)
    if cfg.ball_ray:
        identity["ball_ray_centres"] = clipped_ray_centres(
            {name: pose.camera for name, pose in skeletons.items()}
        )
    return examples, skeletons, identity


def on_floor(pixels: np.ndarray, camera: np.ndarray) -> np.ndarray:
    """Court x, y where the rays of 768x448 pixels cross the ankle height."""
    k, r, t = np.split(camera, (3, 6), axis=1)
    rays = np.concatenate((pixels, np.ones_like(pixels[..., :1])), -1)
    rays = rays @ np.linalg.inv(k).T @ r
    centre = -r.T @ t[:, 0]
    with np.errstate(divide="ignore"):
        scale = (STANDING - centre[2]) / rays[..., 2]
    points = centre[:2] + scale[..., None] * rays[..., :2]
    found: np.ndarray = np.where((scale > 0)[..., None], points, np.nan)
    return found


def feet(ankles: np.ndarray, valid: np.ndarray, pose: Skeleton, slot: int) -> Row:
    """``ankles`` [F,2,3] of one player. The 2D reference is no teacher: it is right
    only while the player stands. A sunk body can match every projection."""
    low = ankles[valid, :, 2].min(1)
    seen = pose.joints[:, slot, 15:].double().numpy()
    middle = on_floor(seen[..., :2], pose.camera.double().numpy()).mean(1)
    gap = np.linalg.norm(ankles[..., :2].mean(1) - middle, axis=-1)
    gap = gap[valid & (seen[..., 3] > 0).all(1) & np.isfinite(gap)]
    return dict(
        ankle_height_m=float(np.median(low)) if low.size else None,
        below_floor=float((low < 0).mean()) if low.size else None,
        floor_gap_m=float(np.median(gap)) if gap.size else None,
    )


def sides_report(
    examples: list[Example], skeletons: dict[str, Skeleton], body: Body, output: Path
) -> Row:
    """Seed 0 at the teacher's valid times, for the near and the far player apart.

    The errors are those of ``evaluation/metrics.py``. The feet of the teacher stand
    beside those of the model.
    """
    rows: list[Row] = []
    for example in examples:
        with np.load(output / f"predictions/{example.name}.npz") as saved:
            drawn = body(Scene.from_arrays(dict(saved)))
        placed = body(example.target())
        weight = example.teacher["player_weight"] > 0
        metrics: Row = {}
        for slot in np.flatnonzero(example.player_slots):
            side, use = ("near", "far")[slot // 2], weight[:, slot]
            offset, pose = (
                np.linalg.norm(p[use, slot] - t[use, slot], axis=-1)
                for p, t in (
                    (drawn.pelvis, placed.pelvis),
                    (drawn.relative, placed.relative),
                )
            )
            metrics[f"{side}_pelvis_m"] = float(offset.mean()) if use.any() else None
            metrics[f"{side}_mpjpe_mm"] = (
                float(pose.mean() * 1000) if use.any() else None
            )
            for name, motion in (("", drawn), ("teacher_", placed)):
                found = feet(
                    motion.coco[:, slot, 15:], use, skeletons[example.name], int(slot)
                )
                metrics.update({f"{side}_{name}{k}": v for k, v in found.items()})
        rows.append(
            dict(
                clip=example.row["clip"],
                camera=example.row["camera"],
                metrics=metrics,
            )
        )
    return dict(**tables(rows), examples=rows)


def tables(rows: list[Row]) -> Row:
    """Means over clips: all of them, by camera, by recording and by their use."""

    def mean(group: list[Row]) -> Row:
        found: Row = aggregate(group)["mean"]
        return found

    def cameras(group: list[Row]) -> Row:
        names = sorted({r["camera"] for r in group})
        return {c: mean([r for r in group if r["camera"] == c]) for c in names}

    by_use = {}
    for use in ("train", "val"):
        group = [r for r in rows if use_of(r["clip"]) == use]
        if group:
            by_use[use] = dict(
                recordings=recordings(use), mean=mean(group), by_camera=cameras(group)
            )
    return dict(
        overall=mean(rows),
        by_camera=cameras(rows),
        by_recording={k: v["mean"] for k, v in by_recording(rows).items()},
        by_use=by_use,
    )


def by_recording(rows: list[Row]) -> Row:
    groups: dict[str, list[Row]] = {}
    for row in rows:
        groups.setdefault(row["clip"].split("-")[0], []).append(row)
    return {name: aggregate(group) for name, group in groups.items()}


def evaluate_meiji(
    model: Velocity, stats: Statistics, root: Path, body: Body, output: Path
) -> Row:
    """``by_use`` separates the recordings for training from those for validation.

    Means over both are left out for a model that was trained on some of them.
    """
    examples, skeletons, identity = load(model.cfg, root)
    report = evaluate(model, stats, examples, body, output, development=True)

    def rows(name: str) -> list[Row]:
        doc = json_object((output / f"{name}.json").read_bytes(), name)
        found: list[Row] = doc["examples"]
        return found

    drawn = rows("seed0")
    by_use = tables(drawn)["by_use"]
    for use, table in tables(rows("constant"))["by_use"].items():
        by_use[use]["constant"] = table["mean"]
    sides = sides_report(examples, skeletons, body, output)
    trained = model.cfg.meiji_version is not None
    if trained:
        for key in ("seed0", "constant"):
            del report[key]
        for key in ("overall", "by_camera"):
            del sides[key]
    return dict(
        **report,
        dataset=identity,
        trained_on=recordings("train") if trained else [],
        by_use=by_use,
        by_recording=by_recording(drawn),
        sides=sides,
    )
