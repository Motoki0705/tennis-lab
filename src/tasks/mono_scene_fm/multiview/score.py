"""Score an existing scene model on the three-camera recordings.

The inputs are single-view, as for match_001. The teacher is a proposal. The model
saw none of these recordings, but the i935 ball detector was trained on video_002
and its epoch was selected on video_000. Report every recording by itself.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object

from ..configuration.flow import FlowConfig
from ..evaluation.body import Body
from ..evaluation.report import aggregate, evaluate
from ..features.inputs import Row
from ..features.paths import feature_directory
from ..models.feedback import clipped_ray_centres
from ..models.state import Scene, Statistics
from ..models.transformer import Velocity
from ..skeleton.store import Skeleton
from ..training.data import Example
from ..training.features import Stream
from ..web.data import feature_identity, same_backbone
from .ball2d import MeijiBalls
from .inputs import FEATURES, MeijiInputs
from .skeletons import MeijiSkeletons
from .teacher import MeijiTeacher

# The ball version of the model's training, and the same method on these videos.
BALLS = {None: "i935", "m001-ball-a1024dp-v1": "a1024"}
STANDING = 0.10  # metres: height of the ankle joint of a standing player


def load(cfg: FlowConfig, root: Path) -> tuple[list[Example], dict[str, Skeleton], Row]:
    """``root`` holds inputs, skeletons, teacher and balls-METHOD directories.

    The skeletons are returned for models without a pose input too: they give the
    2D feet for :func:`feet`.
    """
    (spec,) = cfg.features
    source = MeijiInputs(root / "inputs")
    directory = feature_directory(FEATURES)
    stream = Stream(
        source, directory, spec.model_copy(update=dict(version=FEATURES)), smoke=False
    )
    same_backbone(stream.identity, feature_identity(feature_directory(spec.version)))

    def digest(name: str) -> str:
        return str(file_sha256(root / name / "manifest.json"))

    # The skeletons also say which slots are occupied, for models without a pose input.
    poses = MeijiSkeletons(source, root / "skeletons", digest("skeletons"))
    teacher = MeijiTeacher(source, root / "teacher", digest("teacher"))
    identity: Row = dict(
        inputs_sha256=source.manifest_sha,
        skeletons_sha256=poses.sha256,
        undetected_sides=poses.undetected,
        teacher_sha256=teacher.sha256,
        teacher_status=teacher.status,
    )
    balls = None
    if cfg.ball_2d:
        name = f"balls-{BALLS[cfg.ball_version]}"
        balls = MeijiBalls(
            source, root / name, digest=digest(name), method=BALLS[cfg.ball_version]
        )
        identity.update(ball_method=BALLS[cfg.ball_version], ball_sha256=balls.digest)
    examples, skeletons = [], {}
    for row in source.rows:
        table = source.read(row)
        pose, slots = poses.read(row, table)
        examples.append(
            Example(
                row,
                table,
                teacher.read(row, table, slots),
                stream.verify(row, table).open(),
                pose=pose if cfg.skeleton else None,
                ball_2d=None if balls is None else balls.read(row, table),
                player_slots=slots,
            )
        )
        skeletons[examples[-1].name] = pose
    identity["features"] = stream.provenance()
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


def feet_report(
    examples: list[Example], skeletons: dict[str, Skeleton], body: Body, output: Path
) -> Row:
    """Secondary: seed 0 and the teacher at the teacher's valid times, per side."""
    rows: list[Row] = []
    for example in examples:
        with np.load(output / f"predictions/{example.name}.npz") as saved:
            drawn = body(Scene.from_arrays(dict(saved))).coco
        placed = body(example.target()).coco
        weight = example.teacher["player_weight"] > 0
        metrics: Row = {}
        for slot in np.flatnonzero(example.player_slots):
            for name, coco in (("", drawn), ("teacher_", placed)):
                side = f"{('near', 'far')[slot // 2]}_{name}"
                found = feet(
                    coco[:, slot, 15:],
                    weight[:, slot],
                    skeletons[example.name],
                    int(slot),
                )
                metrics.update({side + k: v for k, v in found.items()})
        rows.append(
            dict(
                clip=example.row["clip"],
                camera=example.row["camera"],
                metrics=metrics,
            )
        )
    return dict(
        overall=aggregate(rows)["mean"],
        by_camera={
            camera: aggregate([r for r in rows if r["camera"] == camera])["mean"]
            for camera in sorted({r["camera"] for r in rows})
        },
        by_recording={k: v["mean"] for k, v in by_recording(rows).items()},
        examples=rows,
    )


def by_recording(rows: list[Row]) -> Row:
    groups: dict[str, list[Row]] = {}
    for row in rows:
        groups.setdefault(row["clip"].split("-")[0], []).append(row)
    return {name: aggregate(group) for name, group in groups.items()}


def evaluate_meiji(
    model: Velocity, stats: Statistics, root: Path, body: Body, output: Path
) -> Row:
    examples, skeletons, identity = load(model.cfg, root)
    report = evaluate(model, stats, examples, body, output, development=True)
    rows = json_object((output / "seed0.json").read_bytes(), "seed0")["examples"]
    return dict(
        **report,
        dataset=identity,
        by_recording=by_recording(rows),
        feet=feet_report(examples, skeletons, body, output),
    )
