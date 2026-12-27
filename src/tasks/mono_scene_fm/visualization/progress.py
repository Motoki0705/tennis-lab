"""Aligned input, teacher and seed-0 court movies for the development page (CPU)."""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable, Iterable
from pathlib import Path

import cv2
import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json
from src.utils.schema.court import (
    COURT_SKELETON,
    STANDARD_COURT_CONFIG,
    court_keypoints_3d,
)
from src.utils.schema.player import COCO17_SKELETON
from src.utils.video.writer import VideoWriter

from ..configuration.experiments import experiments
from ..evaluation.body import Body, Motion
from ..evaluation.metrics import correspondence
from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..features.store import example_key
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import Arrays
from ..models.state import Scene
from ..skeleton.store import MANIFEST_SHA, Skeleton, SkeletonStore
from ..training.data import read_teacher
from .replay import INK, PRED, TRUTH, Project, draw

WIDTH, HEIGHT = 576, 336
LIMIT = 2_000_000


def viewpoint(view: str, camera: PinholeCamera) -> Project:
    # Draw at 2x to retain thin bones and boundary lines after compression.
    def side(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        uv = np.stack(
            (WIDTH + 32 * x[..., 1], 410 + 11 * x[..., 0] - 30 * x[..., 2]), -1
        )
        return uv, np.ones(x.shape[:-1], dtype=bool)

    def near(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        uv, front = camera.project(x)
        return (uv + 0.5) * (2 * WIDTH / 768) - 0.5, front

    return {"side": side, "camera": near}[view]


def field(project: Project) -> np.ndarray:
    image: np.ndarray = np.full((HEIGHT * 2, WIDTH * 2, 3), INK, dtype=np.uint8)
    xy, visible = project(court_keypoints_3d(STANDARD_COURT_CONFIG).numpy())
    points = np.rint(xy.clip(-1e6, 1e6)).astype(np.int32)
    corners = [0, 1, 3, 2]
    if visible[corners].all():
        cv2.fillConvexPoly(image, points[corners], (30, 62, 83), lineType=cv2.LINE_AA)
    for a, b in COURT_SKELETON:
        if visible[a] and visible[b]:
            cv2.line(
                image,
                tuple(points[a]),
                tuple(points[b]),
                (145, 180, 199),
                2,
                cv2.LINE_AA,
            )
    return image


def encode(path: Path, frames: Callable[[], Iterable[np.ndarray]], count: int) -> Row:
    for quality in (21, 26, 31, 36, 42, 48, 51):
        n = 0
        with VideoWriter(path, fps=30, crf=quality) as writer:
            for img in frames():
                writer.write_frame(
                    cv2.resize(img, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                )
                n += 1
        if not n or n != count:
            raise ValueError("Progress video frame count mismatch")
        if path.stat().st_size <= LIMIT:
            return dict(
                file=path.name,
                frames=n,
                bytes=path.stat().st_size,
                crf=quality,
                sha256=file_sha256(path),
            )
    raise ValueError(f"Video exceeds {LIMIT} bytes even at maximum CRF")


def overlay(rgb: np.ndarray, pose: Skeleton) -> Iterable[np.ndarray]:
    colors = ((255, 223, 65), (63, 255, 187), (255, 127, 203), (78, 204, 255))
    for image, joints in zip(rgb, pose.joints.cpu().numpy(), strict=True):
        canvas = image.copy()
        for color, player in zip(colors, joints, strict=True):
            points = np.rint(player[:, :2]).astype(np.int32)
            valid = player[:, 3] > 0
            for a, b in COCO17_SKELETON:
                if valid[a] and valid[b]:
                    cv2.line(
                        canvas, tuple(points[a]), tuple(points[b]), INK, 4, cv2.LINE_AA
                    )
                    cv2.line(
                        canvas,
                        tuple(points[a]),
                        tuple(points[b]),
                        color,
                        2,
                        cv2.LINE_AA,
                    )
            for point in points[valid]:
                cv2.circle(canvas, tuple(point), 2, color, -1, cv2.LINE_AA)
        yield canvas


def render(
    directory: Path,
    view: str,
    camera: PinholeCamera,
    rgb: np.ndarray,
    teacher: Arrays,
    truth: Motion,
    runs: Iterable[tuple[str, Motion]],
    pose: Skeleton | None = None,
) -> Row:
    valid = teacher["player_smpl_valid"]
    active = teacher["ball_weight"].astype(bool)
    frames = len(valid)
    if rgb.shape != (frames, 448, 768, 3) or len(truth.pelvis) != frames:
        raise ValueError("Expected aligned RGB and teacher frames")
    project = viewpoint(view, camera)
    base = field(project)

    def movie(name: str, motion: Motion) -> Row:
        def images() -> Iterable[np.ndarray]:
            for k in range(frames):
                image = base.copy()
                draw(
                    image,
                    motion,
                    k,
                    project,
                    TRUTH,
                    valid,
                    active,
                    far_color=PRED,
                    ball_color=(255, 240, 67),
                )
                yield image

        return encode(directory / f"{name}.mp4", images, frames)

    videos = dict(
        input=encode(directory / "input.mp4", lambda: iter(rgb), frames),
        teacher=movie("teacher", truth),
    )
    if pose is not None:
        videos["input_skeleton"] = encode(
            directory / "input_skeleton.mp4", lambda: overlay(rgb, pose), frames
        )
    for name, motion in runs:
        if (
            name in videos
            or not re.fullmatch("[a-zA-Z0-9_-]+", name)
            or len(motion.pelvis) != frames
        ):
            raise ValueError("Expected distinct run names and aligned clips")
        order, _ = correspondence(motion.pelvis, truth.pelvis, valid)
        videos[name] = movie(name, motion.ordered(order))
    return dict(view=view, width=WIDTH, height=HEIGHT, fps=30, videos=videos)


def export(
    source: VideoInputs,
    teacher: Path,
    ckpt: Path,
    output: Path,
    names: list[str],
    view: str,
    runs: list[Path],
    *,
    npz_only: bool = False,
    skeleton_dir: Path | None = None,
) -> None:
    teacher = teacher.resolve(strict=True)
    labels = json_object((teacher / "manifest.json").read_bytes(), "teacher")
    if (
        labels["inputs_sha256"] != INPUT_SHA
        or labels["status"] != "reviewed"
        or labels["test_only"] is not False
    ):
        raise ValueError("Expected reviewed teacher")
    rows = {example_key(r): r for r in source.rows if r["split"] == "val"}
    records = {example_key(r): r for r in labels["examples"]}
    if not names or not set(names) <= rows.keys() or len(set(names)) != len(names):
        raise ValueError("Select distinct validation examples")
    body, digests = Body.load(ckpt, torch.device("cpu"))
    targets = file_sha256(teacher / "manifest.json")
    summaries: list[tuple[Path, str, str | None]] = []
    pose_runs = []
    configs = experiments()
    for root in runs:
        if npz_only:
            if root.name in configs and configs[root.name].skeleton:
                pose_runs.append(root.name)
            summaries.append((root, root.name, None))
            continue
        doc = json_object((root / "summary.json").read_bytes(), "evaluation")
        if (
            doc["stage"] != "evaluate"
            or doc["dataset"]["inputs_sha256"] != INPUT_SHA
            or doc["dataset"]["teacher_sha256"] != targets
            or doc["body_sha256"] != digests
        ):
            raise ValueError("Mismatched evaluation assets, input or teacher")
        if doc["dataset"].get("skeleton_sha256") is not None:
            if doc["dataset"]["skeleton_sha256"] != MANIFEST_SHA:
                raise ValueError("Wrong skeleton version")
            pose_runs.append(doc["experiment"])
        summaries.append((root / "predictions", doc["experiment"], doc["source_run"]))
    store = SkeletonStore(source, skeleton_dir) if pose_runs else None

    def predictions(name: str, truth: Scene) -> Iterable[tuple[str, Motion]]:
        for root, key, _ in summaries:
            with np.load(root / f"{name}.npz", allow_pickle=False) as data:
                if any(
                    data[k].shape != v.shape or not np.isfinite(data[k]).all()
                    for k, v in truth.arrays().items()
                ):
                    raise ValueError("Unexpected seed-0 scene shape or values")
                yield key, body(Scene.from_arrays(dict(data)))

    for name in names:
        row = rows[name]
        table = source.read(row)
        t = read_teacher(teacher, records[name], row, table)
        truth = Scene.from_arrays(t)
        camera = PinholeCamera(row["camera"], table["K"], table["R"], table["t"])
        with publish(output / view / name) as directory:
            result = render(
                directory,
                view,
                camera,
                source.decode(row, table),
                t,
                body(truth),
                predictions(name, truth),
                pose=store.read(row, table) if store is not None else None,
            )
            save_json(
                dict(
                    **result,
                    example=name,
                    seed=0,
                    **(
                        dict(skeleton_runs=pose_runs, skeleton_sha256=MANIFEST_SHA)
                        if pose_runs
                        else {}
                    ),
                    source_runs={key: run for _, key, run in summaries},
                ),
                directory / "manifest.json",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--skeleton-dir", type=Path)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--view", choices=["side", "camera"], required=True)
    parser.add_argument("--example", action="append", required=True)
    parser.add_argument(
        "--npz-only",
        action="store_true",
        help="Pass one RUN_NAME directory of seed-0 NPZ files per run, without summary metadata",
    )
    parser.add_argument("evaluations", nargs="+", type=Path)
    a = parser.parse_args()
    export(
        VideoInputs(a.data),
        a.teacher,
        a.ckpt,
        a.output,
        a.example,
        a.view,
        a.evaluations,
        npz_only=a.npz_only,
        skeleton_dir=a.skeleton_dir,
    )


if __name__ == "__main__":
    main()
