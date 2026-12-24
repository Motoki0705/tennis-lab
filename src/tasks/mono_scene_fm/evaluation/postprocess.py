"""Score saved val predictions before and after fixed post2, on CPU."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

from ..ball.audit import TEACHER
from ..ball.store import DP_VERSION, BallStore
from ..ball.store import MANIFEST_SHA as BALL_SHA
from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..generate_dataset.dataset import publish
from ..models.state import Scene
from ..postprocess import Post2
from ..postprocess.ankles import WEIGHTS_SHA
from ..skeleton.store import MANIFEST_SHA as SKELETON_SHA
from ..skeleton.store import SkeletonStore
from ..training.data import Example, read_teacher
from .compare import BOOTSTRAP_SEED, REPLICATES, paired
from .metrics import PRIMARY, score
from .report import stratified


def load_prediction(path: Path, frames: int) -> Scene:
    shapes = dict(
        ball_3d=(frames, 3),
        player_position=(frames, 4, 3),
        root_6d=(frames, 4, 6),
        body_6d=(frames, 4, 21, 6),
        smpl_betas=(4, 10),
        scale=(4,),
    )
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != shapes.keys():
            raise ValueError(f"{path.name}: expected six prediction fields")
        arrays = dict(data)
    if any(
        v.shape != shapes[k] or v.dtype != np.float32 or not np.isfinite(v).all()
        for k, v in arrays.items()
    ):
        raise ValueError(f"{path.name}: invalid prediction timeline, dtype or values")
    return Scene.from_arrays(arrays)


def score_view(
    row: Row,
    source: VideoInputs,
    poses: SkeletonStore,
    balls: BallStore,
    post: Post2,
    prediction: Path,
    destination: Path,
    record: Row,
) -> tuple[Row, Row]:
    if row["split"] != "val":
        raise ValueError("Post2 scoring requires validation views")
    table = source.read(row)
    camera = PinholeCamera(row["camera"], table["K"], table["R"], table["t"])
    detector = balls.read(row, table)
    raw = load_prediction(prediction, row["frames"])
    refined, motion = post(raw, camera, poses.read(row, table), detector.numpy())
    np.savez(destination, **refined.arrays())

    # The teacher is read only after both predictions have been fixed.
    teacher = read_teacher(source.inputs.parent / "teacher", record, row, table)
    e = Example(row, table, teacher, (), ball_2d=detector)
    target = post.body(e.target())
    return (
        score(e, target, post.body(raw), development=True),
        score(e, target, motion, development=True),
    )


def summarize(
    directory: Path,
    raw: list[Row],
    refined: list[Row],
    body_sha: Row,
    hashes: Row,
    *,
    anchor: bool = True,
    ball_sha: str = BALL_SHA,
) -> Row:
    before, after = stratified(raw), stratified(refined)
    save_json(dict(development_only=True, **before), directory / "before.json")
    save_json(dict(development_only=True, **after), directory / "seed0.json")
    result = dict(
        stage="post2" if anchor else "post2_no_anchor",
        development_only=True,
        inputs_sha256=INPUT_SHA,
        teacher_sha256=TEACHER,
        skeleton_sha256=SKELETON_SHA,
        ball_sha256=ball_sha,
        weights_sha256=WEIGHTS_SHA,
        body_sha256=body_sha,
        predictions_sha256=hashes,
        before=before["overall"]["mean"],
        after=after["overall"]["mean"],
        post2_minus_raw=paired(after["overall"]["clips"], before["overall"]["clips"]),
        bootstrap_seed=BOOTSTRAP_SEED,
        replicates=REPLICATES,
    )
    save_json(result, directory / "summary.json")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    parser.add_argument("--skeleton-dir", type=Path)
    parser.add_argument("--ball-dir", type=Path)
    parser.add_argument("--ball-version", choices=[DP_VERSION])
    parser.add_argument(
        "--val-only", action="store_true", help="Use the E020 val audit subset"
    )
    parser.add_argument(
        "--no-anchor",
        action="store_true",
        help="Omit only post2's wrist correction (E022)",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = VideoInputs(args.data)
    rows = [r for r in source.rows if r["split"] == "val"]
    if {p.name for p in args.predictions.glob("*.npz")} != {r["file"] for r in rows}:
        raise ValueError("Expected exactly the 44 val predictions")
    poses = SkeletonStore(source, args.skeleton_dir)
    balls = BallStore(
        source, args.ball_dir, version=args.ball_version, val_only=args.val_only
    )
    post = Post2(args.ckpt, args.weights, anchor=not args.no_anchor)
    labels = FileRef(
        source.inputs.parent / "teacher/manifest.json", TEACHER
    ).read_json()
    records = {r["file"]: r for r in labels["examples"] if r["split"] == "val"}
    raw, refined, hashes = [], [], {}
    with publish(args.output) as directory:
        predictions = directory / "predictions"
        predictions.mkdir()
        for row in rows:
            name = row["file"]
            path = args.predictions / name
            hashes[name] = file_sha256(path)
            before, after = score_view(
                row, source, poses, balls, post, path, predictions / name, records[name]
            )
            raw.append(before)
            refined.append(after)
        result = summarize(
            directory,
            raw,
            refined,
            post.body_sha256,
            hashes,
            anchor=post.anchor,
            ball_sha=balls.digest,
        )
    for key in PRIMARY:
        print(f"{key}  {result['before'][key]:.5f} -> {result['after'][key]:.5f}")


if __name__ == "__main__":
    main()
