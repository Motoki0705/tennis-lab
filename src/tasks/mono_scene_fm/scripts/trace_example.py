"""Save one validation generation step by step, with its 2D inputs (paper figure, #4891).

inputs    CPU. Write the 2D observations of one example.
generate  A100. Repeat seed 0 of a recorded evaluation for one example, save every
          step, and compare the last state with the prediction of that evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
)
from src.utils.io import save_json
from src.utils.paths import PROJECT_ROOT

from ..ball.store import BallStore
from ..configuration.experiments import experiments
from ..configuration.flow import FlowConfig
from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..features.paths import feature_directory
from ..features.store import example_key
from ..generate_dataset.inputs import SCALE, Arrays
from ..inference.trace import stack, trace_generation
from ..skeleton.store import MANIFEST_SHA, Skeleton, SkeletonStore
from ..training.data import Dataset
from ..training.features import Stream
from ..training.runner import LAST, restore
from .flow import gpu_device

SEED = 0
RUN = re.compile(r"[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}")


def val_row(source: VideoInputs, name: str) -> Row:
    rows = [r for r in source.rows if example_key(r) == name]
    if len(rows) != 1 or rows[0]["split"] != "val":
        raise ValueError(f"Expected one validation example: {name}")
    return rows[0]


def source_pixels(points: np.ndarray) -> np.ndarray:
    """Undo resize_pixels on (u, v, score, valid) rows. Missing points stay zero."""
    uv = (points[..., :2].astype(np.float64) + 0.5) / SCALE - 0.5
    original: np.ndarray = np.where(points[..., 3:] > 0, uv, 0)
    return original


def observations(table: Arrays, pose: Skeleton, ball_2d: torch.Tensor) -> Arrays:
    """The network's measurements, and the same points in the original video."""
    joints, camera, ball = (x.numpy() for x in (*pose, ball_2d))
    return dict(
        **{key: table[key] for key in ("k", "seconds", "frame", "pts")},
        model_joints=joints,
        model_ball_2d=ball,
        model_camera=camera,
        joints_source_px=source_pixels(joints),
        joints_score=joints[..., 2],
        joints_valid=joints[..., 3] > 0,
        ball_source_px=source_pixels(ball),
        ball_score=ball[..., 2],
        ball_valid=ball[..., 3] > 0,
    )


def differences(ours: Arrays, saved: Arrays) -> Row:
    """Report only. A mismatch is a result, not something to correct."""
    if ours.keys() != saved.keys():
        raise ValueError("Expected the same scene fields")
    result = {}
    for key, x in ours.items():
        y = saved[key]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"{key}: shape or dtype differs from the saved scene")
        result[key] = dict(
            max_abs=float(np.abs(x.astype(np.float64) - y).max()),
            identical=x.tobytes() == y.tobytes(),
        )
    return result


def check_provenance(expected: Row, stream: Stream, key: str) -> None:
    """The opened manifests and features are those of the recorded evaluation.

    The other examples and the teacher are never opened, so their hashes are taken
    from the evaluation. restore() compares the whole record with the checkpoint.
    """
    opened = stream.provenance()
    features = opened.pop("feature_metadata_sha256")
    opened.update(inputs_sha256=INPUT_SHA, skeleton_sha256=MANIFEST_SHA)
    if (
        any(expected[k] != v for k, v in opened.items())
        or features[key] != expected["feature_metadata_sha256"][key]
    ):
        raise ValueError("Inputs differ from the recorded evaluation")


def save_inputs(
    data: Path, skeleton: Path | None, ball: Path | None, name: str, output: Path
) -> None:
    source = VideoInputs(data)
    row = val_row(source, name)
    table = source.read(row)
    pose = SkeletonStore(source, skeleton).read(row, table)
    points = BallStore(source, ball).read(row, table)
    np.savez(output, **observations(table, pose, points))


def save_generation(experiment: str, train: str, evaluation: str, name: str) -> None:
    start = time.monotonic()
    device = gpu_device()
    root = Path("/hpc_share") / os.environ["USER"]
    runs = Path(os.environ["TENNIS_MEIJI_IA_ROOT"]) / "runs"
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])
    recorded = runs / evaluation / "result-files" / experiment
    record = json_object((recorded / "summary.json").read_bytes(), "evaluation")
    if (record["stage"], record["experiment"], record["source_run"]) != (
        "evaluate",
        experiment,
        train,
    ):
        raise ValueError("The evaluation used another experiment or checkpoint")

    source = VideoInputs(root / "data/4891-match001-v1")
    row = val_row(source, name)
    table = source.read(row)
    cfg = experiments()[experiment]
    (spec,) = cfg.features
    stream = Stream(source, feature_directory(spec.version), spec, smoke=False)
    features = stream.verify(row, table).open()
    pose = SkeletonStore(source).read(row, table)
    ball_2d = BallStore(source, version=cfg.ball_version).read(row, table)
    check_provenance(record["dataset"], stream, name)
    data = Dataset([], [], record["dataset"], (stream.spec,))
    cfg = data.bind(cfg)
    if cfg != FlowConfig.model_validate_json(json.dumps(record["config"])):
        raise ValueError("The evaluation used another configuration")

    commit = subprocess.check_output(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    checkpoint = FileRef(
        runs / train / "result-files" / experiment / LAST, record["source_sha256"]
    ).verify()
    # Same attention kernels as the evaluation entry point.
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        model, stats, saved = restore(checkpoint, cfg, data, commit, device)
        if model.weight_source != record["generation_weights"]:
            raise ValueError("The evaluation used other weights")
        trace = trace_generation(
            model, stats, features, row["frames"], SEED, pose=pose, ball_2d=ball_2d
        )
    if trace.pose is None or trace.ball_2d is None:
        raise ValueError("Expected skeleton and ball conditions")

    times = trace.times.numpy()
    np.savez(output / "estimates.npz", s=times, **stack(trace.estimates))
    np.savez(
        output / "states.npz", s=np.append(times, np.float32(1)), **stack(trace.states)
    )
    np.savez(output / "inputs_2d.npz", **observations(table, trace.pose, trace.ball_2d))
    prediction = recorded / "predictions" / f"{name}.npz"
    with np.load(prediction, allow_pickle=False) as archive:
        stored = dict(archive)
    final = trace.states[-1].arrays()
    summary = dict(
        example=name,
        frames=row["frames"],
        seed=SEED,
        experiment=experiment,
        train_run=train,
        evaluation_run=evaluation,
        commit=commit,
        evaluation_commit=record["commit"],
        training_commit=saved["commit"],
        checkpoint_sha256=record["source_sha256"],
        generation_weights=model.weight_source,
        config=cfg.model_dump(),
        features_sha256=stream.records[name]["sha256"],
        job=os.environ["LSB_JOBID"],
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        final_state_vs_saved_prediction=differences(final, stored),
        final_estimate_vs_final_state=differences(trace.estimates[-1].arrays(), final),
        saved_prediction_sha256=file_sha256(prediction),
        sha256={p.name: file_sha256(p) for p in sorted(output.glob("*.npz"))},
        seconds=time.monotonic() - start,
    )
    save_json(summary, output / "summary.json")
    print(json.dumps(summary), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    observed = commands.add_parser("inputs")
    observed.add_argument("example")
    observed.add_argument("output", type=Path)
    observed.add_argument("--data", type=Path, default=Path("data"))
    observed.add_argument("--skeleton-dir", type=Path)
    observed.add_argument("--ball-dir", type=Path)
    generated = commands.add_parser("generate")
    generated.add_argument("experiment", choices=sorted(experiments()))
    generated.add_argument("train_run")
    generated.add_argument("evaluation_run")
    generated.add_argument("example")
    args = parser.parse_args(argv)
    if args.stage == "inputs":
        save_inputs(
            args.data, args.skeleton_dir, args.ball_dir, args.example, args.output
        )
        return
    if not all(RUN.fullmatch(run) for run in (args.train_run, args.evaluation_run)):
        parser.error("Invalid run ID")
    save_generation(args.experiment, args.train_run, args.evaluation_run, args.example)


if __name__ == "__main__":
    main()
