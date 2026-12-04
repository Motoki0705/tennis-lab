"""Measure frozen S2 geometry on all 429 train and 62 holdout captures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from compare_b00_geometries import capture_psnr_db, geometry_statistics
from compare_sun_receivers import EXPECTED_REQUEST, splat
from production_jobs import sha


def evaluate_checkpoint(path, checkpoint_hash, request, captures, measure):
    from gaussian_renderer.render import render
    from tennis_s2.data import capture_camera
    from tennis_s2.fit import Pipeline
    from tennis_s2.run_state import read_checkpoint, restore_model

    actual_sha = sha(path)
    if actual_sha != checkpoint_hash:
        raise ValueError(
            f"Geometry checkpoint differs from its receipt: {path} ({actual_sha} != {checkpoint_hash})"
        )
    state = read_checkpoint(path)
    identity = state["identity"]
    if (
        state["stage"] != "geometry"
        or identity["scene_sha256"] != request["scene_sha256"]
        or identity["train_ids"] != request["train_ids"]
        or identity["seed"] != 42
        or identity["optimization"]["iterations"] != 30_000
    ):
        raise ValueError("Expected S2 geometry from the frozen B00 seed-42 fit")
    step = state["step"]
    model = restore_model(state)
    del state
    measure.guard()
    _, statistics = geometry_statistics(
        model.get_xyz, model.get_opacity, request["receiver_plan"]
    )
    feature = model.get_xyz.new_zeros((len(model.get_xyz), 1))
    background, pipeline = model.get_xyz.new_zeros(3), Pipeline()
    native_options = SimpleNamespace(**identity["optimization"])
    results, parity = {}, []
    for split, rows in captures.items():
        values = []
        for index, (capture_id, info) in enumerate(rows.items()):
            camera = capture_camera(info)
            color, *_ = splat(model, camera, feature, measure, contribution=False)
            psnr = capture_psnr_db(color, camera.original_image)
            values.append({"capture_id": capture_id, "psnr_db": psnr})
            if index in (0, len(rows) // 2, len(rows) - 1):
                native = render(
                    camera, model, pipeline, background, opt=native_options
                )["render"]
                parity.append(
                    {
                        "split": split,
                        "capture_id": capture_id,
                        "max_abs_rgb_difference": float((native - color).abs().max()),
                        "native_psnr_db": capture_psnr_db(
                            native, camera.original_image
                        ),
                        "common_psnr_db": psnr,
                    }
                )
        results[split] = {
            "samples": values,
            "mean_psnr_db": float(np.mean([v["psnr_db"] for v in values])),
        }
    print(
        step, statistics, {k: v["mean_psnr_db"] for k, v in results.items()}, flush=True
    )
    return {
        "step": step,
        "checkpoint_sha256": checkpoint_hash,
        "optimization": identity["optimization"],
        **statistics,
        "splits": results,
        "native_renderer_comparison": parity,
    }


@torch.no_grad()
def evaluate(args):
    from tennis_s2.data import read_captures
    from tennis_s2.run_state import GpuLimits, Measurement, publish_json

    if sha(args.request) != EXPECTED_REQUEST:
        raise ValueError("Expected the frozen B00 request")
    request = json.loads(args.request.read_text())
    checkpoints = [(Path(path), digest) for path, digest in args.checkpoint]
    if len({path for path, _ in checkpoints}) != len(checkpoints):
        raise ValueError("Expected distinct checkpoints")
    scene = Path(request["scene_root"])
    captures, _ = read_captures(scene, request["train_ids"])
    if {name: len(rows) for name, rows in captures.items()} != {
        "train": 429,
        "validation": 62,
    }:
        raise ValueError("Expected the frozen 429/62 capture split")
    args.output.mkdir(parents=True, exist_ok=True)
    measure = Measurement(GpuLimits(), "capture-psnr", args.output)
    results = []
    for path, digest in checkpoints:
        result = evaluate_checkpoint(path, digest, request, captures, measure)
        publish_json(args.output / f"capture-psnr-{result['step']:06d}.json", result)
        results.append(result)
        torch.cuda.empty_cache()
    report = args.output / "capture-psnr.json"
    publish_json(
        report,
        {
            "schema": "r3dg_b00_capture_psnr_v1",
            "request_sha256": EXPECTED_REQUEST,
            "capture_split_sha256": sha(scene / "captured-splits.json"),
            "checkpoints": results,
        },
    )
    measure.finish(max(row["gaussians"] for row in results), receipt_sha256=sha(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        nargs=2,
        action="append",
        metavar=("PATH", "SHA256"),
        required=True,
    )
    evaluate(parser.parse_args())
