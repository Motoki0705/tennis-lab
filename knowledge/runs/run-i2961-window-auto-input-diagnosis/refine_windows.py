"""Run the previously evaluated 3D refiner on the nine observed windows."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from clock_audit import C6_PIN, read_clips

from src.tasks.ball_refiner_3d.inference.predictor import RefinerPredictor
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic

CHECKPOINT_PIN = "b0d4399c23bf77bac115f46027cee545f99a41e9957c4e605f0eeb73ed16bde0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("release", "checkpoint", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    began = perf_counter()
    if dual_sha256(args.checkpoint) != CHECKPOINT_PIN:
        raise ValueError("Require the previously evaluated #2542 checkpoint")
    torch.set_num_threads(4)
    windows = read_clips(args.release, C6_PIN)
    predictor = RefinerPredictor.from_checkpoint(
        args.checkpoint.resolve(), device="cpu"
    )
    args.output.mkdir(parents=True, exist_ok=False)
    rows = {}
    for window in windows:
        start = perf_counter()
        arrays = window.observed.arrays
        valid = np.array(arrays["ball_3d_valid"], copy=True)
        coords = np.where(valid[:, None], arrays["ball_3d"], 0)
        result = predictor.predict(
            torch.from_numpy(coords[None]),
            torch.from_numpy(~valid[None]),
            fps=window.observed.fps,
            seed=42,
            fps_tolerance=0.06,
        )
        prediction = result.coordinates[0].numpy()
        if (
            prediction.shape != (window.observed.frames, 3)
            or not np.isfinite(prediction).all()
        ):
            raise ValueError(
                f"Refiner output violates the window frame grid: {window.key}"
            )
        target = args.output / (window.key.split("/")[-1] + ".npz")
        np.savez_compressed(target, ball_3d=prediction, ball_3d_valid=valid)
        rows[window.key] = {
            "path": target.name,
            "sha256": dual_sha256(target),
            "input_valid_frames": int(valid.sum()),
            "frames": len(valid),
            "seconds": perf_counter() - start,
        }
        print(
            f"{window.key}: {len(valid)} frames, {rows[window.key]['seconds']:.2f} s",
            flush=True,
        )
    write_json_atomic(
        args.output / "receipt.json",
        {
            "checkpoint_sha256": CHECKPOINT_PIN,
            "manifest_sha256": C6_PIN,
            "device": "cpu",
            "seed": 42,
            "fps_tolerance": 0.06,
            "threads": 4,
            "clips": rows,
            "wall_seconds": perf_counter() - began,
        },
    )


if __name__ == "__main__":
    main()
