"""Run one bounded B00 density arm stage or evaluate its verified checkpoints."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from production_jobs import sha

ARM_SELECTION = {
    "screen-only": (None, 0.001),
    "dense-only": (1e-8, 0.01),
    "screen-and-dense": (None, 0.01),
}
CHECKPOINT_STEPS = (3000, 6000)


def stage_directory(root, arm, step):
    return root / arm / f"geometry-{step:06d}"


def completed_checkpoint(root, arm, step):
    directory = stage_directory(root, arm, step)
    path = directory / f"geometry-{step:06d}.pt"
    values = json.loads((directory / "geometry-metrics.json").read_text())
    settings = json.loads((directory / "geometry-settings.json").read_text())
    identity = settings["identity"]
    opt = identity["optimization"]
    if (
        values["stage"] != "geometry"
        or values["last_step"] != step
        or values["first_step"] != step - 2999
        or Path(values["checkpoint"]).resolve() != path.resolve()
        or identity["seed"] != 42
        or opt["iterations"] != 30_000
        or (opt["densify_grad_normal_threshold"], opt["percent_dense"])
        != ARM_SELECTION[arm]
        or values["checkpoint_sha256"] != sha(path)
    ):
        raise ValueError(f"Checkpoint differs from the completed {arm} stage at {step}")
    return path, values


def train(args):
    if (
        args.output.resolve()
        != stage_directory(args.root, args.arm, args.stop_after).resolve()
    ):
        raise ValueError("The training output must match the named diagnostic stage")
    previous_step = args.stop_after - 3000
    command = [
        sys.executable,
        "-B",
        "-m",
        "tennis_s2",
        "--request",
        str(args.request),
        "--output",
        str(args.output),
        "--cache",
        str(args.root / "cache"),
        "fit",
        "geometry",
        "--stop-after",
        str(args.stop_after),
        "--save-every",
        "1000",
        "--seed",
        "42",
        "--expected-start-step",
        str(previous_step),
        "--density-diagnostic",
        args.arm,
    ]
    if previous_step:
        checkpoint, _ = completed_checkpoint(args.root, args.arm, previous_step)
        command.extend(("--resume", str(checkpoint)))
    subprocess.run(command, check=True)
    completed_checkpoint(args.root, args.arm, args.stop_after)


def measure_arms(args, request):
    import torch
    from evaluate_b00_capture_psnr import evaluate_checkpoint
    from tennis_s2.data import read_captures
    from tennis_s2.run_state import GpuLimits, Measurement, publish_json

    ready, incomplete = [], []
    for arm in ARM_SELECTION:
        for step in CHECKPOINT_STEPS:
            try:
                path, fit = completed_checkpoint(args.root, arm, step)
            except FileNotFoundError:
                incomplete.append(
                    {
                        "arm": arm,
                        "step": step,
                        "reason": "completed training checkpoint unavailable",
                    }
                )
            else:
                ready.append((arm, step, path, fit))
    if not ready:
        raise ValueError("No completed diagnostic geometry checkpoints")

    scene = Path(request["scene_root"])
    captures, _ = read_captures(scene, request["train_ids"])
    if {k: len(v) for k, v in captures.items()} != {"train": 429, "validation": 62}:
        raise ValueError("Expected the frozen B00 capture split")
    args.output.mkdir(parents=True, exist_ok=True)
    measure = Measurement(GpuLimits(), "density-capture-psnr", args.output)
    results = []
    with torch.no_grad():
        for arm, step, path, fit in ready:
            result = evaluate_checkpoint(
                path, fit["checkpoint_sha256"], request, captures, measure
            )
            if result["step"] != step or result["gaussians"] != fit["gaussians"]:
                raise ValueError(f"Geometry identity differs for {arm} at {step}")
            results.append({"arm": arm, **result})
            torch.cuda.empty_cache()
    out = args.output / "density-capture-psnr.json"
    publish_json(
        out,
        {
            "schema": "r3dg_b00_density_capture_psnr_v1",
            "request_sha256": sha(args.request),
            "capture_split_sha256": sha(scene / "captured-splits.json"),
            "checkpoints": results,
            "incomplete": incomplete,
        },
    )
    measure.finish(max(row["gaussians"] for row in results), receipt_sha256=sha(out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("fit")
    fit.add_argument("--arm", choices=tuple(ARM_SELECTION), required=True)
    fit.add_argument("--stop-after", type=int, choices=CHECKPOINT_STEPS, required=True)
    modes.add_parser("evaluate")
    args = parser.parse_args()
    from compare_sun_receivers import EXPECTED_REQUEST

    if sha(args.request) != EXPECTED_REQUEST:
        raise ValueError("Expected the unchanged B00 production input")
    if args.mode == "fit":
        train(args)
    else:
        measure_arms(args, json.loads(args.request.read_text()))


if __name__ == "__main__":
    main()
