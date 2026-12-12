"""Qualify the installed GVHMR profile and compare the existing clip_027 inputs."""

import argparse
import json
import runpy
import subprocess
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import torch

from src.submodules.models.gvhmr.mesh_recovery import SmplCoco17Reconstructor
from src.submodules.models.gvhmr.tensorrt_validation import probe_inputs, verify_outputs
from src.tennis_scene.pipeline.components.body.gvhmr import GVHMRModule
from src.tennis_scene.pipeline.frame_sampling import sampled_frame_indices
from src.tennis_scene.pipeline.runtime.model_resources import gvhmr_tensorrt
from src.tennis_scene.scripts.tensorrt import _pipeline
from src.utils.inference_parity import compare_bodies
from src.utils.io import write_json_atomic
from src.utils.models.tensorrt_runtime import TensorRTRunner

PREVIOUS = Path("knowledge/runs/run-i3476-installed-engine-parity")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene_dir", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError(args.receipt)

    started = perf_counter()
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"

    scene = _pipeline([])
    cfg = scene.people
    runtime = cfg.runtime.gvhmr
    batch_size = runtime.batch_size
    (bundle_root,) = runtime.backend.engines
    device = torch.device("cuda:0")
    bundle = gvhmr_tensorrt(cfg).bind(
        bundle_root,
        device=str(device),
        batch_size=batch_size,
        require_environment=True,
    )
    runner = TensorRTRunner(bundle, device)
    verified = []
    for frames in (1200, scene.sampling_max_frames):
        sampled = sampled_frame_indices(
            frames, 30.0, max_frames=scene.sampling_max_frames
        )
        assert len(sampled) == frames
        outputs = runner(
            {
                name: torch.from_numpy(value).to(device)
                for name, value in probe_inputs(batch_size, frames).items()
            }
        )
        verify_outputs(
            {name: output.cpu().numpy() for name, output in outputs.items()},
            batch=batch_size,
            frames=frames,
        )
        verified.append({"batch": batch_size, "frames": frames})
        print(
            f"Verified exact GVHMR output length and mask at B={batch_size}, L={frames}",
            flush=True,
        )

    del outputs, runner
    torch.cuda.empty_cache()
    previous = runpy.run_path(str(PREVIOUS / "compare-installed-engines.py"))
    pinned = json.loads((PREVIOUS / "clip-inputs.json").read_text())
    inputs = previous["load_inputs"](args.scene_dir.resolve(), pinned)
    reference = _pipeline(
        [
            "people_runtime=pytorch",
            f"people_models.runtime.gvhmr.batch_size={batch_size}",
        ]
    ).people
    projection = SmplCoco17Reconstructor(
        reference.body_models_dir,
        device=device,
        smpl_assets=reference.smpl_assets,
    )
    tested = []
    for people in (reference, cfg):
        module = GVHMRModule(people)
        (outputs,) = previous["recover_bodies"](
            module,
            module.model_specs(),
            projection,
            inputs,
            (inputs.features,),
        )
        tested.append(outputs)
    result = compare_bodies(*tested)
    projection.unload()

    report = {
        "status": "passed" if result.passed else "parity_failed",
        "head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "pytorch": torch.__version__,
        "bundle": bundle_root.relative_to(scene.roots.checkpoint_root).as_posix(),
        "engine": bundle.engine.model_dump(mode="json"),
        "export": bundle.export.model_dump(mode="json"),
        "verified_shapes": verified,
        "maximum_sampled_frames": scene.sampling_max_frames,
        "clip": pinned["dataset_clip"],
        "clip_parity": asdict(result),
        "verification_elapsed_seconds": perf_counter() - started,
    }
    write_json_atomic(args.receipt, report)
    print(json.dumps(report, indent=2), flush=True)
    if not result.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
