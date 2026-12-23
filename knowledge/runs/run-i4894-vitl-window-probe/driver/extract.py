"""#4894 E004: ViT-L features of the 32 E005 examples through #4891's own extraction loop.

Run on the shared training queue only:
    extract.py --data data trial          both windows on the longest example, kept apart from the features
    extract.py --data data l-w64|l-w32    the 32 examples, resumable per example
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import conditions as c

GPU_BYTES = 7 * 2**30  # the share of a ``half`` job on the 16 GB card
LONGEST = ("clip_035", "cam0")


def job_id() -> str:
    """Only the training queue sets this, so the script cannot take the GPU on its own."""
    run = os.environ.get("TENNIS_RUN_ID")
    if not run:
        raise RuntimeError("Submit through the shared training queue (TENNIS_RUN_ID is unset)")
    return run


def check_example(meta: dict[str, Any]) -> None:
    """Every frame retained exactly once, and every attention call on the Flash kernel."""
    cursor = 0
    for start, end, left, right in meta["windows"]:
        if left != cursor or not start <= left < right <= end:
            raise ValueError(f"Broken windows at frame {cursor}: {meta['windows']}")
        cursor = right
    if cursor != meta["input"]["frames"]:
        raise ValueError(f"Windows stop at {cursor} of {meta['input']['frames']} frames")
    expected = {"FLASH_ATTENTION": c.LAYERS * len(meta["windows"])}
    if meta["sdpa_calls"] != expected:
        raise RuntimeError(f"Expected {expected}, observed {meta['sdpa_calls']}")


def compare_official(config: Any, model: Any) -> dict[str, Any]:
    """The GPU kernels against the official code's CPU FP32 tokens (written by check_official.py)."""
    import torch
    from safetensors.torch import load_file
    from src.tasks.mono_scene_fm.features.encoders import forward, normalize
    from src.tasks.mono_scene_fm.features.prefill import differences

    saved = load_file(c.REFERENCE / "official-vitl.safetensors")
    result: dict[str, Any] = {}
    for kind, frames in (("video", slice(0, 8)), ("image", slice(0, 1))):
        rgb, tokens = saved["rgb"][frames].cuda(), saved[kind]
        with torch.autocast("cuda", enabled=False):
            fp32 = model(normalize(rgb, 768).transpose(0, 1).unsqueeze(0))[0].cpu()
        bf16 = forward(config, model, rgb).flatten(0, 2).cpu()
        result[kind] = dict(fp32=differences(tokens, fp32), bf16=differences(tokens, bf16))
        if result[kind]["fp32"]["min_cosine"] < 0.999 or result[kind]["bf16"]["mean_cosine"] < 0.98:
            raise ValueError(f"ViT-L on this GPU disagrees with the official code: {result}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=["trial", *c.WINDOWS])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    run_id = job_id()
    start = time.monotonic()
    c.use_source()
    import torch
    from src.tasks.mono_scene_fm.features import run
    from src.tasks.mono_scene_fm.features.backbones import select_rows
    from src.tasks.mono_scene_fm.features.encoders import windows
    from src.tasks.mono_scene_fm.features.inputs import VideoInputs
    from src.tasks.mono_scene_fm.features.store import example_key
    from src.tennis_scene.analytics.ingest.input_files import json_object
    from src.utils.io import save_json

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected one BF16 GPU")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_BYTES / total))
    # The archived writer stores this LSF variable as the example's job. Name the queue job instead.
    os.environ["LSB_JOBID"] = f"training-queue/{run_id}"

    trial = args.condition == "trial"
    source = VideoInputs(args.data)
    subset = select_rows(source.rows, "subset")
    rows = [r for r in subset if (r["clip"], r["camera"]) == LONGEST] if trial else subset
    model = c.load_vitl().to("cuda")
    identity = dict(
        model_files_sha256=c.CHECKPOINT_SHA,
        checkpoint_key="ema_encoder",
        normalization="ImageNet RGB",
        input_width=768,
        input_height=448,
        precision=dict(weights="fp32", autocast="bf16", stored="bf16"),
        frozen=dict(
            trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
            training_modules=sum(m.training for m in model.modules()),
            gpu_bytes=sum(p.nbytes for p in model.parameters() if p.is_cuda),
        ),
        git_commit=c.SOURCE_COMMIT,
        driver_sha256={p: c.digest(Path(__file__).with_name(p)) for p in ("conditions.py", "extract.py")},
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(0),
    )
    if identity["frozen"]["trainable"] or identity["frozen"]["training_modules"]:
        raise RuntimeError(f"Not a frozen encoder: {identity['frozen']}")
    report: dict[str, Any] = dict(condition=args.condition, job=run_id, setup_seconds=time.monotonic() - start)
    for name in c.WINDOWS if trial else [args.condition]:
        began = time.monotonic()
        config = c.condition(name)
        root = (c.TRIAL / run_id if trial else c.FEATURES) / config.spec.version
        root.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            official = compare_official(config, model)
            result = run.extract(
                source, rows, root, config, {**config.layout(), **identity}, model, None, "subset"
            )
        metas = [json_object((root / example_key(r) / "meta.json").read_bytes(), "meta") for r in rows]
        for meta in metas:
            c.check_identity(name, meta["identity"])
            check_example(meta)
        seconds = sum(m["seconds"] for m in metas)
        # Video windows cost nearly the same, so their count scales the trial to the full job.
        count, everything = (
            sum(end - begin > 1 for r in group for begin, end, _, _ in windows(r["frames"], config.chunk))
            for group in (rows, subset)
        )
        report[name] = dict(
            identity={**config.layout(), **identity},
            official=official,
            **result,
            windows=count,
            forward_seconds=seconds,
            forward_seconds_all_32=seconds / count * everything,
            wall_seconds=time.monotonic() - began,
            peak_reserved_bytes=max(m["peak_reserved"] for m in metas),
        )
    report["total_seconds"] = time.monotonic() - start
    path = save_json(report, c.OUTPUT / "runs" / f"{run_id}.json")
    for name in c.WINDOWS:
        if name in report:
            print(name, {k: v for k, v in report[name].items() if k not in ("examples", "identity")}, flush=True)
    print(f"done: {path} ({report['total_seconds']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
