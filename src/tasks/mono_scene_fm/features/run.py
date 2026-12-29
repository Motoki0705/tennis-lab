"""E004/E005 extraction. The original Qwen4 entry point stays in extract.py."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from importlib.metadata import version
from math import ceil
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import torch
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json

from ..allmatch.inputs import AllMatchInputs
from ..multiview.inputs import FEATURES as MEIJI_FEATURES
from ..multiview.inputs import MeijiInputs
from ..redraw.film import VERSION as FRAMES
from ..redraw.film import Frames
from ..redraw.flip import MirroredInputs
from ..web.data import feature_identity, same_backbone
from ..web.store import FEATURES as WEB_FEATURES
from ..web.store import WebInputs
from . import encoders, qwen3, smoke
from .backbones import ENCODERS, Backbone, backbone, select_rows
from .inputs import Inputs, Row, VideoInputs, processor_from_cache, token_info
from .paths import feature_directory, shared_feature_directory
from .prefill import prefill
from .store import (
    bind_version,
    check_example,
    example_key,
    finish,
    metadata,
    save_example,
)

Payload: TypeAlias = dict[str, Tensor] | Tensor
MIRRORED = "allmatch-vitb21-flip-v1"


def pipeline(
    rows: list[Row],
    read: Callable[[Row], tuple[Row, Payload | None]],
    compute: Callable[[Row, Payload], Tensor],
    write: Callable[[Row, Tensor | None], Row],
) -> list[Row]:
    """Bounded to one read ahead and one outstanding verification, in manifest order."""
    records = []
    with ThreadPoolExecutor(1) as reader, ThreadPoolExecutor(1) as writer:
        pending = reader.submit(read, rows[0])
        previous = None
        for i in range(len(rows)):
            meta, data = pending.result()
            if i + 1 < len(rows):
                pending = reader.submit(read, rows[i + 1])
            result = compute(meta, data) if data is not None else None
            del data
            if previous is not None:
                records.append(previous.result())
            previous = writer.submit(write, meta, result)
            del result
        if previous is not None:
            records.append(previous.result())
    return records


def generate(config: Backbone, model: Any, data: Payload, report: Row) -> Tensor:
    if isinstance(data, dict):
        report.update(token_info(data))
        states = prefill(model, data, config.chunk)
        return states[data["mm_token_type_ids"] == 2].reshape(report["shape"])
    features, extra = encoders.encode_video(
        config,
        len(data),
        lambda i, j: encoders.forward(config, model, data[i:j].cuda()),
    )
    report.update(extra, video_tokens=int(np.prod(features.shape[:3])))
    return features


def extract(
    source: Inputs,
    rows: list[Row],
    root: Path,
    config: Backbone,
    identity: Row,
    model: Any,
    processor: Any,
    stage: str,
    *,
    shared: bool = False,
) -> Row:
    testing = stage == "smoke"
    if not testing:
        version_sha = bind_version(root, identity, source.manifest_sha, shared=shared)
        required = sum(
            config.size(r) for r in rows if not (root / example_key(r)).exists()
        )
        if shutil.disk_usage(root).free <= required + 2**30:
            raise OSError(f"Need {required} data bytes plus 1 GiB on {root}")
    reference = (
        processor_from_cache(Path(os.environ["QWEN4_CACHE"]))
        if testing and processor is not None
        else None
    )

    def read(row: Row) -> tuple[Row, Payload | None]:
        start = time.monotonic()
        table = source.read(row)
        meta = metadata(row, table, identity, source.manifest_sha)
        if not testing:
            if (root / example_key(row)).exists():
                return meta, None
            if (root / "manifest.json").exists():
                raise ValueError("Missing example in finalized version")
        rgb = source.decode(row, table)
        if processor is not None:
            batch = qwen3.prepare(processor, rgb)
            if reference is not None:
                meta["input_check"] = qwen3.compare_pixels(batch, rgb, reference)
            payload: Payload = batch
        else:
            payload = torch.from_numpy(rgb)
        meta["input_seconds"] = time.monotonic() - start
        return meta, payload

    def compute(meta: Row, data: Payload) -> Tensor:
        print(example_key(meta["input"]), flush=True)
        if testing:
            torch.cuda.reset_peak_memory_stats()
            if isinstance(data, dict):
                with smoke.attention() as calls:
                    meta["comparison"] = smoke.lm_controls(model, data, config.chunk)
                    if not meta["comparison"]["positions_equal"]:
                        raise ValueError("M-RoPE positions changed across chunks")
                meta["control_sdpa"] = dict(calls)
            else:
                meta["comparison"] = smoke.encoder_controls(config, model, data.cuda())
            meta["control_peak_bytes"] = torch.cuda.max_memory_allocated()
        grid, stats = smoke.timed(lambda: generate(config, model, data, meta))
        if isinstance(data, dict):
            # SDPA runs once per temporal group per ViT block and once per
            # causal segment per dense LM layer in the pinned implementation.
            visual = meta["shape"][0] * len(model.visual.blocks)
            dense = model.language_model.config.layer_types.count("full_attention")
            expected = visual + dense * ceil(meta["tokens"] / config.chunk)
            if sum(stats["sdpa_calls"].values()) != expected:
                raise RuntimeError(f"Expected {expected} fused SDPA calls")
        meta.update(stats)
        meta["tokens_per_s"] = (
            meta.get("tokens", meta["video_tokens"]) / meta["seconds"]
        )
        return grid

    def write(meta: Row, grid: Tensor | None) -> Row:
        start = time.monotonic()
        if testing:
            if (
                grid is None
                or list(grid.shape) != meta["shape"]
                or grid.dtype != torch.bfloat16
                or not torch.isfinite(grid).all()
            ):
                raise ValueError("Invalid smoke output")
            return {
                k: v
                for k, v in meta.items()
                if k not in ("identity", "frame", "pts", "patch_center_s")
            }
        if grid is not None:
            meta_with_job = dict(meta, job=os.environ["LSB_JOBID"])
            save_example(root, grid, meta_with_job, shared=shared)
        before_check = time.monotonic()
        record: Row = check_example(root, meta)
        verified = time.monotonic()
        print(
            json.dumps(
                dict(
                    key=example_key(meta["input"]),
                    reused=grid is None,
                    write_verify_seconds=verified - start,
                    verify_gb_per_s=config.size(meta["input"])
                    / (verified - before_check)
                    / 1e9,
                )
            ),
            flush=True,
        )
        return record

    records = pipeline(rows, read, compute, write)
    result: Row = dict(
        examples=records, feature_bytes=sum(config.size(r) for r in rows)
    )
    if not testing:
        result["version_sha256"] = version_sha
    if stage == "all":
        result["manifest_sha256"] = finish(
            root,
            identity,
            records,
            source.manifest_sha,
            len(source.rows),
            shared=shared,
        )
    elif testing:
        total_tokens = (
            sum(qwen3.sequence_length(r["frames"]) for r in source.rows)
            if processor is not None
            else sum(config.size(r) for r in source.rows) // (2 * config.spec.channels)
        )
        rate = sum(
            int(r["tokens"] if "tokens" in r else r["video_tokens"]) for r in records
        ) / sum(r["seconds"] for r in records)
        result.update(
            tokens_per_s=rate,
            estimated_220_forward_hours=total_tokens / rate / 3600,
            below_speed_target=config.name == "q38" and rate < 1000,
        )
    return result


def freeze(model: Any) -> Row:
    """Move a backbone to the GPU for inference and report what was frozen."""
    model.eval().requires_grad_(False).to("cuda")
    frozen: Row = dict(
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        training_modules=sum(m.training for m in model.modules()),
        gpu_bytes=sum(p.nbytes for p in model.parameters() if p.is_cuda),
    )
    if (
        frozen["trainable"]
        or frozen["training_modules"]
        or any(not p.is_cuda for p in model.parameters())
    ):
        raise RuntimeError("Not a frozen CUDA backbone")
    return frozen


def run(args: argparse.Namespace, output: Path) -> Row:
    start = time.monotonic()
    config = backbone(args.source)
    local = args.local
    if args.web is not None and (config.name, args.stage) != ("vjepa", "all"):
        raise ValueError("Web inputs are extracted with vjepa, all clips at once")
    if args.meiji is not None and (
        config.name != "vjepa"
        or args.stage not in ("subset", "all")
        or args.web is not None
    ):
        raise ValueError("Meiji inputs are extracted with vjepa, subset or all")
    base = config.name == "vjepab"  # one version of all views, one of the mirrored ones
    if base != (args.allmatch is not None and args.part is None) or (
        args.part is not None and args.allmatch is None
    ):
        raise ValueError(
            "--allmatch needs the matches of this job in --part, except with vjepab"
        )
    if args.mirrored and not base:
        raise ValueError("Only vjepab has mirrored views")
    if args.allmatch is not None and (
        config.name not in ("vjepa", "vjepab")
        or args.stage != "all"
        or args.web is not None
        or args.meiji is not None
    ):
        raise ValueError("The inputs of all matches are extracted with vjepa(b), all")
    if local and (config.name != "q35" or args.stage != "smoke"):
        raise ValueError("Local GPU mode is restricted to q35 smoke")
    if not local and (
        os.getenv("LSB_QUEUE") != "gpu"
        or not os.getenv("LSB_JOBID")
        or torch.__version__.split("+")[0] != "2.15.0"
    ):
        raise RuntimeError("Use the meiji-ia GPU job and pinned venv")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected one BF16 GPU")
    gpu = torch.cuda.get_device_name(0)
    if not local and (
        "A100" not in gpu
        or torch.cuda.get_device_properties(0).total_memory < 78 * 2**30
    ):
        raise RuntimeError("Expected one A100 80GB")
    source: Inputs
    rows, frames = None, None
    # Long versions go straight to NFS. The local disk cannot hold all of them.
    shared = args.allmatch is not None
    if args.allmatch is not None:
        source = AllMatchInputs(
            args.allmatch / "inputs", args.allmatch / "videos", part=args.part
        )
        version_name = f"allmatch-{args.part}-vjepa21-g-v1"
        if base:
            # The pixels that training draws into, so that both are encoded alike.
            source = frames = Frames(source, shared_feature_directory(FRAMES))
            version_name = MIRRORED if args.mirrored else config.spec.version
        if args.mirrored:
            source = MirroredInputs(source)
        config = replace(
            config, spec=config.spec.model_copy(update=dict(version=version_name))
        )
    elif args.meiji is not None:
        source = meiji = MeijiInputs(args.meiji / "inputs", args.meiji / "videos")
        config = replace(
            config, spec=config.spec.model_copy(update=dict(version=MEIJI_FEATURES))
        )
        rows = meiji.trial() if args.stage == "subset" else source.rows
    elif args.web is None:
        source = VideoInputs(args.data)
    else:
        # Same backbone and settings as the match version, in a separate version.
        source = WebInputs(args.web, args.data / "ball_detection/web")
        config = replace(
            config, spec=config.spec.model_copy(update=dict(version=WEB_FEATURES))
        )
    if rows is None:
        rows = select_rows(source.rows, args.stage)
    directory = shared_feature_directory if shared else feature_directory
    root = directory(config.spec.version)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    gate = root.parent / f".{root.name}-{commit}-smoke.json"
    if (
        config.name == "q38"
        and args.stage != "smoke"
        and (not gate.exists() or json.loads(gate.read_bytes())["tokens_per_s"] < 1000)
    ):
        raise RuntimeError("27B requires a passing 1000 token/s smoke at this commit")
    lm = config.spec.kind == "lm"
    if lm:
        if args.weight_cache is None:
            raise ValueError(
                "Qwen requires --weight-cache with the CPU verification record"
            )
        model, weights = qwen3.load(config, args.cache, args.weight_cache)
        # A fresh check of identical bytes must not change the version on resume.
        verification = weights.pop("weight_verification")
        processor = qwen3.processor(config, args.cache)
    else:
        model, weights = encoders.load(config, args.cache)
        processor = None
    frozen = freeze(model)
    identity = dict(
        **config.layout(),
        **weights,
        frozen=frozen,
        git_commit=commit,
        torch=str(torch.__version__),
        gpu=gpu,
    )
    if frames is not None:
        identity.update(frames=frames.identity())
    match = backbone(args.source).spec.version
    if (args.web is not None or args.meiji is not None or shared) and (
        config.spec.version != match
    ):
        # Stop before the first clip if the match grids came from other settings.
        same_backbone(identity, feature_identity(directory(match)))
    if lm:
        identity.update(
            fla=version("fla-core"), triton=version("triton"), cuda=torch.version.cuda
        )
    output.mkdir(parents=True, exist_ok=True)
    report: Row = dict(
        stage=args.stage,
        identity=identity,
        job=os.environ.get("LSB_JOBID"),
        input_manifest_sha256=source.manifest_sha,
        setup_seconds=time.monotonic() - start,
        total_feature_bytes=sum(config.size(r) for r in source.rows),
    )
    if lm:
        report["weight_verification"] = verification
    with ExitStack() as stack:
        if lm and (
            args.stage == "smoke"
            or any(not (root / example_key(r)).exists() for r in rows)
        ):
            report["gdn"] = stack.enter_context(
                qwen3.fast_gdn(benchmark=args.stage == "smoke")
            )
        stack.enter_context(torch.inference_mode())
        # Vision-only official models keep their FP32 parameters. The kernels
        # receive BF16 operands, and the persisted grids always use BF16.
        stack.enter_context(
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=not lm)
        )
        report.update(
            extract(
                source,
                rows,
                root,
                config,
                identity,
                model,
                processor,
                args.stage,
                shared=shared,
            )
        )
    report["total_seconds"] = time.monotonic() - start
    path = save_json(report, output / "summary.json")
    if config.name == "q38" and args.stage == "smoke":
        gate.parent.mkdir(parents=True, exist_ok=True)
        save_json(
            dict(tokens_per_s=report["tokens_per_s"], summary_sha256=file_sha256(path)),
            gate,
        )
        if report["below_speed_target"]:
            print(
                "STOP: 27B below 1000 token/s. Review chunk length before extraction.",
                flush=True,
            )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("examples", "identity")}
        )
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "subset", "extremes", "all"])
    parser.add_argument("source", choices=["q35", "q38", *ENCODERS])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--weight-cache", type=Path, help="Private CPU verification cache"
    )
    parser.add_argument("--local", type=Path, help="RTX 5060 Ti smoke output directory")
    parser.add_argument("--web", type=Path, help="E026 Web input version directory")
    parser.add_argument(
        "--meiji", type=Path, help="E028 directory with inputs/ and videos/"
    )
    parser.add_argument(
        "--allmatch",
        type=Path,
        help="Directory with inputs/ and videos/ of all matches",
    )
    parser.add_argument("--part", help="with --allmatch: match_003 or match_003-1of2")
    parser.add_argument(
        "--mirrored", action="store_true", help="vjepab: the training views, flipped"
    )
    args = parser.parse_args()
    run(args, args.local or Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"]))


if __name__ == "__main__":
    main()
