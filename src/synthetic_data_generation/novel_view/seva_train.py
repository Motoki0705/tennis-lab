"""Supervised camera-layer fine-tuning on train-only SEVA pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .camera_check import FIT_CASES, TRAIN_CASES, check_device
from .camera_weights import BLOCKS, camera_parameters, restore, snapshot
from .line_condition import attach_lines, enable_lines, packed_lines
from .seva_run import (
    FRAMES,
    HEIGHT,
    SEED,
    WIDTH,
    check_attention,
    inputs_for_seva,
    memory,
    padded_conditions,
    setup_models,
)
from .sources import SEVA_COMMIT

# Latent dimensions must be divisible by eight for three U-Net downsamples.
TRAIN_HW = (320, 512)
TIMESTEPS = (300, 450, 350, 500)
LR = 1e-4
EPOCHS = 4


@dataclass(frozen=True)
class Example:
    target: Tensor
    cond: dict[str, Tensor]
    lines: Tensor | None = None


def schedule(fit: bool) -> list[tuple[str, int]]:
    if not fit:
        return list(zip(TRAIN_CASES, TIMESTEPS, strict=True))
    rng = random.Random(SEED)
    return [
        (case, rng.randrange(1000))
        for _ in range(EPOCHS)
        for case in rng.sample(FIT_CASES, k=len(FIT_CASES))
    ]


def check_training_set(work: Path, *, fit: bool = False) -> None:
    """Only the separate, hash-pinned training archive may reach this path."""
    inputs = work / "inputs"
    labels = work / "supervision"
    manifest = json.loads((labels / "manifest.json").read_text())
    expected_cases = list(FIT_CASES if fit else TRAIN_CASES)
    if (
        sorted(p.name for p in inputs.iterdir()) != expected_cases
        or [row["case"] for row in manifest] != expected_cases
    ):
        raise ValueError("Expected the registered train-only pairs")
    seen = set()
    for row in manifest:
        case = row["case"]
        if (
            row["split"] != "train"
            or row["reference"]["court"] != row["target"]["court"]
        ):
            raise ValueError("Unexpected split or mismatched training court")
        for role in ("reference", "target"):
            key = (case[:3], row[role]["id"])
            if key in seen:
                raise ValueError("Repeated training sample")
            seen.add(key)
        if set(row["input_sha256"]) != {"reference.png", "scene.json"}:
            raise ValueError("Unexpected training inputs")
        for filename, expected in row["input_sha256"].items():
            if (
                hashlib.sha256((inputs / case / filename).read_bytes()).hexdigest()
                != expected
            ):
                raise ValueError("Training input digest mismatch")
        target = labels / case / "target.png"
        if not target.is_file():
            raise ValueError("Missing supervision")
        if fit:
            if hashlib.sha256(target.read_bytes()).hexdigest() != row["target_sha256"]:
                raise ValueError("Training target digest mismatch")
            group_a, group_b = row["groups"]
            if group_a != group_b:
                raise ValueError("Different training trajectory groups")


def conditioning(
    reference: Tensor, embedding: Tensor, rays: Tensor
) -> dict[str, Tensor]:
    """Match upstream do_sample's conditional branch. Never embed the target."""
    if (
        reference.shape != (1, 4, *rays.shape[-2:])
        or rays.shape[:2] != (FRAMES, 6)
        or embedding.shape != (1, 1024)
    ):
        raise ValueError("Invalid reference feature or ray shape")
    mask = rays.new_zeros(FRAMES, 1, *rays.shape[-2:])
    mask[0] = 1
    replace = reference.new_zeros(FRAMES, 5, *rays.shape[-2:])
    replace[0, :4] = reference[0]
    replace[0, 4] = 1
    return {
        "crossattn": embedding.unsqueeze(1).expand(FRAMES, -1, -1),
        "replace": replace,
        "concat": torch.cat([mask, rays], dim=1),
        "dense_vector": rays,
    }


def encode(
    work: Path,
    case: str,
    api: Any,
    ae: Any,
    clip: nn.Module,
    frames_by_case: dict[str, Any] | None,
) -> Example:
    images, poses, k, scale, _ = inputs_for_seva(work / "inputs" / case)
    with Image.open(work / "supervision" / case / "target.png") as image:
        if image.mode != "RGB" or image.size != (WIDTH, HEIGHT):
            raise ValueError("Unexpected training target")
        target = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 127.5 - 1
    # Both cameras keep their normalized K. Only the raster dimensions change.
    frames = F.interpolate(
        torch.cat((images, target[None])),
        size=TRAIN_HW,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    conditions = padded_conditions(api, frames[:2], poses, k, scale)
    rays = conditions["plucker_coordinate"].to("cuda")
    ref = conditions["cond_frames"][:1].to("cuda")
    with torch.autocast("cuda"):
        reference = ae.encode(ref)
        embedding = clip(ref)
        label = ae.encode(frames[2:].to("cuda"))
    packed = (
        packed_lines(work / "inputs" / case, frames_by_case, TRAIN_HW).to("cuda")
        if frames_by_case is not None
        else None
    )
    return Example(label.float(), conditioning(reference, embedding, rays), packed)


def trainable_parameters(net: nn.Module) -> dict[str, nn.Parameter]:
    params: dict[str, nn.Parameter] = camera_parameters(net)
    net.requires_grad_(False)
    for param in params.values():
        param.requires_grad_(True)
    return params


class CheckpointBlock(nn.Module):
    """Recompute the last blocks in backward, including the first trainable op."""

    def __init__(self, block: nn.Module) -> None:
        super().__init__()
        self.block = block

    def forward(self, x: Tensor, **kwargs: Any) -> Tensor:
        if not torch.is_grad_enabled():
            return self.block(x, **kwargs)
        return checkpoint(self.block, x, use_reentrant=False, **kwargs)


def target_loss(denoised: Tensor, clean: Tensor, sigma: Tensor) -> Tensor:
    if (
        denoised.shape != (FRAMES, *clean.shape[1:])
        or clean.shape[0] != 1
        or sigma.numel() != 1
        or not (sigma.item() > 0)
    ):
        raise ValueError("Invalid target batch or noise scale")
    # D(x, sigma) = x - sigma * predicted_noise. On unobserved slots,
    # (D - clean) / sigma is the difference between actual and predicted noise.
    return ((denoised[1:].float() - clean) / sigma).square().mean()


def predict(
    model: nn.Module, denoiser: Any, pair: Example, step: int, seed: int
) -> tuple[Tensor, Tensor]:
    sigma = denoiser.idx_to_sigma(step)
    generator = torch.Generator(device=pair.target.device).manual_seed(seed)
    noise = torch.randn(
        FRAMES, *pair.target.shape[1:], device=pair.target.device, generator=generator
    )
    noisy = pair.target + sigma * noise
    # The upstream denoiser replaces the observed slot and pops "replace".
    noisy[0].zero_()
    cond = pair.cond.copy()
    if pair.lines is not None:
        cond["dense_vector"] = attach_lines(cond["dense_vector"], pair.lines)
    with torch.autocast("cuda", cache_enabled=False):
        result = denoiser(model, noisy, sigma.expand(FRAMES), cond, num_frames=FRAMES)
    return result, sigma


def save_epoch(
    output: Path,
    step: int,
    params: dict[str, nn.Parameter],
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    manifest_digest: str,
) -> None:
    # Each step's noise is indexed by step number. The order is precomputed.
    path = output / f"epoch-{step // len(FIT_CASES)}.pt"
    tmp = path.with_suffix(".partial")
    if path.exists():
        raise FileExistsError(path)
    torch.save(
        dict(
            step=step,
            seed=SEED,
            seva=SEVA_COMMIT,
            manifest_sha256=manifest_digest,
            camera=snapshot(params),
            optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(),
        ),
        tmp,
    )
    tmp.replace(path)


def run(work: Path, output: Path, *, fit: bool, lines: bool = False) -> None:
    check_device(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    check_attention()
    check_training_set(work, fit=fit)
    manifest_digest = hashlib.sha256(
        (work / "supervision" / "manifest.json").read_bytes()
    ).hexdigest()
    cases = FIT_CASES if fit else TRAIN_CASES
    frames_by_case = None
    frames_digest = None
    if lines:
        data = (work / "frames.json").read_bytes()
        frames_by_case = json.loads(data)
        if not fit or set(frames_by_case) != set(FIT_CASES):
            raise ValueError("Wrong training camera set")
        frames_digest = hashlib.sha256(data).hexdigest()
    plan = schedule(fit)
    components, load_seconds = setup_models(work)
    api, guidance, ae, clip, denoiser = components
    del components
    api.seed_everything(SEED)
    model = guidance.model
    net = model.module
    if lines:
        enable_lines(net)
    params = trainable_parameters(net)
    if sum(p.numel() for p in params.values()) != (318080 if lines else 31360):
        raise ValueError("Camera layer sizes differ from the pinned model")
    initial = snapshot(params)
    start = time.monotonic()
    with torch.no_grad():
        pairs = {
            case: encode(work, case, api, ae, clip, frames_by_case) for case in cases
        }
    # Frozen encoders need not occupy host or GPU memory during backward.
    del ae, clip
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    encode_seconds = time.monotonic() - start
    optimizer = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    results: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "seva": SEVA_COMMIT,
        "seed": SEED,
        "frames": FRAMES,
        "hw": TRAIN_HW,
        "lr": LR,
        "mode": "lines" if lines else ("fit" if fit else "probe"),
        "frames_sha256": frames_digest,
        "manifest_sha256": manifest_digest,
        "inputs": cases,
        "timesteps": [t for _, t in plan],
        "trainable": list(params),
        "load_seconds": load_seconds,
        "encode_seconds": encode_seconds,
        "n_params": sum(p.numel() for p in params.values()),
        "setup": memory(),
    }
    (output / "configuration.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )

    def probe() -> Tensor:
        with torch.no_grad():
            case, timestep = plan[0]
            pred, _ = predict(model, denoiser, pairs[case], timestep, SEED)
            return pred[1:].float().cpu()

    baseline = probe()
    for idx in BLOCKS:
        net.output_blocks[idx] = CheckpointBlock(net.output_blocks[idx])
    steps = []
    for i, (case, timestep) in enumerate(plan):
        pair = pairs[case]
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        pred, sigma = predict(model, denoiser, pair, timestep, SEED + i)
        if not i:
            torch.testing.assert_close(
                pred[1:].detach().float().cpu(), baseline, rtol=1e-4, atol=1e-5
            )
        loss = target_loss(pred, pair.target, sigma)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if any(
            p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.any()
            for p in params.values()
        ):
            raise RuntimeError("Missing, zero or non-finite camera gradient")
        if any(p.grad is not None for p in net.parameters() if not p.requires_grad):
            raise RuntimeError("Unexpected gradient on a frozen parameter")
        norm = nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        if any(not torch.isfinite(p).all() for p in params.values()):
            raise RuntimeError("Non-finite camera weight")
        del pred
        torch.cuda.synchronize()
        row = dict(
            case=case,
            step=i + 1,
            timestep=timestep,
            sigma=sigma.item(),
            loss=loss.item(),
            grad_norm=norm.item(),
            seconds=time.monotonic() - start,
            **memory(),
        )
        steps.append(row)
        print(json.dumps(row), flush=True)
        if fit:
            if (i + 1) % 16 == 0:
                tmp = output / "progress.partial"
                tmp.write_text(json.dumps(steps, allow_nan=False))
                tmp.replace(output / "progress.json")
            if (i + 1) % len(cases) == 0:
                save_epoch(output, i + 1, params, optimizer, scaler, manifest_digest)
        else:
            (output / f"step-{i + 1}.json").write_text(
                json.dumps(row, indent=2, allow_nan=False)
            )
    trained = snapshot(params)
    delta = {k: float((trained[k] - v).abs().max()) for k, v in initial.items()}
    if not all(v > 0 for v in delta.values()):
        raise RuntimeError("Expected all camera tensors to change")
    after = probe()
    if not torch.isfinite(after).all() or torch.equal(after, baseline):
        raise RuntimeError("No finite change on the fixed training example")
    if lines:
        guides = {
            key: float(value[:, 6:].abs().max())
            for key, value in trained.items()
            if key.endswith(".weight")
        }
        if len(guides) != 3 or not all(value > 0 for value in guides.values()):
            raise RuntimeError("Line input weights did not change")
        results["line_max_changes"] = guides
        case, timestep = plan[0]
        pair = pairs[case]
        assert pair.lines is not None
        with torch.no_grad():
            blank = Example(pair.target, pair.cond, torch.zeros_like(pair.lines))
            no_lines, _ = predict(model, denoiser, blank, timestep, SEED)
            difference = (no_lines[1:].float().cpu() - after).abs().max()
            if not torch.isfinite(difference) or difference.item() <= 0:
                raise RuntimeError("Line condition has no effect on the probe")
            results["line_effect_max"] = difference.item()
    path = output / "camera.safetensors"
    tmp = path.with_suffix(".partial")
    save_file(
        trained,
        str(tmp),
        metadata={
            "seva": SEVA_COMMIT,
            "purpose": "camera and projected lines"
            if lines
            else ("camera fine-tuning" if fit else "train probe"),
        },
    )
    tmp.replace(path)
    restore(params, initial)
    if not all(torch.equal(x, initial[k]) for k, x in snapshot(params).items()):
        raise RuntimeError("Failed to reset camera layer weights")
    restore(params, load_file(str(path)))
    if not all(torch.equal(x, trained[k]) for k, x in snapshot(params).items()):
        raise RuntimeError("Reload changed training weights")
    reloaded = probe()
    torch.testing.assert_close(reloaded, after, rtol=1e-4, atol=1e-5)
    results.update(
        steps=steps,
        weight_max_changes=delta,
        output_change_max=float((after - baseline).abs().max()),
        reload_diff_max=float((after - reloaded).abs().max()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        status="verified",
    )
    (output / "training.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )
    print(
        f"Verified {len(steps)} supervised updates and camera checkpoint reload.",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train-probe", action="store_true")
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--train-lines", action="store_true")
    args = parser.parse_args()
    run(
        args.work.resolve(),
        args.output,
        fit=args.train or args.train_lines,
        lines=args.train_lines,
    )
