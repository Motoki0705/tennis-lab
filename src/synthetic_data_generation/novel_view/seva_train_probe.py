"""E003: check supervised camera-layer updates on train-only SEVA pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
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

from .camera_check import TRAIN_CASES, check_device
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
BLOCKS = (9, 10, 11)


@dataclass(frozen=True)
class Example:
    target: Tensor
    cond: dict[str, Tensor]


def check_training_set(work: Path) -> None:
    """Only the separate, hash-pinned training archive may reach this path."""
    inputs = work / "inputs"
    labels = work / "supervision"
    manifest = json.loads((labels / "manifest.json").read_text())
    if sorted(p.name for p in inputs.iterdir()) != list(TRAIN_CASES) or [
        row["case"] for row in manifest
    ] != list(TRAIN_CASES):
        raise ValueError("Expected four train-only pairs")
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
        if not (labels / case / "target.png").is_file():
            raise ValueError("Missing supervision")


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


def encode(work: Path, case: str, api: Any, ae: Any, clip: nn.Module) -> Example:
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
    return Example(label.float(), conditioning(reference, embedding, rays))


def trainable_parameters(net: nn.Module) -> dict[str, nn.Parameter]:
    expected = {
        f"output_blocks.{block}.0.dense_emb_layers.0.{key}"
        for block in BLOCKS
        for key in ("weight", "bias")
    }
    net.requires_grad_(False)
    params = {name: param for name, param in net.named_parameters() if name in expected}
    if set(params) != expected:
        raise ValueError("Incomplete camera parameter set")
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
    with torch.autocast("cuda", cache_enabled=False):
        result = denoiser(
            model, noisy, sigma.expand(FRAMES), pair.cond.copy(), num_frames=FRAMES
        )
    return result, sigma


def restore(params: dict[str, nn.Parameter], state: dict[str, Tensor]) -> None:
    if set(params) != set(state):
        raise ValueError("Unexpected camera tensor names")
    for name, p in params.items():
        x = state[name]
        if x.shape != p.shape or x.dtype != p.dtype or not torch.isfinite(x).all():
            raise ValueError(f"Bad camera tensor: {name}")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(state[name])


def snapshot(params: dict[str, nn.Parameter]) -> dict[str, Tensor]:
    return {
        key: p.detach().to(device="cpu", copy=True).contiguous()
        for key, p in params.items()
    }


def run(work: Path, output: Path) -> None:
    check_device(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    check_attention()
    check_training_set(work)
    components, load_seconds = setup_models(work)
    api, guidance, ae, clip, denoiser = components
    del components
    api.seed_everything(SEED)
    model = guidance.model
    net = model.module
    params = trainable_parameters(net)
    if sum(p.numel() for p in params.values()) != 31360:
        raise ValueError("Camera layer sizes differ from the pinned model")
    initial = snapshot(params)
    start = time.monotonic()
    with torch.no_grad():
        pairs = [encode(work, case, api, ae, clip) for case in TRAIN_CASES]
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
        "inputs": TRAIN_CASES,
        "timesteps": TIMESTEPS,
        "trainable": list(params),
        "load_seconds": load_seconds,
        "encode_seconds": encode_seconds,
        "n_params": sum(p.numel() for p in params.values()),
        "setup": memory(),
    }
    print(json.dumps(results), flush=True)

    def probe() -> Tensor:
        with torch.no_grad():
            pred, _ = predict(model, denoiser, pairs[0], TIMESTEPS[0], SEED)
            return pred[1:].float().cpu()

    baseline = probe()
    for idx in BLOCKS:
        net.output_blocks[idx] = CheckpointBlock(net.output_blocks[idx])
    steps = []
    for i, (case, pair, timestep) in enumerate(
        zip(TRAIN_CASES, pairs, TIMESTEPS, strict=True)
    ):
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
    path = output / "camera.safetensors"
    tmp = path.with_suffix(".partial")
    save_file(
        trained, str(tmp), metadata={"seva": SEVA_COMMIT, "purpose": "train probe"}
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
    print("Verified four supervised updates and camera checkpoint reload.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.work.resolve(), args.output)
