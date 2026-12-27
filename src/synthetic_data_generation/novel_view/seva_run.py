"""Run SEVA v1.1 on one reference at a time, using the pinned upstream sampler."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import subprocess
import sys
import time
from importlib import import_module, metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.synthetic_data_generation.novel_view.camera_check import check_device
from src.synthetic_data_generation.novel_view.camera_weights import (
    FT_CHECKPOINTS,
    load_camera_weights,
)
from src.synthetic_data_generation.novel_view.line_condition import (
    attach_lines,
    enable_lines,
    packed_lines,
)
from src.synthetic_data_generation.novel_view.sources import SEVA_COMMIT

WIDTH, HEIGHT = 1024, 576
SEED, STEPS = 42, 50
FRAMES = 21
TRIAL_GAINS = {
    "baseline": 1.0,
    "small-angle": 1.35,
    "web": 1.0,
    "ft-512": 1.0,
    "ft-lines-512": 1.0,
}
VALIDATION_FRAMES_SHA256 = (
    "cf29fb86ac66d684b6ea059e11e7e45541c644e8182063afac66c326925ce6dc"
)


def trial_cases(inputs: Path, trial: str) -> list[Path]:
    """Check the frozen camera pairs before fetching the weights."""
    if trial not in TRIAL_GAINS:
        raise ValueError(f"Unknown trial {trial}")
    cases = sorted(inputs.iterdir())
    if trial == "web":
        if [p.name for p in cases] != ["W00"]:
            raise ValueError("Expected only the registered web photo W00")
    elif [p.name for p in cases] != [f"B0{i}-{j}" for i in range(4) for j in range(2)]:
        raise ValueError("Expected the eight registered pairs")
    selected = []
    for folder in cases:
        scene = json.loads((folder / "scene.json").read_text())
        (ref,) = scene["contexts"]
        (target,) = scene["targets"]
        rotation = np.asarray(ref["c2w"])[:3, :3].T @ np.asarray(target["c2w"])[:3, :3]
        cosine = (np.trace(rotation) - 1) / 2
        small = trial == "web" or folder.name.endswith("-0")
        expected = 8 if small else 21
        if not math.isclose(math.degrees(math.acos(cosine)), expected, abs_tol=0.1):
            raise ValueError(f"Unexpected camera angle for {folder.name}")
        if trial != "small-angle" or small:
            selected.append(folder)
    return selected


def inputs_for_seva(
    folder: Path, trial: str = "baseline"
) -> tuple[Tensor, Tensor, Tensor, float, float]:
    spec = json.loads((folder / "scene.json").read_text())
    (ref,) = spec["contexts"]
    (target,) = spec["targets"]
    if (
        spec["convention"] != "opencv"
        or ref["image"] != "reference.png"
        or target["size"] != [WIDTH, HEIGHT]
        or "image" in target
    ):
        raise ValueError("Unexpected camera convention or target input")
    with Image.open(folder / "reference.png") as image:
        if image.size != (WIDTH, HEIGHT) or image.mode != "RGB":
            raise ValueError("Unexpected reference size or channels")
        rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255 * 2 - 1
    images = torch.stack((rgb, torch.ones_like(rgb)))
    k = torch.tensor([ref["K"], target["K"]], dtype=torch.float32)
    k[:, 0] /= WIDTH
    k[:, 1] /= HEIGHT
    poses = torch.tensor([ref["c2w"], target["c2w"]], dtype=torch.float32)[:, :3]
    baseline = float(torch.linalg.vector_norm(poses[1, :, 3] - poses[0, :, 3]))
    depth = float(ref["near_depth"])
    if not (
        math.isfinite(depth)
        and depth > 0
        and math.isfinite(baseline)
        and baseline > 1e-4
    ):
        raise ValueError("Need a finite positive reference depth and camera baseline")
    # Upstream divides by half the baseline for two views. Only the model's
    # translation scale changes, leaving the physical target pose untouched.
    base_scale = baseline / depth
    return images, poses, k, base_scale, base_scale * TRIAL_GAINS[trial]


def select_target(samples: Tensor, frames: int) -> Tensor:
    if samples.shape != (frames, 3, HEIGHT, WIDTH) or frames < 2:
        raise ValueError("Unexpected number or shape of frames")
    return samples[1]


def target_rgb(samples: Tensor, frames: int = 2) -> Image.Image:
    return decoded_image(select_target(samples, frames))


def decoded_image(sample: Tensor) -> Image.Image:
    if sample.shape != (3, HEIGHT, WIDTH) or not torch.isfinite(sample).all():
        raise ValueError("Expected one finite RGB image")
    pixels = (
        (((sample.detach().cpu().permute(1, 2, 0) + 1) / 2) * 255)
        .clamp(0, 255)
        .byte()
        .numpy()
    )
    if not np.any(pixels != pixels[0, 0]):
        raise ValueError("Generated a constant target")
    return Image.fromarray(pixels)


def clipped_fraction(image: Image.Image) -> float:
    pixels = np.asarray(image)
    return float(((pixels == 0) | (pixels == 255)).any(axis=2).mean())


def memory() -> dict[str, int]:
    return {
        "host_peak_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def fetch_weights(root: Path) -> None:
    assets = json.loads(Path(__file__).with_name("seva_assets.json").read_text())
    for name, asset in assets.items():
        location = root / name
        location.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                ".agents/skills/tennis-drive/scripts/drive.py",
                "download",
                asset["drive"],
                str(location),
            ],
            check=True,
        )
        with location.open("rb") as handle:
            if (
                location.stat().st_size != asset["size"]
                or hashlib.file_digest(handle, "sha256").hexdigest() != asset["sha256"]
            ):
                raise ValueError(f"Invalid weight file {name}")


def patch_source(root: Path, weights: Path) -> None:
    """On a disposable checkout, select local weights, T4 attention and headless inference."""
    changes = {
        "modules/autoencoder.py": (
            '"stabilityai/stable-diffusion-2-1-base"',
            repr(str(weights / "sd21")),
        ),
        "modules/conditioner.py": (
            'pretrained="laion2b_s32b_b79k"',
            f"pretrained={str(weights / 'open_clip_model.safetensors')!r}",
        ),
        # Keep only the denoiser resident. CLIP and the VAE can fit together
        # on the host while we sample the longer sequence on the GPU.
        "eval.py": (
            "        unload_model(model)\n",
            "        # Denoiser remains on device.\n",
        ),
        "modules/transformer.py": (
            "with sdpa_kernel(SDPBackend.FLASH_ATTENTION):",
            "with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):",
        ),
        "sampling.py": ("import gradio as gr\n", ""),
    }
    for relative, (old, new) in changes.items():
        path = root / "seva" / relative
        source = path.read_text()
        if source.count(old) != 1:
            raise ValueError(f"Unexpected upstream source in {relative}")
        if relative == "sampling.py":
            source = "from __future__ import annotations\n" + source
        path.write_text(source.replace(old, new))


class SequentialGuidance(torch.nn.Module):
    """Call the two independent halves of upstream CFG one at a time."""

    def __init__(self, model: torch.nn.Module, *, lines: Tensor | None = None) -> None:
        super().__init__()
        self.model = model
        self.lines = lines

    def forward(
        self, x: Tensor, t: Tensor, c: dict[str, Tensor], num_frames: int
    ) -> Tensor:
        if any(v.shape[0] != 2 * num_frames for v in (x, t, *c.values())):
            raise ValueError("Mismatched guidance batches")
        predictions = []
        for offset in (0, num_frames):
            rows = slice(offset, offset + num_frames)
            half = {k: v[rows] for k, v in c.items()}
            if self.lines is not None:
                half["dense_vector"] = attach_lines(half["dense_vector"], self.lines)
            predictions.append(
                self.model(
                    x[rows],
                    t[rows],
                    half,
                    num_frames=num_frames,
                )
            )
        return torch.cat(predictions)


def initialize(weights: Path) -> tuple[Any, ...]:
    api = import_module("seva.eval")
    model = import_module("seva.model")
    with torch.device("meta"):
        net = model.Seva(model.SevaParams())
    state = import_module("safetensors.torch").load_file(
        str(weights / "modelv1.1.safetensors"), device="cpu"
    )
    net.load_state_dict(state, strict=True, assign=True)
    api.set_lowvram_mode(True)
    net.eval().to("cuda")
    del state
    autoencoder = (
        import_module("seva.modules.autoencoder").AutoEncoder(chunk_size=1).to("cuda")
    )
    conditioner = import_module("seva.modules.conditioner").CLIPConditioner().to("cuda")
    denoiser = import_module("seva.sampling").DiscreteDenoiser(
        num_idx=1000, device="cuda"
    )
    return (
        api,
        SequentialGuidance(model.SGMWrapper(net)),
        autoencoder,
        conditioner,
        denoiser,
    )


def padded_conditions(
    api: Any, images: Tensor, poses: Tensor, k: Tensor, scale: float
) -> dict[str, Tensor]:
    refs, targets, ref_map, target_map = api.pad_indices(
        [0], [1], FRAMES, padding_mode="last"
    )
    if refs != [0] or targets != list(range(1, FRAMES)):
        raise ValueError("Unexpected SEVA frame order")
    padded = [
        api.assemble(x[:1], x[1:], ref_map, target_map) for x in (images, poses, k)
    ]
    # Only the two actual cameras define the centre and scale.
    conditions = api.get_value_dict(
        padded[0], refs, padded[1], padded[2], refs + targets, poses, scale
    )
    if (
        conditions["cond_frames_mask"].tolist() != [True] + [False] * (FRAMES - 1)
        or not conditions["camera_mask"].all()
    ):
        raise ValueError("Invalid conditioning mask")
    return dict(conditions)


def validation_lines(path: Path, cases: list[Path]) -> dict[str, Tensor]:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != VALIDATION_FRAMES_SHA256:
        raise ValueError("Unexpected validation court frame digest")
    frames = json.loads(data)
    if set(frames) != {case.name for case in cases}:
        raise ValueError("Wrong validation camera set")
    return {case.name: packed_lines(case, frames, (HEIGHT, WIDTH)) for case in cases}


def generate(
    folder: Path,
    components: tuple[Any, ...],
    trial: str,
    *,
    lines: Tensor | None = None,
) -> tuple[Image.Image, float, float]:
    if (trial == "ft-lines-512") != (lines is not None):
        raise ValueError("Line condition and trial disagree")
    api, model, ae, clip, denoiser = components
    if lines is not None:
        # Scope the hint to this request. The frozen sampler keeps six ray
        # channels in concat, and both guidance halves see the same geometry.
        model = SequentialGuidance(model.model, lines=lines.to("cuda"))
    images, poses, k, base_scale, scale = inputs_for_seva(folder, trial)
    api.seed_everything(SEED)
    conditions = padded_conditions(api, images.to("cuda"), poses, k, scale)
    (sampler,) = api.create_samplers(1, denoiser.discretization, [FRAMES], STEPS, 1.2)
    samples = api.do_sample(
        model, ae, clip, denoiser, sampler, conditions, HEIGHT, WIDTH, 4, 8, FRAMES, 2.0
    )
    return target_rgb(samples, FRAMES), base_scale, scale


def check_attention() -> None:
    """Test the selected kernel on the real T4 before fetching model files."""
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    q, k, v = (
        torch.randn((2, 4, n, 64), device="cuda", dtype=torch.float16, generator=rng)
        for n in (32, 16, 16)
    )
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        observed = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    expected = ((q.float() @ k.float().transpose(-2, -1)) / 8).softmax(-1) @ v.float()
    torch.testing.assert_close(observed.float(), expected, rtol=0.005, atol=0.002)
    print("T4 SDPA efficient attention verified", flush=True)


def setup_models(work: Path) -> tuple[tuple[Any, ...], float]:
    assets = work / "weights"
    root = work / "upstream"
    fetch_weights(assets)
    patch_source(root, assets)
    sys.path.insert(0, str(root))
    start = time.monotonic()
    components = initialize(assets)
    torch.cuda.synchronize()
    return components, time.monotonic() - start


def run(work: Path, output: Path, trial: str) -> None:
    check_device(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    check_attention()
    cases = trial_cases(work / "inputs", trial)
    output.mkdir(parents=True, exist_ok=True)
    camera_file = work / "camera.safetensors"
    checkpoint = FT_CHECKPOINTS.get(trial)
    with_lines = trial == "ft-lines-512"
    hints = validation_lines(work / "frames.json", cases) if with_lines else None
    if checkpoint is not None:
        subprocess.run(
            [
                ".agents/skills/tennis-drive/scripts/drive.py",
                "download",
                checkpoint[0],
                str(camera_file),
            ],
            check=True,
        )
    components, load_seconds = setup_models(work)
    if checkpoint is not None:
        started = time.monotonic()
        net = components[1].model.module
        if with_lines:
            enable_lines(net)
        load_camera_weights(net, camera_file, checkpoint[1], lines=with_lines)
        load_seconds += time.monotonic() - started
    info = {
        "trial": trial,
        "camera_checkpoint_sha256": checkpoint[1] if checkpoint else None,
        "frames_sha256": VALIDATION_FRAMES_SHA256 if with_lines else None,
        "camera_scale_gain": TRIAL_GAINS[trial],
        "cases": [p.name for p in cases],
        "seed": SEED,
        "steps": STEPS,
        "cfg": 2.0,
        "cfg_min": 1.2,
        "commit": SEVA_COMMIT,
        "load_seconds": load_seconds,
        "load_memory": memory(),
        "frames": FRAMES,
        "padding": "last",
        "output_index": 1,
        "sequential_guidance": True,
        "offload": ["vae", "clip"],
        "gpu": torch.cuda.get_device_name(),
        "attention": "SDPBackend.EFFICIENT_ATTENTION",
        "capability": torch.cuda.get_device_capability(),
        "packages": {
            name: metadata.version(name)
            for name in (
                "torch",
                "torchvision",
                "diffusers",
                "open-clip-torch",
                "kornia",
                "safetensors",
            )
        },
    }
    (output / "run.json").write_text(json.dumps(info, indent=2))
    # A round trip of the first reference isolates the VAE from
    # target generation. The sampler resets its seed before every request.
    frames, *_ = inputs_for_seva(cases[0])
    ae = components[2]
    with torch.inference_mode(), torch.autocast("cuda"):
        recon = ae.decode(ae.encode(frames[:1].to("cuda")))
    check = decoded_image(recon[0])
    check.save(output / "reference-reconstruction.png")
    print(
        json.dumps({"vae_reference_clipped": clipped_fraction(check), **memory()}),
        flush=True,
    )
    del recon, frames
    severe: list[bool] = []
    for folder in cases:
        target = output / f"{folder.name}.png"
        if target.exists():
            raise FileExistsError(target)
        print(json.dumps({"starting": folder.name, **memory()}), flush=True)
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        hint = hints[folder.name] if hints is not None else None
        image, base_scale, scale = generate(folder, components, trial, lines=hint)
        torch.cuda.synchronize()
        result = {
            "id": folder.name,
            "line_sha256": hashlib.sha256(hint.numpy().tobytes()).hexdigest()
            if hint is not None
            else None,
            "seconds": time.monotonic() - start,
            "base_scale": base_scale,
            "scale": scale,
            "clipped_fraction": clipped_fraction(image),
            **memory(),
        }
        tmp = target.with_suffix(".part")
        image.save(tmp, format="PNG")
        tmp.replace(target)
        (output / f"{folder.name}.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        if len(severe) < 2:
            severe.append(clipped_fraction(image) >= 0.40)
            if severe == [True, True]:
                raise RuntimeError(
                    "Exploration stop: both initial targets are severely clipped"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trial", choices=tuple(TRIAL_GAINS), default="baseline")
    args = parser.parse_args()
    run(args.work.resolve(), args.output, args.trial)
