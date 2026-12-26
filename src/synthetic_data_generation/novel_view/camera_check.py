"""Check both public ray encoders on a common pixel grid, without model weights."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import torch
from torch import Tensor
from torch.nn.functional import pixel_shuffle

TRAIN_CASES = tuple(f"B0{i}-train-{j}" for i in range(2) for j in range(2))
FIT_CASES = tuple(f"B0{i}-train-{j:02d}" for i in range(2) for j in range(64))


def ray_samples(poses: Tensor, k: Tensor, xy: Tensor) -> Tensor:
    """Analytic unit directions and line moments in the reference frame, metres."""
    pixels = torch.cat([xy, torch.ones_like(xy[:, :1])], dim=1)
    rays = torch.linalg.solve(k, pixels.T).transpose(1, 2)
    rays = rays @ poses[:, :3, :3].transpose(1, 2) @ poses[0, :3, :3]
    rays = rays / rays.norm(dim=2, keepdim=True)
    origin = (poses[:, :3, 3] - poses[0, :3, 3]) @ poses[0, :3, :3]
    return torch.cat([rays, torch.linalg.cross(origin[:, None, :], rays)], dim=2)


def load_source(path: Path, digest: str) -> ModuleType:
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected upstream revision for {path}")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    return source


def compare(scene: Path, seva: ModuleType, viewnext: ModuleType) -> dict[str, float]:
    s = json.loads(scene.read_text())
    if s["convention"] != "opencv":
        raise ValueError("Expected OpenCV cameras")
    (ref,) = s["contexts"]
    (target,) = s["targets"]
    w, h = target["size"]
    poses = torch.tensor(
        [ref["c2w"], target["c2w"]], device="cuda", dtype=torch.float64
    )
    k = torch.tensor([ref["K"], target["K"]], device="cuda", dtype=torch.float64)
    # Compare the unnormalised physical camera inputs to isolate convention errors.
    normalized = k.float()
    normalized[:, 0] /= w
    normalized[:, 1] /= h
    w2c = torch.linalg.inv(poses.float())
    a = seva.get_plucker_coordinates(
        w2c[0], w2c, normalized, target_size=(h // 8, w // 8)
    )
    relative = torch.linalg.solve(poses[0], poses)
    b = pixel_shuffle(
        viewnext.plucker_features(relative.float(), k.float(), h, w, normalize=False),
        16,
    )
    result = {}
    for method, rays, step in (("seva", a, 8), ("viewnext", b, 1)):
        # Check the four extremes and interior positions at each native stride.
        width, height = w // step, h // step
        x = torch.tensor(
            [0, width - 1, 0, width - 1, width // 2, width // 3], device="cuda"
        )
        y = torch.tensor(
            [0, 0, height - 1, height - 1, height // 2, height // 4], device="cuda"
        )
        points = (torch.stack([x, y], dim=1).double() + 0.5) * step
        expected = ray_samples(poses, k, points)
        observed = rays[:, :, y, x].transpose(1, 2).double()
        torch.testing.assert_close(observed, expected, atol=5e-5, rtol=0)
        result[method] = float((observed - expected).abs().max())
    return result


def check_device(name: str, capability: tuple[int, int]) -> None:
    if name not in {"Tesla T4", "NVIDIA T4", "NVIDIA Tesla T4"} or capability != (7, 5):
        raise RuntimeError(f"Expected T4 (7.5), found {name} {capability}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("upstream", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--web", action="store_true")
    mode.add_argument("--train-probe", action="store_true")
    mode.add_argument("--train", action="store_true")
    args = parser.parse_args()
    check_device(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    seva = load_source(
        args.upstream / "upstream/seva/geometry.py",
        "d10a77689fbb7b821fc979a4e21e053ca2a65fdb7d6d88a295f2455488cc14ab",
    )
    viewnext = load_source(
        args.upstream / "viewnext/diffsynth/nvs/cameras.py",
        "a33716f690c554f110f668252e685c2387e1c4c53ac99b0fd6188660ac5b97bf",
    )
    cases = sorted(args.inputs.glob("*/scene.json"))
    expected = [f"B0{i}-{j}" for i in range(4) for j in range(2)]
    if args.web:
        expected = ["W00"]
    if args.train_probe:
        expected = list(TRAIN_CASES)
    if args.train:
        expected = list(FIT_CASES)
    if [p.parent.name for p in cases] != expected:
        raise ValueError("Missing or extra case")
    print(json.dumps({p.parent.name: compare(p, seva, viewnext) for p in cases}))
