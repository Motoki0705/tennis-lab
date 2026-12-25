"""#4894 E004: the fixed conditions shared by extraction, the CPU checks and the read test.

Everything runs on the archived #4891 sources. This checkout's own ``src`` is never imported.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Any
from unittest.mock import patch

OUTPUT = Path(__file__).resolve().parents[1]
SOURCE = OUTPUT / "mono-scene-fm-src"
OFFICIAL = OUTPUT / "vjepa2-official"
CHECKPOINT = OUTPUT / "weights/vjepa2_1_vitl_dist_vitG_384.pt"
REFERENCE = OUTPUT / "reference"
FEATURES = OUTPUT / "features"
TRIAL = OUTPUT / "trial"
READ = OUTPUT / "read"
VITG_PARENT = OUTPUT.parents[1] / "features"

SOURCE_COMMIT = "47e42258354aca6c0559de8258aa56f9caafeae7"
SOURCE_SHA = "2fc6e4195f1dfd158ddb1fe558ee55560c4cf1b91071dafcceb88495acbe3c7a"
OFFICIAL_COMMIT = "204698b45b3712590f06245fbfba32d3be539812"
CHECKPOINT_BYTES = 5_151_198_524
CHECKPOINT_SHA = "7ea9b7cb4a75d10644a8a8d42cff9e177b10dca8f02173f0eaf2b0bed82838c6"
POINTS_SHA = "ac14ff2ae3e880fdb65ea1e64ca6206ae8a26cfac22f97188cec46ac42552759"
LAYERS = 24
WINDOWS = {"l-w64": 64, "l-w32": 32}
CONTROL = "g-w64"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def tree_digest(root: Path) -> str:
    """Paths and contents of the archived package. Bytecode is not part of the archive."""
    result = sha256()
    files = [p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        result.update(f"{path.relative_to(root).as_posix()}\0{digest(path)}\n".encode())
    return result.hexdigest()


def use_source() -> None:
    """Import ``src`` from the pinned archive only."""
    if "src" in sys.modules:
        raise ImportError("src is already imported from another checkout")
    if tree_digest(SOURCE / "src") != SOURCE_SHA:
        raise ValueError(f"{SOURCE} is not commit {SOURCE_COMMIT}. Run prepare.sh")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SOURCE))
    import src

    if [Path(p).resolve() for p in src.__path__] != [(SOURCE / "src").resolve()]:
        raise ImportError(f"Unexpected src package: {list(src.__path__)}")


def check_official() -> None:
    git = ["git", "-C", str(OFFICIAL)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if head != OFFICIAL_COMMIT or subprocess.check_output([*git, "status", "--porcelain"]):
        raise ValueError(f"Unpinned or dirty official code: {OFFICIAL}")


def condition(name: str) -> Any:
    """The archived ``Backbone``: ViT-G as E005 ran it, ViT-L with only the model and window changed."""
    from src.tasks.mono_scene_fm.configuration.flow import FeatureSpec
    from src.tasks.mono_scene_fm.features.backbones import Backbone, backbone

    base = backbone("vjepa")
    if name == CONTROL:
        return base
    spec = FeatureSpec(
        version=f"m001-vjepa21-{name}-v1",
        backbone="vjepa21_vitl16",
        revision=OFFICIAL_COMMIT,
        dim=1024,
        kind=base.spec.kind,
        grid=base.spec.grid,
        frame_stride=base.spec.frame_stride,
    )
    # ``name`` selects the V-JEPA branch of encoders.forward (video tokens, odd tail as an image).
    return Backbone(base.name, spec, WINDOWS[name])


def check_identity(name: str, identity: dict[str, Any]) -> None:
    """Reject another encoder, window or checkpoint even if its directory was renamed."""
    from src.tasks.mono_scene_fm.features.backbones import ENCODERS

    config = condition(name)
    sha = ENCODERS["vjepa"][1] if name == CONTROL else CHECKPOINT_SHA
    expected = dict(config.layout(), model_files_sha256=sha, input_width=768, normalization="ImageNet RGB")
    wrong = {k: identity.get(k) for k, v in expected.items() if identity.get(k) != v}
    if wrong:
        raise ValueError(f"{name}: these are not its features: {wrong}")


def load_vitl(checkpoint: Path = CHECKPOINT) -> Any:
    """encoders._vjepa with vit_large and the EMA weights that the official hub selects for it."""
    import src.utils
    import torch
    from src.tasks.mono_scene_fm.features.encoders import _package

    check_official()
    if checkpoint.stat().st_size != CHECKPOINT_BYTES or digest(checkpoint) != CHECKPOINT_SHA:
        raise ValueError(f"Unexpected checkpoint: {checkpoint}")
    for package in ("src.masks", "app", "app.vjepa_2_1", "app.vjepa_2_1.models"):
        _package(package, OFFICIAL / package.replace(".", "/"))
    with patch.object(src.utils, "__path__", [str(OFFICIAL / "src/utils"), *src.utils.__path__]):
        vit = importlib.import_module("app.vjepa_2_1.models.vision_transformer")
    model = vit.vit_large(
        patch_size=16,
        img_size=(384, 384),
        num_frames=64,
        tubelet_size=2,
        use_sdpa=True,
        use_SiLU=False,
        wide_SiLU=True,
        uniform_power=False,
        use_rope=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
        handle_nonsquare_inputs=True,
    )
    # mmap reads only ema_encoder of the 5.2 GB file, which also holds the predictor and online encoder.
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["ema_encoder"]
    keys = {k.removeprefix("module.").removeprefix("backbone."): v for k, v in state.items()}
    if len(keys) != len(state) or any(v.dtype != torch.float32 for v in keys.values()):
        raise ValueError("Expected unique FP32 encoder weights")
    model.load_state_dict(keys, strict=True)
    return model.eval().requires_grad_(False)
