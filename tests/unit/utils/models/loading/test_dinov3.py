"""Tests for DINOv3 dynamic-output boundary validation."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

from src.utils.models.loading import require_dinov3_patch_tokens

pytestmark = pytest.mark.unit


def test_hub_import_uses_the_verified_attention_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.submodules.models.dino import extension
    from src.utils.models.loading import dinov3

    # Torch Hub imports the whole hubconf before resolving the backbone name.
    # The pinned DINOv3 hub reaches this bare import through its segmentor.
    name = "MultiScaleDeformableAttention"
    (tmp_path / f"{name}.py").write_text("input_width = 1\n")
    repository = tmp_path / "hub"
    repository.mkdir()
    (repository / "hubconf.py").write_text(
        f"from {name} import input_width\n"
        "from torch.nn import Linear\n"
        "def tiny(pretrained=False):\n"
        "    return Linear(input_width, 2)\n"
    )
    configured = ModuleType(name)
    configured.__dict__["input_width"] = 3
    monkeypatch.setitem(sys.modules, name, configured)
    monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("TENNIS_LAB_DINO_EXTENSION", str(tmp_path / f"{name}.so"))

    def load_verified() -> ModuleType:
        assert name not in sys.modules
        monkeypatch.setitem(sys.modules, name, configured)
        return configured

    monkeypatch.setattr(extension, "load_dino_extension", load_verified)

    backbone = dinov3._guarded_hub_load(repository, "tiny")

    assert isinstance(backbone, torch.nn.Linear)
    assert backbone.in_features == 3
    assert sys.modules[name] is configured


@pytest.mark.parametrize("layout", ["package", "nested", "broken", "cycle"])
def test_unverifiable_directory_symlinks_stop_before_model_creation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str) -> None:
    from src.utils.models.loading.dinov3 import (
        dinov3_source_assets,
        load_dinov3_backbone,
    )

    repository = tmp_path / "repository"
    repository.mkdir()
    (repository / "hubconf.py").write_text("# valid hub stub\n")
    target = tmp_path / "implementation"
    if layout != "broken":
        target.mkdir()
        (target / "backend.py").write_text("# implementation\n")
    link = repository / "dinov3"
    if layout == "nested":
        link.mkdir()
        link = link / "hub"
    link.symlink_to(repository if layout == "cycle" else target, target_is_directory=True)
    checkpoint = tmp_path / "weights.pt"
    torch.save({}, checkpoint)
    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid source layout reached model construction")
    monkeypatch.setattr(torch.hub, "load", forbidden)
    with pytest.raises(ValueError, match="symlink"):
        dinov3_source_assets(repository)
    with pytest.raises(ValueError, match="symlink"):
        load_dinov3_backbone(repository_path=repository, checkpoint_path=checkpoint, backbone_name="tiny", strict=True)


def test_require_dinov3_patch_tokens_accepts_exact_contract() -> None:
    tokens = torch.randn(2, 16, 8)

    result = require_dinov3_patch_tokens(
        {"x_norm_patchtokens": tokens},
        expected_batch_size=2,
        expected_num_tokens=16,
        expected_embed_dim=8,
    )

    assert result is tokens


@pytest.mark.parametrize(
    ("outputs", "error", "message"),
    [
        ([], TypeError, "must return a mapping"),
        ({}, KeyError, "missing required"),
        ({"x_norm_patchtokens": []}, TypeError, "must be a tensor"),
        ({"x_norm_patchtokens": torch.randn(2, 8)}, ValueError, "shape"),
        ({"x_norm_patchtokens": torch.randn(1, 16, 8)}, ValueError, "batch size"),
        ({"x_norm_patchtokens": torch.randn(2, 15, 8)}, ValueError, "token count"),
        ({"x_norm_patchtokens": torch.randn(2, 16, 7)}, ValueError, "embedding width"),
    ],
)
def test_require_dinov3_patch_tokens_rejects_contract_violations(
    outputs: object,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        require_dinov3_patch_tokens(
            outputs,
            expected_batch_size=2,
            expected_num_tokens=16,
            expected_embed_dim=8,
        )
