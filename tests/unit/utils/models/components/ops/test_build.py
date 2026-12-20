"""Tests for root setup.py CUDA source preparation."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from src.utils.models.components.ops import build as build_module

_LEGACY_DISPATCH = "AT_DISPATCH_FLOATING_TYPES(value.type(),"
_MODERN_DISPATCH = "AT_DISPATCH_FLOATING_TYPES(value.scalar_type(),"


def test_enabled_build_emits_only_the_dino_extension(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch.utils import cpp_extension

    source = tmp_path / "third_party_src"
    cuda_source = source / "cuda/ms_deform_attn_cuda.cu"
    cuda_source.parent.mkdir(parents=True)
    cuda_source.write_text(f"{_LEGACY_DISPATCH}\n{_LEGACY_DISPATCH}\n")
    (source / "ms_deform_attn.h").write_text("")
    destination = tmp_path / "build_src"
    required: list[None] = []
    build_paths = SimpleNamespace(
        source=source,
        destination=destination,
        require_inputs=lambda: required.append(None),
    )
    captured: list[dict[str, object]] = []

    def fake_cuda_extension(**kwargs: object) -> dict[str, object]:
        captured.append(kwargs)
        return kwargs

    monkeypatch.setattr(build_module, "_enabled_build_paths", lambda: build_paths)
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", str(tmp_path))
    monkeypatch.setattr(cpp_extension, "CUDAExtension", fake_cuda_extension)

    extensions = build_module.get_extensions()

    assert required == [None]
    assert extensions == captured
    assert [extension["name"] for extension in captured] == [
        "MultiScaleDeformableAttention"
    ]
    assert captured[0]["sources"] == [
        str(destination / "vision.cpp"),
        str(destination / "cpu/ms_deform_attn_cpu.cpp"),
        str(destination / "cuda/ms_deform_attn_cuda.cu"),
    ]


def test_operation_loader_rejects_preloaded_module_from_another_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_root = tmp_path / "configured-project"
    unexpected_module = ModuleType("src.utils.configuration.operations")
    unexpected_module.__file__ = str(tmp_path / "other-project/operations.py")
    monkeypatch.setitem(
        sys.modules,
        "src.utils.configuration.operations",
        unexpected_module,
    )

    with pytest.raises(RuntimeError, match="unexpected module path"):
        build_module._load_operations(expected_root)


def test_prepare_dino_ops_sources_patches_copy_only(tmp_path: Path) -> None:
    source = tmp_path / "third_party_src"
    cuda_source = source / "cuda/ms_deform_attn_cuda.cu"
    cuda_source.parent.mkdir(parents=True)
    original = f"{_LEGACY_DISPATCH}\n{_LEGACY_DISPATCH}\n"
    original += "value.type().is_cuda();\n"
    cuda_source.write_text(original)
    (source / "ms_deform_attn.h").write_text("value.type().is_cuda();\n")
    destination = tmp_path / "build_src"

    result = build_module._prepare_dino_ops_sources(source, destination)

    assert result == destination
    assert cuda_source.read_text() == original
    generated = (destination / "cuda/ms_deform_attn_cuda.cu").read_text()
    assert _LEGACY_DISPATCH not in generated
    assert generated.count(_MODERN_DISPATCH) == 2
    assert ".type().is_cuda()" not in generated
    assert (source / "ms_deform_attn.h").read_text() == "value.type().is_cuda();\n"
    assert (destination / "ms_deform_attn.h").read_text() == "value.is_cuda();\n"


def test_prepare_dino_ops_sources_requires_initialized_submodule(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="configured DINO external asset"):
        build_module._prepare_dino_ops_sources(
            tmp_path / "missing",
            tmp_path / "build",
        )


def test_enabled_build_rejects_missing_config_before_loading_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(build_module.BUILD_CUDA_OPS, "1")
    monkeypatch.delenv(build_module.DINO_OPS_BUILD_CONFIG, raising=False)
    with pytest.raises(ValueError, match="TENNIS_LAB_DINO_OPS_BUILD_CONFIG is required"):
        build_module.get_extensions()
