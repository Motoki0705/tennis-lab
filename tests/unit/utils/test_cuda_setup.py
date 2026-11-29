"""Installation probes distinguish the driver, toolkit and target GPU."""

from pathlib import Path

import pytest

from src.utils import cuda_setup

_GPU_QUERY = ("nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits")


def _toolkit(home: Path) -> Path:
    nvcc = home / "bin/nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
    nvcc.chmod(0o755)
    return nvcc


def test_explicit_toolkit_and_arch_override_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "cuda-13.0"
    nvcc = _toolkit(home)
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "missing"))
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "9.9")
    answers = {
        (str(nvcc), "--version"): "Cuda compilation tools, release 13.0, V13.0.88",
        (str(nvcc), "--list-gpu-arch"): "compute_86\ncompute_120",
        _GPU_QUERY: "12.0",
    }
    monkeypatch.setattr(cuda_setup, "_probe", lambda *argv: answers[argv])

    selected = cuda_setup.select_toolkit(
        "13.0", cuda_home=home, cuda_arch="8.6 12.0+PTX"
    )

    assert selected.home == home and selected.arch == "8.6;12.0+PTX"
    assert "--cuda-home" in selected.detail and "--cuda-arch" in selected.detail
    with pytest.raises(RuntimeError, match=r"does not support 8\.0\+PTX"):
        cuda_setup.select_toolkit("13.0", cuda_home=home, cuda_arch="8.0+PTX")


def test_multiple_toolkits_require_a_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CUDA_HOME", raising=False)
    first = _toolkit(tmp_path / "cuda-12.8")
    second = _toolkit(tmp_path / "cuda-13.0")
    monkeypatch.setattr(cuda_setup.shutil, "which", lambda _: str(first))
    monkeypatch.setattr(Path, "glob", lambda *_: iter((second.parent.parent,)))

    with pytest.raises(RuntimeError, match=r"cuda-12\.8.*cuda-13\.0.*--cuda-home"):
        cuda_setup.select_toolkit("13.0")


def test_different_gpu_capabilities_require_a_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "cuda"
    nvcc = _toolkit(home)
    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    answers = {
        (str(nvcc), "--version"): "release 13.0, V13.0.88",
        _GPU_QUERY: "12.0\n8.6",
    }
    monkeypatch.setattr(cuda_setup, "_probe", lambda *argv: answers[argv])

    with pytest.raises(RuntimeError, match=r"12\.0, 8\.6.*--cuda-arch"):
        cuda_setup.select_toolkit("13.0", cuda_home=home)


def test_driver_support_does_not_mask_wrong_toolkit_major(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "cuda"
    nvcc = _toolkit(home)
    answers = {
        (
            "nvidia-smi",
            "-q",
            "-x",
        ): "<nvidia_smi_log><driver_version>610.88</driver_version>"
        "<cuda_version>13.4</cuda_version><gpu/></nvidia_smi_log>",
        (str(nvcc), "--version"): "Cuda compilation tools, release 12.8, V12.8.61",
    }
    monkeypatch.setattr(cuda_setup, "_probe", lambda *argv: answers[argv])

    assert "610.88, CUDA 13.4" in cuda_setup.check_driver("13.0")
    with pytest.raises(RuntimeError, match=r"12\.8.*13\.0.*major.*--cuda-home"):
        cuda_setup.select_toolkit("13.0", cuda_home=home, cuda_arch="12.0")
    with pytest.raises(RuntimeError, match=r"supports CUDA 13\.4.*CUDA 14\.0"):
        cuda_setup.check_driver("14.0")


@pytest.mark.parametrize(
    ("devices", "arches", "missing"),
    [
        ("12.0", "8.6", "12.0"),
        ("12.0", "12.0", None),
        ("12.0", "8.6+PTX", None),
        ("8.9", "8.6", None),
        ("8.0", "8.6", "8.0"),
        ("8.6", "12.0+PTX", "8.6"),
        ("8.9\n12.0", "8.6", "12.0"),
        ("8.9\n12.0", "8.6;12.0", None),
    ],
)
def test_cuda_architecture_list_covers_each_visible_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    devices: str,
    arches: str,
    missing: str | None,
) -> None:
    home = tmp_path / "cuda"
    nvcc = _toolkit(home)
    answers = {
        (str(nvcc), "--version"): "release 13.0, V13.0.88",
        (str(nvcc), "--list-gpu-arch"): "compute_86\ncompute_120",
        _GPU_QUERY: devices,
    }
    monkeypatch.setattr(cuda_setup, "_probe", lambda *argv: answers[argv])

    if missing:
        with pytest.raises(RuntimeError, match="no compatible code") as error:
            cuda_setup.select_toolkit("13.0", cuda_home=home, cuda_arch=arches)
        assert f"GPU compute capability {missing}" in str(error.value)
    else:
        assert (
            cuda_setup.select_toolkit("13.0", cuda_home=home, cuda_arch=arches).arch
            == arches
        )
