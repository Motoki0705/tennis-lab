"""Read-only CUDA driver and toolkit probes for installation profiles."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree


@dataclass(frozen=True)
class CudaToolkit:
    home: Path
    arch: str
    nvcc_version: str
    detail: str


def _probe(*command: str) -> str:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"{' '.join(command)}: {error}") from error
    if result.returncode:
        raise RuntimeError(
            f"{' '.join(command)} exited {result.returncode}: "
            f"{(result.stderr or result.stdout).strip()}"
        )
    return result.stdout.strip()


def _cuda_major(version: str) -> int:
    if re.fullmatch(r"[0-9]+\.[0-9]+", version) is None:
        raise RuntimeError(f"Unrecognized CUDA version {version!r}")
    return int(version.split(".", 1)[0])


def check_driver(torch_cuda: str | None) -> str:
    """Check the installed driver through NVML without initializing Torch CUDA."""
    try:
        info = ElementTree.fromstring(_probe("nvidia-smi", "-q", "-x"))  # noqa: S314
        driver, supported = (
            info.findtext("driver_version"),
            info.findtext("cuda_version"),
        )
        if not driver or not supported or not info.findall("gpu"):
            raise RuntimeError(
                "nvidia-smi reported no CUDA-capable GPU or usable driver"
            )
        if torch_cuda is not None and _cuda_major(supported) < _cuda_major(torch_cuda):
            raise RuntimeError(
                f"driver {driver} supports CUDA {supported}, but Torch was built for CUDA {torch_cuda}"
            )
    except (RuntimeError, ElementTree.ParseError) as error:
        raise RuntimeError(
            f"{error}. Check the NVIDIA driver for Linux or the Windows host driver for WSL2; "
            "see docs/installation/README.md#requirements."
        ) from error
    return f"nvidia-smi reports driver {driver}, CUDA {supported}, {len(info.findall('gpu'))} GPU(s)"


def _select_home(explicit: Path | None) -> tuple[Path, str]:
    if explicit is not None:
        return explicit.resolve(), "--cuda-home"
    if value := os.environ.get("CUDA_HOME"):
        return Path(value).resolve(), "CUDA_HOME"
    candidates = {
        path.resolve()
        for path in Path("/usr/local").glob("cuda*")
        if (path / "bin/nvcc").is_file()
    }
    if nvcc := shutil.which("nvcc"):
        candidates.add(Path(nvcc).resolve().parent.parent)
    if len(candidates) != 1:
        found = ", ".join(str(path) for path in sorted(candidates)) or "none"
        raise RuntimeError(
            f"CUDA toolkit candidates: {found}; choose one with --cuda-home DIR or CUDA_HOME."
        )
    return candidates.pop(), "nvcc in PATH or /usr/local/cuda*"


def _select_arch(explicit: str | None) -> tuple[str, str]:
    if explicit is not None:
        value, source = explicit, "--cuda-arch"
    elif configured := os.environ.get("TORCH_CUDA_ARCH_LIST"):
        value, source = configured, "TORCH_CUDA_ARCH_LIST"
    else:
        capabilities = set(
            _probe(
                "nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"
            ).split()
        )
        if len(capabilities) != 1:
            found = ", ".join(sorted(capabilities)) or "none"
            raise RuntimeError(
                f"GPU compute capabilities: {found}; choose the target with --cuda-arch or TORCH_CUDA_ARCH_LIST."
            )
        value, source = capabilities.pop(), "nvidia-smi compute capability"
    arches = value.replace(";", " ").split()
    if not arches or any(
        re.fullmatch(r"[0-9]+\.[0-9]+[af]?(?:\+PTX)?", item) is None for item in arches
    ):
        raise RuntimeError(
            f"Invalid CUDA architecture list {value!r}; use numeric values such as --cuda-arch 8.6."
        )
    return ";".join(arches), source


def select_toolkit(
    torch_cuda: str | None,
    *,
    cuda_home: Path | None = None,
    cuda_arch: str | None = None,
) -> CudaToolkit:
    home, home_source = _select_home(cuda_home)
    compiler = home / "bin/nvcc"
    if not compiler.is_file() or not os.access(compiler, os.X_OK):
        raise RuntimeError(
            f"nvcc missing or not executable: {compiler}. Install the toolkit and specify --cuda-home DIR."
        )
    nvcc = _probe(str(compiler), "--version")
    release = re.search(r"\brelease ([0-9]+\.[0-9]+)\b", nvcc)
    if release is None:
        raise RuntimeError(
            f"Cannot read the toolkit version from {compiler} --version. Specify --cuda-home DIR."
        )
    if torch_cuda is not None and _cuda_major(release[1]) != _cuda_major(torch_cuda):
        raise RuntimeError(
            f"CUDA toolkit {release[1]} at {home} and Torch CUDA {torch_cuda} differ in major version. "
            "Set --cuda-home DIR to a matching toolkit."
        )
    arch, arch_source = _select_arch(cuda_arch)
    architectures = set(_probe(str(compiler), "--list-gpu-arch").split())
    unsupported = [
        item
        for item in arch.split(";")
        if f"compute_{item.removesuffix('+PTX').replace('.', '')}" not in architectures
    ]
    if unsupported:
        raise RuntimeError(
            f"nvcc {release[1]} does not support {', '.join(unsupported)}. Check --cuda-arch and --cuda-home."
        )
    return CudaToolkit(
        home,
        arch,
        nvcc,
        f"CUDA {release[1]} at {home} ({home_source}); "
        f"architectures {arch} ({arch_source})",
    )
