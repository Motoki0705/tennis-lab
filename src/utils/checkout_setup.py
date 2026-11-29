"""Common development environment diagnostics and setup logging."""

from __future__ import annotations

import importlib.util
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from src.utils.cuda_setup import check_driver, check_torch_devices


@dataclass(frozen=True)
class Diagnostic:
    label: str
    detail: str
    status: Literal["ok", "warning", "error"] = "ok"


@dataclass(frozen=True)
class TorchBuild:
    version: str
    cuda: str | None

    def matches(self, *, cuda: bool) -> bool:
        if cuda:
            return self.cuda is not None
        return self.cuda is None and self.version.endswith("+cpu")


def write_text_atomic(path: Path, content: str) -> None:
    with NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class SetupLog:
    repo: Path
    directory: Path

    def run(
        self,
        name: str,
        command: Sequence[str],
        *,
        environment: Mapping[str, str] | None = None,
    ) -> Path:
        log = self.directory / f"{name}.log"
        print(f"[{name}] {shlex.join(command)} (log {log})", flush=True)
        with log.open("w", encoding="utf-8") as output:
            result = subprocess.run(
                command,
                cwd=self.repo,
                env=environment,
                stdout=output,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode:
            raise RuntimeError(f"{name} exited {result.returncode}; see {log}.")
        return log


def diagnose_development(
    repo: Path, profile: str
) -> tuple[list[Diagnostic], TorchBuild | None]:
    results = []
    actual = Path(sys.prefix).resolve()
    expected = (repo / ".venv").resolve()
    results.append(
        Diagnostic("Virtual environment", str(actual))
        if actual == expected
        else Diagnostic(
            "Virtual environment",
            f"using {actual}; run with {repo / '.venv/bin/python'}",
            "error",
        )
    )
    version = (repo / ".python-version").read_text(encoding="utf-8").strip()
    actual_version = sys.version.split()[0]
    version_status: Literal["ok", "error"] = (
        "ok"
        if actual_version == version or actual_version.startswith(f"{version}.")
        else "error"
    )
    results.append(
        Diagnostic(
            "Python", f"{actual_version} (checkout pin {version})", version_status
        )
    )
    for command in ("git", "uv"):
        location = shutil.which(command)
        results.append(
            Diagnostic(command, location)
            if location
            else Diagnostic(
                command,
                "not found on PATH; see docs/installation/README.md#requirements",
                "error",
            )
        )
    for module in ("spin", "pytest", "ruff", "mypy", "pre_commit"):
        results.append(
            Diagnostic(module, "available")
            if importlib.util.find_spec(module)
            else Diagnostic(
                module,
                f"missing; run bash .spin/bootstrap.sh --profile {profile}",
                "error",
            )
        )
    try:
        import torch

        build = TorchBuild(str(torch.__version__), torch.version.cuda)
    except (ImportError, OSError, RuntimeError) as error:
        results.append(
            Diagnostic(
                "PyTorch",
                f"{error}; run bash .spin/bootstrap.sh --profile {profile}",
                "error",
            )
        )
        return results, None
    results.append(Diagnostic("PyTorch", f"{build.version}, CUDA build={build.cuda}"))
    return results, build


def diagnose_lockfile(repo: Path) -> Diagnostic:
    """Check the locked inputs without syncing or using a persistent uv cache."""
    try:
        result = subprocess.run(
            [
                "uv",
                "lock",
                "--check",
                "--offline",
                "--no-cache",
                "--no-python-downloads",
                "--no-build",
                "--project",
                str(repo),
                "--python",
                sys.executable,
            ],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        return Diagnostic("Lockfile", str(error), "error")
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        return Diagnostic(
            "Lockfile", f"uv lock --check exited {result.returncode}. {detail}", "error"
        )
    return Diagnostic("Lockfile", "uv.lock matches pyproject.toml")


def diagnose_cuda(build: TorchBuild | None) -> list[Diagnostic]:
    checks = []
    try:
        checks.append(
            Diagnostic("NVIDIA driver", check_driver(build.cuda if build else None))
        )
    except RuntimeError as error:
        checks.append(Diagnostic("NVIDIA driver", str(error), "error"))
    if build is not None and build.cuda is not None:
        try:
            checks.append(Diagnostic("Torch CUDA devices", check_torch_devices()))
        except RuntimeError as error:
            checks.append(Diagnostic("Torch CUDA devices", str(error), "error"))
    return checks
