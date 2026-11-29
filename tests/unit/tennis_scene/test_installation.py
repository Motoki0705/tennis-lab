"""Build and scene diagnostics qualify installed artifacts without CUDA execution."""

import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from src.tennis_scene import installation
from src.utils.checkout_setup import SetupLog, TorchBuild
from src.utils.cuda_setup import CudaToolkit


def test_dino_build_reuse_qualifies_sources_metadata_and_loaded_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path
    home = repo / "toolkit"
    nvcc = home / "bin/nvcc"
    source = repo / "third_party/DINO/models/dino/ops/src/vision.cpp"
    for path in (nvcc, source, *(repo / name for name in installation._BUILD_SOURCES)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name, encoding="utf-8")
    monkeypatch.setattr(
        installation, "_pinned_submodules", lambda _: {"third_party/DINO": "a" * 40}
    )
    built, verified = [], []
    torch = TorchBuild("2.14.1+cu130", "13.0")
    toolkit = CudaToolkit(home, "12.0", "release 13.0", "")

    def run(
        _log: SetupLog,
        name: str,
        command: Sequence[str],
        *,
        environment: Mapping[str, str],
    ) -> None:
        if name.startswith("validate-dino-"):
            verified.append(Path(environment["TENNIS_LAB_DINO_EXTENSION"]))
            assert environment["CUDA_VISIBLE_DEVICES"] == ""
            assert "validate_dino_extension" in command[-1]
            return
        assert command[:2] == ["bash", "scripts/build_dino_extension.sh"]
        build = Path(command[-1])
        built.append(build)
        (build / "lib").mkdir()
        for filename in (
            "MultiScaleDeformableAttention.so",
            "tennis_lab_compressed_time_local_cuda.so",
        ):
            (build / "lib" / filename).write_bytes(b"compiled")
        record = {
            "torch": torch.version,
            "torch_cuda": torch.cuda,
            "nvcc": toolkit.nvcc_version + "\n",
            "config": {"paths": {"project_root": str(repo), "output_root": str(build)}},
            "environment": {
                key: environment[key] for key in ("CUDA_HOME", "TORCH_CUDA_ARCH_LIST")
            },
        }
        (build / "build.json").write_text(json.dumps(record), encoding="utf-8")

    monkeypatch.setattr(SetupLog, "run", run)
    log = SetupLog(repo, repo / "logs")
    first = installation.ensure_dino_build(log, torch, toolkit)
    assert installation.ensure_dino_build(log, torch, toolkit) == first
    assert built == [first]
    assert verified == [first / "lib/MultiScaleDeformableAttention.so"] * 2

    source.write_text("changed DINO code", encoding="utf-8")
    second = installation.ensure_dino_build(log, torch, toolkit)
    assert first != second and (first / "build.json").exists()
    changed = second / "lib/MultiScaleDeformableAttention.so"
    changed.write_bytes(b"invalid")
    third = installation.ensure_dino_build(log, torch, toolkit)
    assert built == [first, second, third] and len(set(built)) == 3
    assert changed.read_bytes() == b"invalid"


def test_scene_diagnosis_reports_missing_requirements_and_uses_read_only_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(installation, "_scene_tools", list)
    monkeypatch.setattr(installation, "_check_submodules", lambda _: None)

    def toolkit_probe(*_args: object, **_kwargs: object) -> CudaToolkit:
        raise RuntimeError("nvcc missing")

    monkeypatch.setattr(installation, "select_toolkit", toolkit_probe)

    def preflight(
        command: list[str], *, env: Mapping[str, str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        assert command[0] == str(tmp_path / ".venv/bin/python")
        assert "src.tennis_scene.scripts.preflight" in command
        assert {
            "hydra.run.dir=.",
            "hydra/job_logging=disabled",
            "hydra/hydra_logging=disabled",
        } <= set(command)
        assert (
            env["CUDA_VISIBLE_DEVICES"] == "" and "TENNIS_LAB_DINO_EXTENSION" not in env
        )
        return subprocess.CompletedProcess(
            command,
            1,
            '{"checks":[{"name":"court","status":"missing","detail":"missing court checkpoint"}]}',
            "",
        )

    monkeypatch.setattr(installation.subprocess, "run", preflight)
    monkeypatch.setenv(
        "TENNIS_LAB_DINO_EXTENSION", os.fspath(tmp_path / "stale-build.so")
    )
    diagnosis = installation.diagnose_scene(
        tmp_path, TorchBuild("2.14.1+cu130", "13.0"), cuda_home=None, cuda_arch=None
    )
    errors = {
        result.label: result.detail for result in diagnosis if result.status == "error"
    }
    assert set(errors) == {
        "CUDA toolkit",
        "Scene environment",
        "Third-party assets",
        "Preflight",
    }
    assert "nvcc missing" in errors["CUDA toolkit"]
    assert (
        "dinov3" in errors["Third-party assets"]
        and "https://" in errors["Third-party assets"]
    )
    assert "court: missing court checkpoint" in errors["Preflight"]
    assert list(tmp_path.iterdir()) == []
