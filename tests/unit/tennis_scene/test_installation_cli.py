"""Profile state is recorded for resumption only after the backend is verified."""

from pathlib import Path

import pytest

from src.tennis_scene import installation_cli
from src.tennis_scene.scripts import setup_installation
from src.utils.checkout_setup import Diagnostic, TorchBuild


@pytest.mark.parametrize("cuda", [None, "13.0"])
def test_scene_profile_record_reaches_cuda_checks_only_for_matched_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cuda: str | None,
) -> None:
    (tmp_path / ".venv").mkdir()
    logs = tmp_path / "outputs/spin-setup/run.fixture"
    logs.mkdir(parents=True)
    marker = tmp_path / installation_cli.PROFILE_FILE
    marker.write_text("dev-cpu\n", encoding="utf-8")
    monkeypatch.setattr(setup_installation, "PROJECT_ROOT", tmp_path)
    version = "2.14.1+cpu" if cuda is None else "2.14.1+cu130"
    monkeypatch.setattr(
        installation_cli,
        "diagnose_development",
        lambda *_: ([], TorchBuild(version, cuda)),
    )
    gpu_checks = []

    def no_torch_devices(build: TorchBuild) -> list[Diagnostic]:
        gpu_checks.append(build)
        return [
            Diagnostic("NVIDIA driver", "available"),
            Diagnostic("Torch CUDA devices", "no visible devices", "error"),
        ]

    monkeypatch.setattr(installation_cli, "diagnose_cuda", no_torch_devices)

    assert setup_installation.main(["scene", str(logs), "--no-hooks"]) == 1
    assert marker.read_text() == ("dev-cpu\n" if cuda is None else "scene\n")
    assert len(gpu_checks) == int(cuda is not None)


def test_setup_cli_rejects_a_log_directory_outside_the_bootstrap_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "checkout"
    logs_root = repo / "outputs/spin-setup"
    logs_root.mkdir(parents=True)
    outside = tmp_path / "external"
    outside.mkdir()
    log_dir = logs_root / "run.external"
    log_dir.symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(setup_installation, "PROJECT_ROOT", repo)
    monkeypatch.setattr(
        setup_installation,
        "run_setup",
        lambda *a, **kw: pytest.fail("unsafe log directory reached setup"),
    )

    assert setup_installation.main(["dev-cpu", str(log_dir), "--no-hooks"]) == 1
    assert "outside" in capsys.readouterr().err
    assert list(outside.iterdir()) == []
