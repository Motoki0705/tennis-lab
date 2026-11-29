"""Profile state is recorded for resumption only after the backend is verified."""

import sys
from pathlib import Path

import pytest

from src.utils import checkout_setup
from src.utils.checkout_setup import Diagnostic, TorchBuild


@pytest.mark.parametrize("cuda", [None, "13.0"])
def test_scene_profile_record_reaches_driver_failure_only_for_matched_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cuda: str | None,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".venv").mkdir()
    marker = tmp_path / checkout_setup.PROFILE_FILE
    marker.write_text("dev-cpu\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["setup", "scene", str(tmp_path), "--no-hooks"])
    version = "2.14.1+cpu" if cuda is None else "2.14.1+cu130"
    monkeypatch.setattr(
        checkout_setup,
        "_diagnose_development",
        lambda *_: ([], TorchBuild(version, cuda)),
    )
    driver_calls = []

    def fail_driver(_build: TorchBuild) -> Diagnostic:
        driver_calls.append(_build)
        return Diagnostic("NVIDIA driver", "unavailable", "error")

    monkeypatch.setattr(checkout_setup, "_driver_diagnostic", fail_driver)

    assert checkout_setup.main() == 1
    assert marker.read_text() == ("dev-cpu\n" if cuda is None else "scene\n")
    assert len(driver_calls) == int(cuda is not None)
