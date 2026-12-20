from __future__ import annotations

import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.support.sample_dataset import content as content
from tests.support.sample_dataset import download as download


def test_cli_verifies_without_network(
    tmp_path: Path,
    content: dict[str, bytes],
    download: Mock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "data"
    (root / "samples").mkdir(parents=True)
    for name, data in content.items():
        (root / "samples" / name).write_bytes(data)
    monkeypatch.setattr(
        sys, "argv", ["sample_dataset", "--data-root", str(root), "--verify-only"]
    )
    runpy.run_module("src.utils.sample_dataset", run_name="__main__")
    assert capsys.readouterr().out.count("Verified ") == len(content)
    download.assert_not_called()
