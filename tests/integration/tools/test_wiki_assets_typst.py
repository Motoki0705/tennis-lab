"""Generate and verify a real offline Typst publication."""

import os
from pathlib import Path

import pytest

from tools.wiki_assets.__main__ import main
from tools.wiki_assets.typst_runner import BINARY_ENV


def test_real_typst_cli_generate_and_verify(tmp_path: Path) -> None:
    typst = os.environ.get(BINARY_ENV)
    if not typst:
        pytest.skip(f"set {BINARY_ENV} to run with Typst")
    common = [
        "--page",
        "person-model-comparison-methods",
        "--offline",
        "--output",
        str(tmp_path),
    ]
    assert main(["generate", *common, "--typst-bin", typst]) == 0
    assert main(["verify", *common]) == 0
    output = tmp_path / "assets" / "person-model-comparison-methods"
    assert len(list(output.glob("*.svg"))) == len(list(output.glob("*.png"))) == 2
    synopsis = (tmp_path / "person-model-comparison-methods.md").read_text()
    assert "6,844 画像" in synopsis
    assert (
        "| Top-down pose | 384 | B1 / B4 / B8 | ms/人 | B1 は先頭 300 crop |"
        in synopsis
    )
