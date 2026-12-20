"""Generate and verify a real offline Typst publication."""

import os
from pathlib import Path

import pytest

from tests.support.wiki_assets import INPUT_DIGESTS
from tools.wiki_assets.__main__ import main
from tools.wiki_assets.pages import PAGES, project
from tools.wiki_assets.sources import DEFAULT_REVISION, ROOT, Sources
from tools.wiki_assets.typst_runner import BINARY_ENV


def test_unit_inputs_match_all_git_pinned_pages() -> None:
    sources = Sources.from_git(ROOT, DEFAULT_REVISION)
    for page in PAGES:
        project(page, sources)
    assert sources.digests == INPUT_DIGESTS


def test_real_typst_cli_generate_and_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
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
    page = tmp_path / "transferred.md"
    page.write_text(synopsis)
    verify = ["verify", *common, "--wiki-page", str(page)]
    assert main(verify) == 0
    page.write_text(synopsis.replace("6,844", "6,845", 1))
    assert main(verify) == 1
    assert "copied block differs" in capsys.readouterr().err
