"""Validate input paths at the refinement CLI entry point."""

from pathlib import Path

import pytest

from src.tennis_scene.player_motion_refinement.__main__ import main
from src.utils.configuration.errors import PathContractError


def test_cli_rejects_missing_tracking_store_before_reading_manifest(
    tmp_path: Path,
) -> None:
    benchmark = tmp_path / "benchmark"
    benchmark.mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    faces = tmp_path / "faces.npz"
    faces.touch()
    output = tmp_path / "comparison"

    with pytest.raises(PathContractError, match=r"player_motion_refinement\.tracks"):
        main(
            [
                "--benchmark",
                str(benchmark),
                "--manifest",
                str(manifest),
                "--tracks",
                str(tmp_path / "missing"),
                "--faces",
                str(faces),
                "--output",
                str(output),
                "--split",
                "val",
                "--config",
                "E0",
            ]
        )

    assert not output.exists()
