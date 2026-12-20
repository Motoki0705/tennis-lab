"""Audit CLI paths are validated before inference or artifact publication."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.tasks.court_detection.scripts import audit_hybrid_inference as audit
from src.utils.configuration import PathContractError
from tests.support.tasks.court_audit import _inputs


@pytest.mark.parametrize("invalid", ["checkpoint", "image", "scene_root", "duplicate"])
def test_invalid_paths_fail_before_creating_output_or_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    checkpoint, photo, output = _inputs(tmp_path)
    if invalid == "checkpoint":
        checkpoint = tmp_path  # Existing directory is not a checkpoint file.
    if invalid == "image":
        photo = tmp_path / "missing.png"
    arguments = [
        "audit",
        "--checkpoint",
        str(checkpoint),
        "--image",
        str(photo),
        "--output-dir",
        str(output),
    ]
    if invalid == "scene_root":
        arguments += ["--scene-root", str(photo)]  # Existing file is not a directory.
    if invalid == "duplicate":
        arguments += ["--image", str(photo)]
    monkeypatch.setattr(sys, "argv", arguments)
    load = Mock()
    monkeypatch.setattr(audit.CourtPredictor, "load_from_checkpoint", load)
    with pytest.raises(PathContractError):
        audit.main()
    load.assert_not_called()
    assert not output.parent.exists()
