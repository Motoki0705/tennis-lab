from __future__ import annotations

import json

import pytest

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest.__main__ import main
from tests.support.tennis_scene.match_manifest import (
    reconstructed_match as reconstructed_match,
)
from tests.unit.tennis_scene.conftest import v2_scene as v2_scene


def test_manifest_command_uses_the_match_directory(
    reconstructed_match: MatchLayout, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(reconstructed_match.root.parent)
    main(["generate", reconstructed_match.match_id])
    generated = json.loads(capsys.readouterr().out)
    main(["verify", reconstructed_match.match_id])
    assert json.loads(capsys.readouterr().out) == generated
    assert generated["match_id"] == reconstructed_match.match_id
