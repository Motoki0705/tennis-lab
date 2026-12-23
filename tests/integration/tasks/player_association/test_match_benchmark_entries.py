"""Exercise the diagnostic CLI inputs against one canonical match clip."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.utils.paths import PROJECT_ROOT
from tests.support.tennis_scene.video_dataset import add_clip

CLIP_ID = "match_001/clip_000"


@pytest.fixture
def match_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "tests/benchmarks"))
    match = tmp_path / "match_001"
    clip = add_clip(match, CLIP_ID, frames=3, cameras=1)
    return match, clip


def test_association_summary_scores_a_complete_miss_as_zero(match_cli: tuple[Path, Path]) -> None:
    counts = {"tp": 0, "fp": 0, "fn": 5}
    metrics = {
        "pairs": counts, "exclusion": {**counts, "fn": 0},
        "group_accuracy": {"frames_scored": 5, "frames_correct": 0},
        "id_switch": {"true": 0, "predicted": 0, "matched": 0},
    }
    tool = importlib.import_module("player_association_clips")
    summary = tool._summary({CLIP_ID: {"status": "ok", "metrics": metrics}})
    assert summary["pairs"]["f1"] == 0 and summary["pairs"]["recall"] == 0
    assert summary["exclusion"]["f1"] is None


def test_association_observes_match_clip(
    match_cli: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    match, clip = match_cli
    report = tmp_path / "observation"
    tool = importlib.import_module("player_association_clips")
    invoked: list[Path] = []

    def observe(runtime: object, code: str, clip_root: Path, store: Path) -> dict[str, str]:
        assert store == report / "stores" / CLIP_ID
        invoked.append(clip_root)
        return {}

    monkeypatch.setattr(tool, "compose_runtime", lambda *args: (object(), []))
    monkeypatch.setattr(tool, "TennisSceneOrchestrator", lambda runtime: SimpleNamespace(code_identity="fixture"))
    monkeypatch.setattr(tool, "observe", observe)
    monkeypatch.setattr(sys, "argv", [
        tool.__file__, "--repo", str(tmp_path), "--dataset", str(match),
        "--report", str(report), "--clip", CLIP_ID,
    ])
    tool.main()
    assert invoked == [clip]
    assert json.loads((report / "observe.json").read_text())["clips"][CLIP_ID]["status"] == "ok"
