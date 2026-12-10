"""Exercise the diagnostic CLI inputs against one canonical match clip."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.tasks.player_association.evaluation.dataset_labels import label_path
from src.tasks.player_association.evaluation.labels import ClipLabels
from src.utils.paths import PROJECT_ROOT
from tests.support.tennis_scene.video_dataset import add_clip

CLIP_ID = "match_001/clip_000"


@pytest.fixture
def match_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "tests/benchmarks"))
    match = tmp_path / "match_001"
    clip = add_clip(match, CLIP_ID, frames=3, cameras=1)
    return match, clip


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


def test_detection_compares_variants_on_the_labelled_match_clip(
    match_cli: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    match, clip = match_cli
    report = tmp_path / "comparison"
    ClipLabels(CLIP_ID, 3, (), {}, {}).save(label_path(match, CLIP_ID))
    tool = importlib.import_module("player_detection_clips")
    runtime = SimpleNamespace(people=SimpleNamespace(runtime=SimpleNamespace(
        dino_detector=SimpleNamespace(confidence=0.3),
    )))
    source = object()

    def build_source(paths: tuple[Path, ...], cameras: tuple[str, ...], *, clip_id: str) -> object:
        assert paths == (clip / "media/cam0.mp4",)
        assert cameras == ("cam0",)
        assert clip_id == CLIP_ID
        return source

    def evaluate(config: object, clip_source: object, labels: ClipLabels,
                 store: Path, totals: object) -> dict[str, str]:
        assert clip_source is source
        assert labels.clip_id == CLIP_ID
        assert store.is_relative_to(report)
        return {"status": "ok"}

    monkeypatch.setattr(tool, "compose_detector_runtime", lambda *args: (runtime, []))
    monkeypatch.setattr(tool, "build_clip_source", build_source)
    monkeypatch.setattr(tool, "evaluate_clip", evaluate)
    monkeypatch.setattr(sys, "argv", [
        tool.__file__, "--repo", str(tmp_path), "--dataset", str(match),
        "--report", str(report), "--clip", CLIP_ID,
    ])
    tool.main()
    variants = json.loads((report / "comparison.json").read_text())["variants"]
    assert set(variants) == {"coco_person", "player_ft"}
    assert all(variant["clips"] == {CLIP_ID: {"status": "ok"}} for variant in variants.values())
