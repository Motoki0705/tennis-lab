"""The manual checkpoint pruning keeps every checkpoint without its own predictions."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / ".agents/skills/training-queue/scripts/prune_ckpts.py"
)


@pytest.fixture
def prune(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("prune_ckpts", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "repo_root", lambda: tmp_path)
    monkeypatch.chdir(tmp_path)
    return module


def _checkpoint(path: Path, *, written: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"weights")
    os.utime(path, (written, written))
    return path


def _predictions(folder: Path, record: str | None, *, written: int = 2) -> None:
    folder.mkdir(parents=True)
    np.savez(folder / "pred_test.npz", scene_ids=np.array(["a"]))
    if record is not None:
        weights = folder / "test_weights.json"
        weights.write_text(record)
        os.utime(weights, (written, written))


def _delete(prune: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sys.argv", ["prune_ckpts.py", "--glob", "outputs/**/*.ckpt", "--delete"]
    )
    assert prune.main() == 0


def test_only_the_checkpoint_behind_the_predictions_is_deleted(
    prune: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    version = tmp_path / "outputs/plcs/run/logs/version_0"
    last = _checkpoint(version / "checkpoints/last.ckpt")
    best = _checkpoint(version / "checkpoints/best.ckpt")
    _predictions(version / "predictions", json.dumps({"checkpoint": "last.ckpt"}))

    _delete(prune, monkeypatch)

    assert not last.exists()
    assert best.exists()


@pytest.mark.parametrize(
    ("record", "written"),
    [
        (None, 2),
        (json.dumps({"checkpoint": None, "completed_epochs": 3}), 2),
        (json.dumps({"checkpoint": "last.ckpt"}), 0),
    ],
    ids=["no-record", "final-weights", "rewritten-since"],
)
def test_a_checkpoint_stays_unless_the_predictions_are_known_to_be_its_own(
    prune: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record: str | None,
    written: int,
) -> None:
    version = tmp_path / "outputs/plcs/run/logs/version_0"
    last = _checkpoint(version / "checkpoints/last.ckpt")
    _predictions(version / "predictions", record, written=written)

    _delete(prune, monkeypatch)

    assert last.exists()


def test_a_checkpoint_set_aside_under_the_same_name_stays(
    prune: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "outputs/plcs/run"
    aside = _checkpoint(run / "superseded_checkpoint/last.ckpt")
    _predictions(run / "predictions", json.dumps({"checkpoint": "last.ckpt"}))

    _delete(prune, monkeypatch)

    assert aside.exists()
