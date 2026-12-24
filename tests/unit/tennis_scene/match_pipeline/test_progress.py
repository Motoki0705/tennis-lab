"""A completed stage is reused only while its files are the recorded ones."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.tennis_scene.match_pipeline.progress import MatchProgress, StageResult


def test_changed_output_stops_the_resumed_build(tmp_path: Path) -> None:
    outputs = [tmp_path / name for name in ("known", "hashed")]
    for path in outputs:
        path.write_bytes(path.name.encode())
    known = {outputs[0]: hashlib.sha256(b"known").hexdigest()}

    def resume() -> dict[str, object]:
        state = MatchProgress(tmp_path / "progress.json", tmp_path, {"build": 1})
        return state.run("stage", lambda: pytest.fail("the stage ran again"))

    MatchProgress(tmp_path / "progress.json", tmp_path, {"build": 1}).run(
        "stage", lambda: StageResult(tuple(outputs), {"clips": 2}, known)
    )
    assert resume() == {"clips": 2}
    for path in outputs:
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match=f"stage output changed: {path.name}"):
            resume()
        path.write_bytes(path.name.encode())
    assert resume() == {"clips": 2}
