"""The fixed S0 validation must decode only the audited archive."""

import hashlib
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import NoReturn, cast

import numpy as np
import pytest

from src.tennis_scene.evaluation.body_placement.replay import PlacementClip


def test_validation_rejects_changed_final_rotation_before_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = Path(__file__).resolve().parents[5] / "knowledge/runs"
    study = ModuleType("study")
    study.__dict__.update(
        runpy.run_path(str(runs / "run-meiji-body-placement-diagnosis/study.py"))
    )
    monkeypatch.setitem(sys.modules, "study", study)
    validate = runpy.run_path(
        str(runs / "run-meiji-heading-reference/validate_heading.py")
    )

    clip_id, scene_sha = "video_000/clip_012", "1" * 64
    path = tmp_path / "clip_012" / "stages.npz"
    path.parent.mkdir()
    columns = {
        "schema_version": np.asarray(1),
        "clip_id": np.asarray(clip_id),
        "fps": np.asarray(30.0),
        "scene_index_sha256": np.asarray(scene_sha),
        "benchmark_manifest_sha256": np.asarray(study.BENCHMARK_SHA),
        "replay_code_commit": np.asarray(validate["REPLAY_HEAD"]),
        "final_root_body_to_court": np.eye(3)[None, None],
    }
    np.savez_compressed(path, **columns)
    expected_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    # Keep the metadata and rotate only R_final by 90 degrees about court +Z.
    columns["final_root_body_to_court"] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])[
        None, None
    ]
    np.savez_compressed(path, **columns)
    clip = cast(
        PlacementClip,
        SimpleNamespace(source=SimpleNamespace(clip_id=clip_id, fps=30.0)),
    )

    def unexpected_decode(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError(
            "The trace was passed to NumPy before its checksum was verified"
        )

    monkeypatch.setattr(np, "load", unexpected_decode)
    with pytest.raises(
        ValueError,
        match=r"video_000/clip_012: fixed S0 trace checksum mismatch.*clip_012/stages\.npz",
    ):
        validate["load_trace"](path, clip, scene_sha, expected_sha256=expected_sha256)
