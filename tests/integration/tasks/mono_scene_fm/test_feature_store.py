import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from src.tasks.mono_scene_fm.features.paths import shared_feature_directory
from src.tasks.mono_scene_fm.features.store import (
    bind_version,
    check_example,
    finish,
    metadata,
    save_example,
)


def test_meiji_feature_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USER", "player1")
    version = "m001-qwen4-v1"
    expected = Path("/hpc_share/player1/data/mono_scene_fm_features") / version
    destination = subprocess.check_output(
        [sys.executable, "-m", "src.tasks.mono_scene_fm.features.paths", version],
        text=True,
    )
    assert Path(destination.strip()) == shared_feature_directory(version) == expected
    for invalid in ("/hpc_share/shared", "../other"):
        with pytest.raises(ValueError, match="path component"):
            shared_feature_directory(invalid)


def test_immutable_feature_resume(tmp_path: Path) -> None:
    row = dict(clip="clip_057", camera="cam0", split="train", frames=1)
    table = dict(
        frame=np.array([0]), pts=np.array([1001]), patch_center_s=np.array([0.0])
    )
    expected = metadata(row, table, {"chunk": 1024})
    meta = dict(
        **expected,
        video_grid_thw=[[1, 28, 48]],
        video_tokens=336,
        tokens=364,
        input_ids_sha256="d" * 64,
        seconds=1.2,
        peak_allocated=80,
        peak_reserved=120,
    )
    features = torch.zeros(1, 14, 24, 2048, dtype=torch.bfloat16)
    features[0, 2, 14, 7] = 0.25
    with pytest.raises(ValueError, match="BF16"):
        save_example(tmp_path, features.float(), meta)
    bind_version(tmp_path, expected["identity"])
    save_example(tmp_path, features, meta)
    bind_version(tmp_path, expected["identity"])
    with pytest.raises(ValueError, match="Incompatible"):
        bind_version(tmp_path, {"chunk": 2048})
    record = check_example(tmp_path, expected)
    path = tmp_path / record["file"]
    assert torch.equal(load_file(path)["features"], features)
    with pytest.raises(FileExistsError):
        save_example(tmp_path, features + 1, meta)
    with pytest.raises(ValueError, match="incompatible"):
        check_example(tmp_path, metadata(row, table, {"chunk": 2048}))
    with pytest.raises(ValueError, match="incomplete"):
        finish(tmp_path, expected["identity"], [record])
    with path.open("ab") as file:
        file.write(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        check_example(tmp_path, expected)
