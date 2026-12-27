from pathlib import Path

import pytest
import torch

from src.tasks.mono_scene_fm.features.inputs import INPUTS, VideoInputs
from src.tasks.mono_scene_fm.features.prefill import overlap


def test_qsa_recall_ignores_order_and_excludes_padding() -> None:
    left = torch.tensor([[0, -1, -1], [0, 4, 8]])
    parts = [torch.tensor([[0, -1, -1]]), torch.tensor([[4, 12, 0]])]
    assert overlap([left], parts) == 0.75


def test_foreign_manifest_rejected_before_opening_clips(tmp_path: Path) -> None:
    directory = tmp_path / INPUTS
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text('{"examples":[{"split":"test"}]}')
    with pytest.raises(ValueError, match="SHA-256"):
        VideoInputs(tmp_path)
