from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import torch

from src.tasks.plcs.inference.predictor import PLCSPredictor
from src.utils.configuration import PathResolver


def test_checkpoint_factory_rejects_missing_contract_before_composition(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "old.ckpt"
    torch.save({"state_dict": {}}, checkpoint)
    monkeypatch.setattr(
        PLCSPredictor,
        "_ensure_checkpoint",
        staticmethod(lambda value, *, resolver: [checkpoint]),
    )

    with pytest.raises(ValueError, match="missing.*court_coordinate_normalization"):
        PLCSPredictor.load_from_checkpoint(
            checkpoint,
            resolver=cast("PathResolver", object()),
            device="cpu",
        )
