"""Unit tests for weight-only fine-tune loading in BaseTrainingRunner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from tests.support.tasks.base.training.init_weights_fixtures import (
    _checkpoint,
    _runner,
    _runtime,
    _TinyModule,
)


def test_noop_when_unset(make_training_config: Any, tmp_path: Path) -> None:
    module = _TinyModule()
    before = {key: value.clone() for key, value in module.state_dict().items()}
    _runner().maybe_load_init_weights(
        _runtime(make_training_config, tmp_path, init_weights=None), module
    )
    torch.testing.assert_close(dict(module.state_dict()), before)


def test_mutually_exclusive_with_resume(
    tmp_path: Path, make_training_config: Any
) -> None:
    ckpt = tmp_path / "src.ckpt"
    torch.save(_checkpoint(_TinyModule().state_dict()), ckpt)
    with pytest.raises(ValueError, match="mutually exclusive"):
        _runtime(
            make_training_config,
            tmp_path,
            init_weights=ckpt.name,
            resume=ckpt.name,
        )
