from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from src.tasks.base.configuration import TrainingRuntimeConfig
from src.utils.schema.court_normalization import (
    COURT_COORDINATE_NORMALIZATION_KEY,
    CourtCoordinateContractError,
)
from tests.support.tasks.base.training.init_weights_fixtures import (
    _checkpoint,
    _runner,
    _runtime,
    _TinyModule,
)
from tests.unit.tasks.base.conftest import make_training_config as make_training_config


def test_loads_weights_from_checkpoint(
    tmp_path: Path, make_training_config: Any
) -> None:
    source = _TinyModule()
    ckpt = tmp_path / "src.ckpt"
    torch.save(_checkpoint(source.state_dict()), ckpt)

    target = _TinyModule()
    assert not torch.allclose(target.linear.weight, source.linear.weight)
    _runner().maybe_load_init_weights(
        _runtime(make_training_config, tmp_path, init_weights=ckpt.name), target
    )
    torch.testing.assert_close(target.linear.weight, source.linear.weight)


def test_explicit_artifact_loads_original_training_weights_without_copying(
    tmp_path: Path, make_training_config: Any,
) -> None:
    source = _TinyModule()
    checkpoint = tmp_path / "prior-runs/experiment/last.ckpt"
    checkpoint.parent.mkdir(parents=True)
    torch.save(_checkpoint(source.state_dict()), checkpoint)
    config = make_training_config(run={"init_weights": {"role": "artifact", "path": "experiment/last.ckpt"}})
    config["paths"].update(checkpoint_root="adopted", artifact_root="prior-runs")
    runtime = TrainingRuntimeConfig.from_config(config, repository_root=tmp_path)
    target = _TinyModule()
    _runner().maybe_load_init_weights(runtime, target)
    torch.testing.assert_close(target.linear.weight, source.linear.weight)
    assert checkpoint.is_file() and not (tmp_path / "adopted").exists()


def test_raises_when_checkpoint_does_not_match(
    tmp_path: Path, make_training_config: Any
) -> None:
    # Checkpoint keys are unrelated to the model -> nothing loads.
    ckpt = tmp_path / "src.ckpt"
    torch.save(_checkpoint({"unrelated.weight": torch.zeros(3)}), ckpt)
    with pytest.raises(RuntimeError, match="does not match"):
        _runner().maybe_load_init_weights(
            _runtime(make_training_config, tmp_path, init_weights=ckpt.name),
            _TinyModule(),
        )


@pytest.mark.parametrize("mutation", ["missing", "mismatched"])
def test_init_weights_rejects_incompatible_court_coordinate_contract(
    tmp_path: Path,
    make_training_config: Any,
    mutation: str,
) -> None:
    payload = _checkpoint(_TinyModule().state_dict())
    if mutation == "missing":
        del payload[COURT_COORDINATE_NORMALIZATION_KEY]
    else:
        contract = payload[COURT_COORDINATE_NORMALIZATION_KEY]
        assert isinstance(contract, dict)
        contract["scale_xyz_m"] = [5.485, 11.885, 1.07]
    ckpt = tmp_path / f"{mutation}.ckpt"
    torch.save(payload, ckpt)

    with pytest.raises(CourtCoordinateContractError, match="missing|mismatched"):
        _runner().maybe_load_init_weights(
            _runtime(make_training_config, tmp_path, init_weights=ckpt.name),
            _TinyModule(),
        )
