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
    assert not torch.allclose(target.model[0].weight, source.model[0].weight)
    _runner().maybe_load_init_weights(
        _runtime(make_training_config, tmp_path, init_weights=ckpt.name), target
    )
    torch.testing.assert_close(target.state_dict(), source.state_dict())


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
    torch.testing.assert_close(target.state_dict(), source.state_dict())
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


@pytest.mark.parametrize(
    ("source_layers", "target_layers", "message"),
    [
        (2, 3, r"2 model tensors are absent from the checkpoint \['model\.2\.weight'"),
        (3, 2, r"2 checkpoint tensors are not in the model \['model\.2\.weight'"),
    ],
)
def test_rejects_a_checkpoint_that_covers_only_part_of_the_network(
    tmp_path: Path,
    make_training_config: Any,
    source_layers: int,
    target_layers: int,
    message: str,
) -> None:
    """Most tensors match, so a ratio of loaded tensors would accept this."""
    ckpt = tmp_path / "src.ckpt"
    torch.save(_checkpoint(_TinyModule(layers=source_layers).state_dict()), ckpt)

    with pytest.raises(RuntimeError, match=message):
        _runner().maybe_load_init_weights(
            _runtime(make_training_config, tmp_path, init_weights=ckpt.name),
            _TinyModule(layers=target_layers),
        )


@pytest.mark.parametrize(
    ("source_parts", "target_parts"),
    [((), ("discriminator",)), (("discriminator", "bce_loss_fn"), ())],
)
def test_training_only_state_may_differ_and_is_reported(
    tmp_path: Path,
    make_training_config: Any,
    capsys: pytest.CaptureFixture[str],
    source_parts: tuple[str, ...],
    target_parts: tuple[str, ...],
) -> None:
    source = _TinyModule(training_only=source_parts)
    ckpt = tmp_path / "src.ckpt"
    torch.save(_checkpoint(source.state_dict()), ckpt)
    target = _TinyModule(training_only=target_parts)

    _runner().maybe_load_init_weights(
        _runtime(make_training_config, tmp_path, init_weights=ckpt.name), target
    )

    torch.testing.assert_close(target.model.state_dict(), source.model.state_dict())
    output = capsys.readouterr().out
    assert "loaded 2 tensors" in output
    for name in (*source_parts, *target_parts):
        assert f"{name}.weight" in output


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
