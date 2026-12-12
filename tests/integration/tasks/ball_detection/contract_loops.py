"""Observe the real Ball loops; no model/loss/backward/step implementation is fake."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

from src.tasks.ball_detection.training.runtime.execution import CoordinateRuntime
from src.tasks.ball_detection.training.temporal import runner as temporal
from tests.integration.tasks.ball_detection.model_contracts import (
    LoopInputs,
    parameter_contract,
)
from tests.support.model_contracts.steps import StepAudit
from tests.support.tasks.ball_detection.temporal import update_budget


@contextmanager
def _optimizer_audit(model: Any) -> Iterator[StepAudit]:
    parameters, contracts = parameter_contract(model)
    audit = StepAudit(model, lambda _: (parameters, contracts[0]))
    original = torch.optim.AdamW
    objective = temporal.supervised_loss_sum

    def record_loss(*args: Any, **kwargs: Any) -> Any:
        result = objective(*args, **kwargs)
        audit.record_loss(result[0] if isinstance(result, tuple) else result)
        return result

    def create(*args: Any, **kwargs: Any) -> Any:
        optimizer = original(*args, **kwargs)
        excluded: frozenset[int] = getattr(
            model, "_contract_optimizer_exclusions", frozenset()
        )
        for group in optimizer.param_groups:
            group["params"] = [p for p in group["params"] if id(p) not in excluded]
        audit.attach(optimizer)
        return optimizer

    try:
        with (
            patch("torch.optim.AdamW", side_effect=create),
            patch.object(temporal, "supervised_loss_sum", side_effect=record_loss),
        ):
            yield audit
    finally:
        audit.close()


def _same_model(model: Any) -> Any:
    def factory(config: Any, **kwargs: Any) -> Any:
        assert config == model.config, "runner selected a different model configuration"
        return model

    return factory


def train(
    model: Any,
    inputs: LoopInputs,
    output: Path,
    *,
    epochs: int = 1,
    resume: Path | None = None,
    stop_after_update: int | None = None,
) -> None:
    with patch.object(
        temporal, "build_temporal_model", side_effect=_same_model(model)
    ):
        temporal.train_temporal_model(
            architecture=inputs.architecture,
            phase="pretrain",
            manifest=inputs.manifest,
            evaluation_manifest=inputs.manifest.parent / "evaluation_T32.json",
            model_config=model.config,
            output=output,
            budget=update_budget(
                updates=epochs,
                warmup_updates=0,
                weight_decay=0.0,
                evaluation_interval=1,
            ),
            runtime=CoordinateRuntime(cpu_threads=1),
            device=torch.device("cpu"),
            augmentation=None,
            distance_px=20.0,
            resume=resume,
            stop_after_update=stop_after_update,
        )


def fit_loop(
    model: Any,
    inputs: LoopInputs,
    parameters: Any,
    contracts: Any,
    output: Path,
    *,
    gan: bool,
) -> StepAudit:
    assert not gan
    with _optimizer_audit(model) as audit:
        train(model, inputs, output)
    audit.artifact = output / "checkpoint-update-00000001.pt"
    assert audit.artifact.is_file()
    assert audit.updates == 1
    assert audit.losses
    parameters.validate(model)
    return audit
