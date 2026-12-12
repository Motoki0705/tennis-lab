"""Resume contract for temporal ball detection."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytorch_lightning as pl
import torch

from tests.integration.tasks.ball_detection import contract_loops as loops
from tests.support.model_contracts.lifecycle import assert_tree_equal, snapshot_tree
from tests.support.model_contracts.registry import ModelFamily


def _artifact(output: Path, completed: int) -> Path:
    return output / f"checkpoint-update-{completed:08d}.pt"


def _state(path: Path) -> Any:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return {
        key: payload[key]
        for key in ("model_artifact", "optimizer", "schedule", "rng", "updates_completed", "sample_position")
    }


@contextmanager
def _batches() -> Iterator[list[Any]]:
    batches: list[Any] = []
    iterator = loops.temporal.coordinate_batches

    def observe(*args: Any, **kwargs: Any) -> Iterator[Any]:
        for batch in iterator(*args, **kwargs):
            batches.append(snapshot_tree(batch))
            yield batch

    with patch.object(loops.temporal, "coordinate_batches", side_effect=observe):
        yield batches


def exercise_mdd_resume(
    family: ModelFamily, root: Path, *, fault: str | None = None,
    epochs: int = 3,
) -> None:
    """Compare a committed prefix and subsequent updates across a real restart."""
    assert epochs >= 2
    pl.seed_everything(219, workers=True)
    config = family.compose(root, False)
    config.model.dropout = 0.1
    model, inputs = family.build(config)
    def run(output: Path, *, stop: bool = False, resume: Path | None = None) -> list[Any]:
        with _batches() as batches:
            loops.train(copy.deepcopy(model), inputs, output, epochs=epochs,
                        stop_after_update=1 if stop else None, resume=resume)
        return batches

    continuous = root / "continuous"
    interrupted = root / "interrupted"
    expected_batches = run(continuous)
    first_batches = run(interrupted, stop=True)
    assert not (interrupted / "COMPLETED.json").exists(), "prefix reported completion"
    checkpoint = _artifact(interrupted, 1)
    assert_tree_equal(
        _state(_artifact(continuous, 1)), _state(checkpoint), "prefix"
    )
    assert_tree_equal(
        expected_batches[: len(first_batches)], first_batches, "prefix.batch"
    )
    pl.seed_everything(731, workers=True)
    if fault is None:
        remaining = run(interrupted, resume=checkpoint)
    elif fault == "optimizer":
        with patch.object(torch.optim.Optimizer, "load_state_dict", return_value=None):
            remaining = run(interrupted, resume=checkpoint)
    elif fault == "rng":
        with patch("torch.set_rng_state", return_value=None):
            remaining = run(interrupted, resume=checkpoint)
    elif fault == "data":
        sampler = loops.temporal.PackSampler

        def reset_position(*args: Any, **kwargs: Any) -> Any:
            kwargs["position"] = 0
            return sampler(*args, **kwargs)

        with patch.object(loops.temporal, "PackSampler", side_effect=reset_position):
            remaining = run(interrupted, resume=checkpoint)
    else:
        raise ValueError(f"Unknown resume fault {fault}")
    assert_tree_equal(expected_batches[len(first_batches) :], remaining, "resume.batch")
    for completed in range(2, epochs + 1):
        assert_tree_equal(
            _state(_artifact(continuous, completed)),
            _state(_artifact(interrupted, completed)),
            f"resume[{completed}]",
        )
